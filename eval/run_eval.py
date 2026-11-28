"""Phase 5: one script that evaluates every layer and writes the results table.

    python eval/run_eval.py                  # everything (RAG + agents + drafts + system)
    python eval/run_eval.py --skip-rag       # only agents / drafts / system
    python eval/run_eval.py --no-judge       # skip the LLM judge
    python eval/run_eval.py --log-db         # also write every metric to Supabase eval_runs

Layer      What is measured                                   Test set
model      F1 / IoU / precision at the strict threshold        Baga/Arpora strip (from Colab, eval/model_metrics.json)
rag        recall@5, MRR, page-citation accuracy               60 dev + 15 held-out questions
agents     right outcome (draft / refuse / drop), right rule   30 hand-labelled cases (eval/agent_cases.jsonl)
           category, no forbidden NDZ citations
drafts     every claim backed by evidence or a clause          deterministic checks + LLM judge + hand sheet
system     seconds, tokens, Rs per case, Rs per 100 km2        same 30 cases

The agents run in DRY-RUN mode with an in-memory checkpointer: Supabase is read, nothing is written,
so the real review queue is never touched.
"""
import argparse
import csv
import json
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'eval'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL))

from pydantic import BaseModel  # noqa: E402

from scoring import fact_checks, score_case  # noqa: E402

# Paid-tier list prices, USD per 1M tokens (input, output), checked 2026-11-28 on third-party
# trackers (OpenRouter et al.); the free tier we actually use costs 0. Update if Google changes them.
PRICES = {'gemini-3.5-flash-lite': (0.30, 2.50), 'gemini-3.5-flash': (1.50, 9.00)}
USD_INR = 88.0                  # assumption; change for the current rate
AOI_KM2 = 51.1                  # pilot belt Calangute-Candolim-Arpora (LOG.md, 2026-11-14)
# Larger model than the drafter, to limit self-grading bias; flash-lite only when the free-tier daily
# quota of flash is used up (the judge model is recorded per draft).
JUDGE_MODELS = ['gemini-3.5-flash', 'gemini-3.5-flash-lite']


def load_jsonl(name):
    return [json.loads(l) for l in open(EVAL / name, encoding='utf-8') if l.strip()]


def pct(a, b):
    return round(a / b, 3) if b else None


# ------------------------------------------------------------------ RAG
def _norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def eval_rag():
    import pypdf
    from rag.retrieve import search
    from run_rag_eval import first_hit_rank

    pdf = ROOT / 'docs' / 'legal' / 'CRZ_Notification_2019_with_amendments.pdf'
    pages = [_norm(p.extract_text() or '') for p in pypdf.PdfReader(pdf).pages]
    out, checked, exact, near = {}, 0, 0, 0
    for name in ('questions.jsonl', 'questions_heldout.jsonl'):
        qs, ranks, t0 = load_jsonl(name), [], time.time()
        for q in qs:
            hits = search(q['question'], 5)                       # default = clause, vector, MiniLM rerank
            ranks.append(first_hit_rank(hits, q['answers']))
            for h in hits:                                        # does the cited PDF page hold this text?
                body = h.content.split('\n', 1)[-1]
                body = body[len(h.clause) + 2:] if body.startswith(h.clause) else body
                key = _norm(body)[:40]
                if len(key) < 15:
                    continue
                checked += 1
                on = lambda p: 1 <= p <= len(pages) and key in pages[p - 1]      # noqa: E731
                exact += on(h.page)
                near += on(h.page) or on(h.page + 1) or on(h.page - 1)
        n = len(qs)
        out[name.replace('.jsonl', '')] = {
            'n': n, 'recall@1': pct(sum(r == 1 for r in ranks), n), 'recall@5': pct(sum(r is not None for r in ranks), n),
            'MRR@5': round(sum(1 / r for r in ranks if r) / n, 3), 'sec_per_query': round((time.time() - t0) / n, 2)}
        print(f"rag {name}: {out[name.replace('.jsonl', '')]}")
    out['page_citation'] = {'checked_hits': checked, 'exact_page': pct(exact, checked), 'within_1_page': pct(near, checked)}
    print('rag page citations:', out['page_citation'])
    return out


# ------------------------------------------------------------------ agents + drafts
class Claim(BaseModel):
    claim: str
    support: str          # evidence | clause | caveat | none
    why: str


class JudgeOut(BaseModel):
    claims: list[Claim]


JUDGE_PROMPT = """You are auditing a draft report about a possible land-use change for faithfulness.

EVIDENCE (the only facts known about the site):
{facts}

KNOWN LIMITATIONS (true statements the draft may repeat):
- zone boundaries are approximate, built from OpenStreetMap and satellite water lines
- the exact CRZ category is not confirmed
- satellite pixels are 10 m, so small or vertical changes cannot be seen
- existing approvals cannot be known from imagery

RETRIEVED CLAUSES (the only legal text known):
{rules}

DRAFTS:
[WhatsApp]
{whatsapp}

[Letter]
{letter}

List every factual or legal claim in the drafts, one per item: places, coordinates, numbers, dates,
zones, data sources, what a clause says or requires, and any statement about the site, the activity
or a person. Do not list greetings, requests for inspection, or the sign-off.
For each claim set "support" to:
- "evidence" if the EVIDENCE states it,
- "clause" if a RETRIEVED CLAUSE states it,
- "caveat" if it is one of the KNOWN LIMITATIONS,
- "none" if it is not supported - including any claim that something is illegal or unauthorised,
  that a specific person did something, or anything that goes beyond its source.
Be strict. Give a one-line "why" for each."""


def judge_case(state):
    from agents.graph import facts
    from agents.llm import generate
    d = {x['kind']: x['body'] for x in state['drafts'] if x['lang'] == 'en'}
    rules = '\n\n'.join(f"[{r['doc']}, para {r['clause']}]\n{r['text'][:700]}" for r in state['rules'])
    prompt = JUDGE_PROMPT.format(facts=facts(state), rules=rules, whatsapp=d.get('whatsapp', ''),
                                 letter=d.get('letter', ''))
    out, use = generate(prompt, JudgeOut, 'judge', temperature=0.0, models=JUDGE_MODELS)
    return out.claims, use


def cost_usd(usage):
    total, unknown = 0.0, False
    for u in usage:
        if not u.get('model'):
            continue
        p = PRICES.get(u['model'])
        if p is None:
            unknown = True
            continue
        total += ((u.get('in_tokens') or 0) * p[0] + (u.get('out_tokens') or 0) * p[1]) / 1e6
    return total, unknown


def eval_agents(cases, use_judge):
    from langgraph.checkpoint.memory import MemorySaver

    from agents import tools
    from agents.graph import build
    tools.DRY_RUN = True
    graph = build(MemorySaver())

    rows, judge_rows = [], []
    for i, case in enumerate(cases, 1):
        cid = case['change_id']
        cfg = {'configurable': {'thread_id': f'eval-{cid}-{time.time()}'}}
        t0 = time.time()
        s = graph.invoke({'change_id': cid, 'languages': [], 'usage': []}, cfg)
        secs = round(time.time() - t0, 1)
        sc = score_case(case, s)
        usage = s.get('usage') or []
        usd, unknown_price = cost_usd(usage)
        row = {'change_id': cid, 'expected': case['expected'], 'outcome': s.get('outcome'),
               'category': case.get('category'), 'zones_labelled': ','.join(sorted(case['zones'])),
               'zones_found': ','.join(sorted(s.get('zones') or [])), **sc,
               'template_fallback': bool(s.get('draft_note')), 'seconds': secs,
               'in_tokens': sum(u.get('in_tokens') or 0 for u in usage),
               'out_tokens': sum(u.get('out_tokens') or 0 for u in usage),
               'models': ','.join(sorted({u['model'] for u in usage if u.get('model')})),
               'llm_errors': sum(1 for u in usage if u.get('error')),
               'usd': round(usd, 6), 'price_unknown': unknown_price}
        if s.get('outcome') == 'drafted':
            fc = fact_checks(s['evidence'], cid, s['drafts'], [r['clause'] for r in s['rules']])
            row.update({f'fact_{k}': v for k, v in fc.items()})
            d = {x['kind']: x['body'] for x in s['drafts'] if x['lang'] == 'en'}
            row['whatsapp'], row['letter'] = d.get('whatsapp', ''), d.get('letter', '')
            if use_judge:
                try:
                    claims, use = judge_case(s)
                    bad = [c for c in claims if c.support.strip().lower() == 'none']
                    row.update({'judge_claims': len(claims), 'judge_unsupported': len(bad),
                                'judge_seconds': use['seconds'], 'judge_model': use['model']})
                    judge_rows += [{'change_id': cid, 'claim': c.claim, 'support': c.support, 'why': c.why}
                                   for c in claims]
                except RuntimeError as e:
                    row['judge_error'] = str(e)[:120]
        rows.append(row)
        print(f"[{i:2d}/{len(cases)}] #{cid:<4} {row['outcome'] or '-':22s} expected {case['expected']:22s} "
              f"{'OK ' if sc['outcome_ok'] else 'XX '} cat={sc['category_ok']} cited=[{sc['cited']}] {secs}s",
              flush=True)
    return rows, judge_rows


def summarize_agents(rows):
    n = len(rows)
    by = lambda k, v: [r for r in rows if r[k] == v]            # noqa: E731
    drafted = by('outcome', 'drafted')
    exp_ref, got_ref = by('expected', 'insufficient_evidence'), by('outcome', 'insufficient_evidence')
    exp_drop = by('expected', 'dropped')
    cat = [r for r in rows if r['category_ok'] is not None]
    cited = sum(r['n_cited'] for r in drafted)
    return {
        'cases': n,
        'outcome_accuracy': pct(sum(r['outcome_ok'] for r in rows), n),
        'drops_correct': f"{sum(r['outcome_ok'] for r in exp_drop)}/{len(exp_drop)}",
        'refusal_recall': pct(sum(r['outcome_ok'] for r in exp_ref), len(exp_ref)),
        'refusal_precision': pct(sum(r['expected'] == 'insufficient_evidence' for r in got_ref), len(got_ref)),
        'drafted': len(drafted),
        'rule_category_accuracy': pct(sum(r['category_ok'] for r in cat), len(cat)),
        'citation_precision': pct(sum(r['n_acceptable'] for r in drafted), cited),
        'forbidden_ndz_citations': sum(r['n_forbidden'] for r in rows),
        'guardrails_first_or_second_try': pct(sum(not r['template_fallback'] for r in drafted), len(drafted)),
        'zone_labels_match_postgis': pct(sum(r['zones_labelled'] == r['zones_found'] for r in rows), n),
        'llm_errors': sum(r['llm_errors'] for r in rows),
    }


def summarize_drafts(rows, hand):
    d = [r for r in rows if r['outcome'] == 'drafted']
    keys = ['area', 'coordinates', 'years', 'place', 'map_link', 'caveats', 'no_unexpected_numbers', 'all']
    out = {'drafts': len(d), **{f'fact_{k}': pct(sum(bool(r.get(f'fact_{k}')) for r in d), len(d)) for k in keys}}
    j = [r for r in d if 'judge_claims' in r]
    if j:
        claims = sum(r['judge_claims'] for r in j)
        out.update({'judge_drafts': len(j), 'judge_claims': claims,
                    'judge_models': {m: sum(r.get('judge_model') == m for r in j) for m in JUDGE_MODELS},
                    'judge_claims_supported': pct(claims - sum(r['judge_unsupported'] for r in j), claims),
                    'judge_drafts_fully_supported': pct(sum(r['judge_unsupported'] == 0 for r in j), len(j))})
    out.update(hand)
    return out


def summarize_system(rows):
    d = [r for r in rows if r['outcome'] == 'drafted']
    secs = sorted(r['seconds'] for r in d)
    pilot_usd = sum(r['usd'] for r in rows)          # all zone hits are in the 30 cases; the other 86 cost 0
    usd_case = st.mean(r['usd'] for r in d) if d else 0
    return {
        'sec_per_drafted_case_median': st.median(secs) if secs else None,
        'sec_per_drafted_case_p90': secs[int(0.9 * (len(secs) - 1))] if secs else None,
        'sec_per_dropped_case_median': st.median([r['seconds'] for r in rows if r['outcome'] == 'dropped'] or [0]),
        'tokens_in_per_drafted_case': round(st.mean(r['in_tokens'] for r in d)) if d else None,
        'tokens_out_per_drafted_case': round(st.mean(r['out_tokens'] for r in d)) if d else None,
        'usd_per_drafted_case': round(usd_case, 5),
        'inr_per_drafted_case': round(usd_case * USD_INR, 3),
        'inr_pilot_total': round(pilot_usd * USD_INR, 2),
        'inr_per_100_km2': round(pilot_usd * USD_INR / AOI_KM2 * 100, 2),
        'fallback_model_used': sum(',' in r['models'] or 'flash-lite' not in r['models']
                                   for r in d if r['models']),
        'price_assumption': f'paid list price {PRICES}, USD/INR {USD_INR}; free tier actually used = Rs 0',
    }


# ------------------------------------------------------------------ hand-check sheet
HAND = EVAL / 'hand_check_drafts.csv'
HAND_COLS = ['change_id', 'category', 'cited', 'whatsapp', 'letter',
             'reviewer_all_claims_supported (y/n)', 'reviewer_rule_ok (y/n)', 'reviewer_notes']


def hand_sheet(rows):
    """Write the sheet once (never overwrite reviewer marks); report whatever is filled in."""
    d = [r for r in rows if r['outcome'] == 'drafted']
    target = HAND if not HAND.exists() else EVAL / 'hand_check_drafts_new.csv'
    with open(target, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(HAND_COLS)
        for r in d:
            w.writerow([r['change_id'], r['category'], r['cited'], r['whatsapp'], r['letter'], '', '', ''])
    if not HAND.exists():
        return {}
    marked = [r for r in csv.DictReader(open(HAND, encoding='utf-8'))
              if r[HAND_COLS[5]].strip().lower() in ('y', 'n')]
    if not marked:
        return {'hand_checked': 0}
    yes = lambda c: sum(r[c].strip().lower() == 'y' for r in marked)   # noqa: E731
    return {'hand_checked': len(marked), 'hand_claims_supported': pct(yes(HAND_COLS[5]), len(marked)),
            'hand_rule_ok': pct(yes(HAND_COLS[6]), len(marked))}


# ------------------------------------------------------------------ report
def write_report(summary):
    m, r, a, d, s = (summary.get(k, {}) for k in ('model', 'rag', 'agents', 'drafts', 'system'))
    dev, held, pc = r.get('questions', {}), r.get('questions_heldout', {}), r.get('page_citation', {})
    sp = m.get('siamese_unet_spot_strict', {})
    lines = [
        f"# GoaWatch evaluation — {summary['run_at']} (git {summary['git_sha']})", '',
        '| Layer | Measure | Result | Test set |', '|---|---|---|---|',
        f"| Change model | pixel F1 / IoU (best-F1 thr) | {m['siamese_unet_pixel_best_f1']['f1']} / "
        f"{m['siamese_unet_pixel_best_f1']['iou']} (NDBI baseline {m['ndbi_baseline_pixel']['f1']} / "
        f"{m['ndbi_baseline_pixel']['iou']}) | Baga/Arpora strip |",
        f"| Change model | spot precision / recall at strict thr 0.34 | {sp.get('precision')} / {sp.get('recall')} "
        f"({sp.get('correct')}/{sp.get('flagged')} flagged correct) | Baga/Arpora strip |",
    ]
    if r:
        lines += [f"| RAG | recall@5 (MRR) dev | {dev.get('recall@5')} ({dev.get('MRR@5')}) | {dev.get('n')} dev questions |",
                  f"| RAG | recall@5 (MRR) held-out | {held.get('recall@5')} ({held.get('MRR@5')}) | {held.get('n')} held-out questions |",
                  f"| RAG | cited PDF page holds the text | {pc.get('exact_page')} exact, {pc.get('within_1_page')} ±1 page | "
                  f"{pc.get('checked_hits')} top-5 hits |"]
    if a:
        lines += [f"| Agents | correct outcome (draft / refuse / drop) | {a['outcome_accuracy']} | {a['cases']} labelled cases |",
                  f"| Agents | correct refusals (recall / precision) | {a['refusal_recall']} / {a['refusal_precision']} | same |",
                  f"| Agents | right rule category | {a['rule_category_accuracy']} | {a['drafted']} drafted cases |",
                  f"| Agents | citation precision / forbidden NDZ cites | {a['citation_precision']} / {a['forbidden_ndz_citations']} | same |"]
    if d:
        lines += [f"| Drafts | deterministic fact checks all pass | {d.get('fact_all')} | {d['drafts']} drafts |"]
        if 'judge_claims' in d:
            lines += [f"| Drafts | LLM judge: claims supported / drafts fully supported | {d['judge_claims_supported']} / "
                      f"{d['judge_drafts_fully_supported']} | {d['judge_claims']} claims in {d['judge_drafts']} drafts "
                      f"(judge: {', '.join(f'{m} ×{n}' for m, n in d['judge_models'].items() if n)}) |"]
        hc = d.get('hand_checked')
        lines += [f"| Drafts | hand check: all claims supported | "
                  f"{d.get('hand_claims_supported', 'pending')} | {hc or 0} drafts checked by a person |"]
    if s:
        lines += [f"| System | seconds per drafted case (median / p90) | {s['sec_per_drafted_case_median']} / "
                  f"{s['sec_per_drafted_case_p90']} | laptop CPU + Gemini API |",
                  f"| System | Rs per drafted case / Rs per 100 km² | {s['inr_per_drafted_case']} / {s['inr_per_100_km2']} | "
                  f"paid list price; free tier = Rs 0 |"]
    lines += ['', 'Details: `eval/results_summary.json`, `eval/results_agents.csv`, `eval/results_judge.csv`.']
    (EVAL / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def log_db(summary):
    from rag.db import connect
    with connect() as conn, conn.cursor() as cur:
        for layer in ('rag', 'agents', 'drafts', 'system'):
            flat = summary.get(layer, {})
            if layer == 'rag':
                flat = {f'{k}/{m}': v for k, d in flat.items() for m, v in d.items()}
            for metric, v in flat.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    cur.execute('insert into eval_runs (layer, metric, value, git_sha) values (%s, %s, %s, %s)',
                                (layer, metric, float(v), summary['git_sha']))
    print('logged to eval_runs')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-rag', action='store_true')
    ap.add_argument('--skip-agents', action='store_true')
    ap.add_argument('--no-judge', action='store_true')
    ap.add_argument('--cases', type=int, default=0, help='only the first N agent cases (quick check)')
    ap.add_argument('--log-db', action='store_true')
    a = ap.parse_args()

    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip() or 'unknown'
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    summary = {'run_at': time.strftime('%Y-%m-%d %H:%M'), 'git_sha': sha + ('+dirty' if dirty else ''),
               'model': json.load(open(EVAL / 'model_metrics.json', encoding='utf-8'))}
    if not a.skip_rag:
        summary['rag'] = eval_rag()
    if not a.skip_agents:
        cases = load_jsonl('agent_cases.jsonl')
        cases = cases[:a.cases] if a.cases else cases
        rows, judge_rows = eval_agents(cases, not a.no_judge)
        summary['agents'] = summarize_agents(rows)
        summary['drafts'] = summarize_drafts(rows, hand_sheet(rows))
        summary['system'] = summarize_system(rows)
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k in ('whatsapp', 'letter'), k))
        with open(EVAL / 'results_agents.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        if judge_rows:
            with open(EVAL / 'results_judge.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=['change_id', 'claim', 'support', 'why'])
                w.writeheader()
                w.writerows(judge_rows)
    (EVAL / 'results_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    write_report(summary)
    for k in ('rag', 'agents', 'drafts', 'system'):
        if k in summary:
            print(f'\n== {k}\n' + json.dumps(summary[k], indent=2, default=str))
    print('\nwrote eval/RESULTS.md')
    if a.log_db:
        log_db(summary)


if __name__ == '__main__':
    main()
