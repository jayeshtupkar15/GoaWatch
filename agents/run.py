"""Command line for the GoaWatch agents.

    python -m agents.run list [-n 25]                 detections, zone hits, status
    python -m agents.run case <change_id> [--translate mr,kok]
                                                      run one case up to the human-review pause
    python -m agents.run batch [-n 10] [--dropped 2]  run several (protected-zone hits first)
    python -m agents.run pending                      cases waiting for a decision
    python -m agents.run show <change_id>             the drafts of one case
    python -m agents.run decide <change_id> approved|rejected
    python -m agents.run decide <change_id> edited --whatsapp "new text" [--letter-file path]
"""
import argparse
import sys
import time

from agents import tools
from agents.graph import get_graph, thread
from agents.guardrails import MAX_WHATSAPP_WORDS, problems

sys.stdout.reconfigure(encoding='utf-8')


def list_changes(n):
    rows = tools.query("""
        select c.id, round(c.confidence::numeric, 2) as conf, c.area_m2::int as area, c.status,
               coalesce(array_agg(distinct z.zone_type) filter (where z.id is not null), '{}') as zones
        from changes c left join zones z on ST_Intersects(c.geom, z.geom)
        group by c.id
        order by (count(z.id) > 0) desc, c.confidence desc
        limit %s""", (n,))
    for r in rows:
        print(f"#{r['id']:<4} conf {r['conf']}  {r['area']:>5} m²  {r['status']:9s}  {', '.join(r['zones']) or '-'}")
    return rows


def run_case(graph, change_id, languages=()):
    cfg = thread(change_id)
    try:
        graph.checkpointer.delete_thread(cfg['configurable']['thread_id'])   # fresh run
    except Exception:  # noqa: BLE001
        pass
    t = time.time()
    s = graph.invoke({'change_id': change_id, 'languages': list(languages), 'usage': []}, cfg)
    secs = time.time() - t
    paused = graph.get_state(cfg).next == ('approve',)
    print(f"\n=== change #{change_id} → case #{s.get('case_id')} | {s.get('outcome') or 'kept'} | "
          f"{secs:.1f}s{' | WAITING FOR REVIEW' if paused else ''}")
    print(f"triage: score {s.get('triage_score')} — {s.get('reason')}")
    for r in s.get('rules') or []:
        print(f"rule:   {r['cite']} — {r['reason']}")
    for d in s.get('drafts') or []:
        print(f"\n[{d['kind']} · {d['lang']}]\n{d['body']}")
    return s, secs


def batch(graph, n, dropped, languages):
    rows = tools.query("""
        select c.id, count(z.id) as hits from changes c left join zones z on ST_Intersects(c.geom, z.geom)
        group by c.id order by c.confidence desc""")
    ids = [r['id'] for r in rows if r['hits']][:n] + [r['id'] for r in rows if not r['hits']][:dropped]
    summary = []
    for cid in ids:
        s, secs = run_case(graph, cid, languages)
        summary.append((cid, s.get('outcome') or 'kept', secs,
                        sum(u.get('in_tokens') or 0 for u in s.get('usage', [])),
                        sum(u.get('out_tokens') or 0 for u in s.get('usage', []))))
    print('\n=== batch summary')
    for cid, outcome, secs, tin, tout in summary:
        print(f"#{cid:<4} {outcome:22s} {secs:5.1f}s  tokens in {tin:5d} out {tout:4d}")


def pending():
    rows = tools.query("""select c.change_id, c.id as case_id, c.outcome, round(c.triage_score::numeric, 2) as score,
                                 c.reason from cases c where c.status = 'awaiting_approval' order by c.triage_score desc""")
    for r in rows:
        print(f"change #{r['change_id']:<4} case #{r['case_id']:<4} {r['outcome']:22s} score {r['score']}  {r['reason'][:80]}")
    print(f'{len(rows)} case(s) waiting for review')


def show(change_id):
    rows = tools.query("""select d.kind, d.lang, d.body, d.decision from drafts d join cases c on c.id = d.case_id
                          where c.change_id = %s order by d.id""", (change_id,))
    for r in rows:
        print(f"\n[{r['kind']} · {r['lang']} · {r['decision'] or 'pending'}]\n{r['body']}")


def decide(graph, change_id, decision, whatsapp=None, letter_file=None):
    cfg = thread(change_id)
    if graph.get_state(cfg).next != ('approve',):
        sys.exit(f'change #{change_id} is not waiting for review (run "case {change_id}" first)')
    edits = {}
    if decision == 'edited':
        if whatsapp:
            edits['whatsapp'] = whatsapp
        if letter_file:
            edits['letter'] = open(letter_file, encoding='utf-8').read()
        if not edits:
            sys.exit('an edited decision needs --whatsapp and/or --letter-file')
        allowed = [r['clause'] for r in graph.get_state(cfg).values.get('rules') or []]
        issues = [f'{k}: {p}' for k, body in edits.items()
                  for p in problems(body, allowed, MAX_WHATSAPP_WORDS if k == 'whatsapp' else None,
                                    model_text=False)]
        if issues:   # human edits follow the same golden rule as model drafts
            sys.exit('edit not saved — fix these first:\n- ' + '\n- '.join(issues))
    graph.update_state(cfg, {'decision': decision, 'edits': edits})
    graph.invoke(None, cfg)
    print(f'change #{change_id}: {decision}. Nothing has been sent — drafts are marked {decision} in Supabase.')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list'); p.add_argument('-n', type=int, default=25)
    p = sub.add_parser('case'); p.add_argument('change_id', type=int); p.add_argument('--translate', default='')
    p = sub.add_parser('batch'); p.add_argument('-n', type=int, default=10)
    p.add_argument('--dropped', type=int, default=2); p.add_argument('--translate', default='')
    sub.add_parser('pending')
    p = sub.add_parser('show'); p.add_argument('change_id', type=int)
    p = sub.add_parser('decide'); p.add_argument('change_id', type=int)
    p.add_argument('decision', choices=['approved', 'edited', 'rejected'])
    p.add_argument('--whatsapp'); p.add_argument('--letter-file')
    a = ap.parse_args()

    langs = [x for x in getattr(a, 'translate', '').split(',') if x]
    if a.cmd == 'list':
        list_changes(a.n)
    elif a.cmd == 'pending':
        pending()
    elif a.cmd == 'show':
        show(a.change_id)
    else:
        graph = get_graph()
        if a.cmd == 'case':
            run_case(graph, a.change_id, langs)
        elif a.cmd == 'batch':
            batch(graph, a.n, a.dropped, langs)
        elif a.cmd == 'decide':
            decide(graph, a.change_id, a.decision, a.whatsapp, a.letter_file)


if __name__ == '__main__':
    main()
