"""GoaWatch case graph (LangGraph).

    triage ──keep──> evidence ──> legal ──> draft ──> [PAUSE: human review] ──> approve
       └──drop──> END

- triage   : rules, no LLM. Keep a change if it touches a mapped protected zone and is big enough.
- evidence : location, approximate village, period, area, confidence, signed image links.
- legal    : turns zone types into legal search terms, retrieves clauses (Phase 3), and the LLM
             picks which ones matter — only from what was retrieved.
- draft    : <=30-word WhatsApp report + formal letter; guardrails check every draft; one retry
             with feedback, then a safe template. Low confidence / no rule -> honest refusal.
- approve  : runs only after a human decision (approved / edited / rejected). Nothing is ever sent.

State is checkpointed per change (thread "change-<id>") in agents/checkpoints.sqlite, so a case can
wait for review across restarts.
"""
import operator
import os
import re
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agents import tools
from agents.guardrails import BANNED, MAX_WHATSAPP_WORDS, problems
from agents.llm import generate

PROMPTS = Path(__file__).parent / 'prompts'
SYSTEM = (PROMPTS / 'system.md').read_text(encoding='utf-8')
CHECKPOINT_DB = Path(__file__).parent / 'checkpoints.sqlite'

# ------------------------------------------------------------------ configuration
MIN_AREA_M2 = 200
MIN_CONFIDENCE = 0.50          # below this a case is kept but drafting is refused
MAX_RULES = 4
ZONE_WEIGHT = {'NDZ_200m': 1.0, 'HTL_50m': 1.0, 'wetland': 0.9, 'water': 0.8,
               'water_buffer_50m': 0.8, 'CRZ_500m': 0.6, 'paddy': 0.5}
ZONE_LABEL = {'HTL_50m': 'within approx. 50 m of the High Tide Line',
              'NDZ_200m': 'within approx. 200 m of the High Tide Line (No Development Zone)',
              'CRZ_500m': 'within approx. 500 m of the High Tide Line (CRZ)',
              'water': 'on a mapped water body',
              'water_buffer_50m': 'within approx. 50 m of a creek or river',
              'paddy': 'on mapped paddy / farmland (OpenStreetMap)',
              'wetland': 'on a mapped wetland'}
# Legal vocabulary per zone (Phase 3 held-out showed plain-language queries miss NDZ rules)
ZONE_QUERIES = {
    'HTL_50m': ['Is new construction permitted within the No Development Zone of CRZ-III?',
                'No Development Zone of 50 metres from the HTL in CRZ-III A'],
    'NDZ_200m': ['Is new construction permitted within the No Development Zone of CRZ-III?',
                 'No Development Zone of 200 metres from the HTL in CRZ-III B'],
    'CRZ_500m': ['Construction or reconstruction of dwelling units in CRZ-III beyond the No Development Zone',
                 'Construction of buildings in CRZ-II only on the landward side of an existing road'],
    'water_buffer_50m': ['CRZ along tidal influenced water bodies up to 50 metres or the width of the creek',
                         'No Development Zone along tidal influenced water bodies in CRZ-III'],
    'water': ['Land reclamation, bunding or disturbing the natural course of seawater'],
    'wetland': ['Mangroves, salt marshes and mudflats as ecologically sensitive CRZ-IA areas'],
    'paddy': ['Land reclamation, bunding or disturbing the natural course of seawater'],
}
COMMON_QUERY = 'Permitted project activities require prior CRZ clearance before commencement'
# Zones where the CRZ Notification applies. Paddy / wetland on their own are governed by Goa
# land-use law (e.g. conversion of agricultural land), which is not in the knowledge base.
CRZ_ZONES = {'HTL_50m', 'NDZ_200m', 'CRZ_500m', 'water_buffer_50m', 'water'}
NDZ_ZONES = {'HTL_50m', 'NDZ_200m', 'water_buffer_50m'}        # sea NDZ or creek NDZ (para 2.3.3)
NDZ_CLAUSES = ('5.3(ii)', '2.3.1', '2.3.2', '2.3.3')


def village(lat):
    """Approximate locality inside the pilot belt (latitude bands, not a gazetteer)."""
    if lat < 15.530:
        return 'Candolim'
    if lat < 15.555:
        return 'Calangute'
    return 'Baga / Arpora'


# ------------------------------------------------------------------ state + LLM schemas
class CaseState(TypedDict, total=False):
    change_id: int
    case_id: int
    languages: list
    change: dict
    zones: list
    keep: bool
    triage_score: float
    reason: str
    evidence: dict
    rules: list
    legal_summary: str
    outcome: str              # dropped | insufficient_evidence | drafted
    drafts: list
    draft_note: str           # set when drafts came from the safe template
    decision: str            # approved | edited | rejected (set by the reviewer)
    edits: dict               # {'whatsapp': '...', 'letter': '...'} when decision == 'edited'
    usage: Annotated[list, operator.add]


class RuleChoice(BaseModel):
    ref: int
    reason: str


class LegalOut(BaseModel):
    rules: list[RuleChoice]
    summary: str
    enough_evidence: bool


class DraftOut(BaseModel):
    whatsapp: str
    letter_subject: str
    letter_body: str


class TranslateOut(BaseModel):
    text: str


def facts(state):
    e, zones = state['evidence'], set(state['zones'])
    lines = [
        f"- Change ID: {state['change_id']}",
        f"- Place: {e['place']}; coordinates {e['lat']}, {e['lon']}",
        f"- Period: {e['period_text']}",
        f"- Approximate area: {e['area_m2']} m²",
        f"- Model confidence (calibrated): {e['confidence']}",
        f"- Zones (approximate): {'; '.join(e['zones'])}",
        f"- Source: {e['source']}",
        '- What was detected: the ground looks different between the two images. It may be a new roof '
        'or structure, cleared or filled land, or a demolition - the model cannot tell which',
    ]
    if zones & CRZ_ZONES and not zones & NDZ_ZONES:
        lines.append('- NOT inside the approximate No Development Zone (it is 200–500 m from the HTL); '
                     'do not cite No Development Zone rules')
    return '\n'.join(lines)


# ------------------------------------------------------------------ nodes
def triage(state):
    cid = state['change_id']
    c = tools.get_change(cid)
    zones = [z['zone_type'] for z in tools.check_zones(cid)]
    weights = [ZONE_WEIGHT[z] for z in zones if z in ZONE_WEIGHT]
    score = round(c['confidence'] * max(weights), 3) if weights else 0.0
    if not weights:
        keep, reason = False, 'outside all mapped protected zones'
    elif c['area_m2'] < MIN_AREA_M2:
        keep, reason = False, f'smaller than {MIN_AREA_M2} m²'
    else:
        keep, reason = True, f"touches {', '.join(zones)}; confidence {c['confidence']:.2f}"

    tools.execute('delete from cases where change_id = %s', (cid,))      # re-run replaces old case
    case_id = tools.execute(
        'insert into cases (change_id, zone_hits, triage_score, status, outcome, reason) '
        'values (%s, %s, %s, %s, %s, %s) returning id',
        (cid, tools.Json(zones), score, 'open' if keep else 'closed', None if keep else 'dropped', reason))
    tools.execute("update changes set status = 'triaged' where id = %s", (cid,))
    return {'case_id': case_id, 'change': c, 'zones': zones, 'keep': keep, 'triage_score': score,
            'reason': reason, 'outcome': None if keep else 'dropped'}


def keep_or_drop(state):
    return 'keep' if state['keep'] else 'drop'


def evidence(state):
    c, cid = state['change'], state['change_id']
    lat, lon = round(c['lat'], 5), round(c['lon'], 5)
    ev = {'lat': lat, 'lon': lon, 'place': f"near {village(lat)} (approx.)",
          'period': f"{c['date_before']} to {c['date_after']}",
          'period_text': f"between the {c['date_before'][:4]} and {c['date_after'][:4]} dry-season satellite images",
          'area_m2': int(round(c['area_m2'])), 'confidence': round(c['confidence'], 2),
          'zones': [ZONE_LABEL.get(z, z) for z in state['zones']],
          'map': f'https://maps.google.com/?q={lat},{lon}',
          'source': 'Sentinel-2 satellite imagery (10 m), GoaWatch change model v2',
          'chips': tools.get_chips(cid)}
    tools.execute('update cases set evidence = %s, updated_at = now() where id = %s',
                  (tools.Json(ev), state['case_id']))
    return {'evidence': ev}


def legal(state):
    queries = list(dict.fromkeys([q for z in state['zones'] for q in ZONE_QUERIES.get(z, [])] + [COMMON_QUERY]))
    cands, seen = [], set()
    for q in queries:
        for h in tools.search_rules(q, k=3):
            if h['id'] not in seen:
                seen.add(h['id'])
                cands.append(h)
    cands = cands[:10]

    usage, outcome, zones = [], 'drafted', set(state['zones'])
    if state['evidence']['confidence'] < MIN_CONFIDENCE:
        chosen, summary = [], ''
        outcome, reason = 'insufficient_evidence', (
            f"model confidence {state['evidence']['confidence']} is below {MIN_CONFIDENCE}")
    elif not zones & CRZ_ZONES:
        chosen, summary = [], ''
        outcome, reason = 'insufficient_evidence', (
            'only on mapped paddy/farmland or wetland, outside the mapped coastal zone; the Goa land-use '
            'rules that govern this (e.g. conversion of agricultural land) are not in the GoaWatch legal '
            'knowledge base yet')
    else:
        excerpts = '\n\n'.join(f"[{i}] {h['cite']}\n{h['text'][:700]}" for i, h in enumerate(cands, 1))
        prompt = (PROMPTS / 'legal.md').read_text(encoding='utf-8').format(facts=facts(state), excerpts=excerpts)
        try:
            out, use = generate(prompt, LegalOut, 'legal', system=SYSTEM)
            usage.append(use)
            refs = list(dict.fromkeys(r.ref for r in out.rules if 1 <= r.ref <= len(cands)))[:MAX_RULES]
            why = {r.ref: r.reason for r in out.rules}
            chosen = [{**cands[r - 1], 'reason': why[r]} for r in refs]
            if not zones & NDZ_ZONES:            # code-level backstop for the prompt instruction
                chosen = [c for c in chosen if not c['clause'].startswith(NDZ_CLAUSES)]
            summary = out.summary if not BANNED.search(out.summary) else ''
            enough = out.enough_evidence and bool(chosen)
        except RuntimeError as e:                       # LLM down: keep the top retrieval matches
            chosen = [{**h, 'reason': 'top retrieval match (LLM unavailable, not checked)'} for h in cands[:2]]
            summary, enough = '', bool(chosen)
            usage.append({'step': 'legal', 'model': None, 'error': str(e)[:200]})
        reason = state['reason']
        if not enough:
            outcome, reason = 'insufficient_evidence', 'no applicable rule found among retrieved clauses'

    tools.execute('update cases set rules = %s, legal_summary = %s, outcome = %s, reason = %s, '
                  'updated_at = now() where id = %s',
                  (tools.Json(chosen), summary, outcome, reason, state['case_id']))
    return {'rules': chosen, 'legal_summary': summary, 'outcome': outcome, 'reason': reason, 'usage': usage}


def _template_drafts(state):
    e, r = state['evidence'], state['rules'][0]
    zone = e['zones'][0].replace('within ', '').replace('approx. ', '~')
    wa = (f"Potential change for review {e['place'].replace(' (approx.)', '')}, {e['lat']}, {e['lon']}; "
          f"{e['period'][:4]}–{e['period'][-10:-6]}; ~{e['area_m2']} m²; {zone}; para {r['clause']}.")
    cites = '\n'.join(f"- {x['doc']}, para {x['clause']}" for x in state['rules'])
    letter = (f"Subject: Request for site verification: potential change {e['place']}\n\n"
              f"To,\nThe Member Secretary,\nGoa Coastal Zone Management Authority\n\nSir/Madam,\n\n"
              f"Sentinel-2 satellite imagery (10 m) shows a potential land-use change of about {e['area_m2']} m² "
              f"at {e['lat']}, {e['lon']} ({e['place']}), {e['period_text']}. The site appears to lie "
              f"{'; '.join(e['zones'])}. Zone boundaries are approximate and the CRZ category is not confirmed.\n\n"
              f"The following provisions may be relevant:\n{cites}\n\n"
              f"We request a site inspection to verify this change. Existing approvals, if any, cannot be known "
              f"from imagery.\n\nYours faithfully,\n[Name], GoaWatch volunteer reviewer")
    return wa, letter


def draft(state):
    e, usage, note = state.get('evidence', {}), [], ''
    if state['outcome'] == 'insufficient_evidence':
        drafts = [{'kind': 'refusal', 'lang': 'en',
                   'body': (f"Not enough evidence to draft a complaint for change #{state['change_id']}: "
                            f"{state['reason']}. Suggested action: look at the before/after images; "
                            f"no message to authorities.")}]
    else:
        allowed = [r['clause'] for r in state['rules']]
        rules_txt = '\n'.join(f"- {r['doc']}, para {r['clause']}: {r['text'][:300]}" for r in state['rules'])
        template = (PROMPTS / 'draft.md').read_text(encoding='utf-8')
        feedback, issues, out = '', ['not generated'], None
        for _ in range(2):
            try:
                out, use = generate(template.format(facts=facts(state), rules=rules_txt, feedback=feedback),
                                    DraftOut, 'draft', system=SYSTEM)
                usage.append(use)
            except RuntimeError as err:
                usage.append({'step': 'draft', 'model': None, 'error': str(err)[:200]})
                break
            # clean first, check what will actually be shown (a dropped "Subject:" line once took the
            # coordinates with it)
            body = '\n'.join(l for l in out.letter_body.strip().splitlines()
                             if not l.strip().lower().startswith('subject:')).strip()   # no repeated subject
            body = re.sub(r'\n\s*\n(\s*\n)+', '\n\n', body)                              # max one blank line
            wa, letter = out.whatsapp.strip(), f'Subject: {out.letter_subject.strip()}\n\n{body}'
            issues = (problems(wa, allowed, MAX_WHATSAPP_WORDS) + problems(letter, allowed)
                      + [f'the {name} must include the coordinates exactly as given: {e["lat"]}, {e["lon"]}'
                         for name, txt in (('whatsapp', wa), ('letter body', body))
                         if not (str(e['lat']) in txt and str(e['lon']) in txt)])
            if not issues:
                break
            feedback = 'Your previous draft had these problems. Fix all of them:\n- ' + '\n- '.join(issues)
        if issues:
            wa, letter = _template_drafts(state)
            note = f" Drafts from safe template (model output failed checks: {'; '.join(issues)[:200]})."
        drafts = [{'kind': 'whatsapp', 'lang': 'en', 'body': f"{wa} {e['map']}"},
                  {'kind': 'letter', 'lang': 'en', 'body': letter}]
        for lang in state.get('languages') or []:
            name = {'mr': 'Marathi', 'kok': 'Konkani (Devanagari script)'}.get(lang, lang)
            try:
                t, use = generate(f'Translate this short report into {name}. Keep numbers, coordinates and '
                                  f'"para" references unchanged. Do not add anything.\n\n{wa}',
                                  TranslateOut, f'translate_{lang}', system=SYSTEM)
                usage.append(use)
                drafts.append({'kind': 'whatsapp', 'lang': lang,
                               'body': f"{t.text.strip()} {e['map']} (machine translation — check before use)"})
            except RuntimeError:
                pass

    for d in drafts:
        tools.execute('insert into drafts (case_id, kind, lang, body) values (%s, %s, %s, %s)',
                      (state['case_id'], d['kind'], d['lang'], d['body']))
    tools.execute("update cases set status = 'awaiting_approval', reason = reason || %s, usage = %s, "
                  'updated_at = now() where id = %s',
                  (note, tools.Json((state.get('usage') or []) + usage), state['case_id']))
    if state['outcome'] == 'drafted':
        tools.execute("update changes set status = 'drafted' where id = %s", (state['change_id'],))
    return {'drafts': drafts, 'usage': usage, 'draft_note': note}


def approve(state):
    decision = state.get('decision')
    if decision not in ('approved', 'edited', 'rejected'):
        raise ValueError('decision must be approved, edited or rejected')
    for kind, body in (state.get('edits') or {}).items():
        tools.execute('update drafts set original_body = coalesce(original_body, body), body = %s '
                      "where case_id = %s and kind = %s and lang = 'en'", (body, state['case_id'], kind))
    tools.execute('update drafts set decision = %s, decided_at = now() where case_id = %s',
                  (decision, state['case_id']))
    tools.execute('update cases set status = %s, updated_at = now() where id = %s', (decision, state['case_id']))
    if state['outcome'] == 'drafted':
        tools.execute('update changes set status = %s where id = %s',
                      ('rejected' if decision == 'rejected' else 'approved', state['change_id']))
    return {}


# ------------------------------------------------------------------ graph
def build(checkpointer):
    g = StateGraph(CaseState)
    for name, fn in [('triage', triage), ('evidence', evidence), ('legal', legal),
                     ('draft', draft), ('approve', approve)]:
        g.add_node(name, fn)
    g.add_edge(START, 'triage')
    g.add_conditional_edges('triage', keep_or_drop, {'keep': 'evidence', 'drop': END})
    g.add_edge('evidence', 'legal')
    g.add_edge('legal', 'draft')
    g.add_edge('draft', 'approve')
    g.add_edge('approve', END)
    return g.compile(checkpointer=checkpointer, interrupt_before=['approve'])   # human step


CHECKPOINT_TABLES = ('checkpoints', 'checkpoint_blobs', 'checkpoint_writes', 'checkpoint_migrations')


def _postgres_saver():
    """Checkpoints in Supabase Postgres, so a case paused on the laptop can be approved from the
    hosted app (Streamlit Cloud's disk is wiped on restart)."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.conninfo import make_conninfo
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    from rag.db import db_params
    pool = ConnectionPool(make_conninfo(**db_params()), min_size=1, max_size=4, open=True,
                          check=ConnectionPool.check_connection,
                          kwargs={'autocommit': True, 'prepare_threshold': 0, 'row_factory': dict_row})
    saver = PostgresSaver(pool)
    saver.setup()                                            # idempotent migrations
    with pool.connection() as conn:                          # not readable through the public Data API
        for t in CHECKPOINT_TABLES:
            conn.execute(f'alter table if exists public.{t} enable row level security')
    return saver


def get_graph(kind=None):
    """kind = 'postgres' (default, durable) or 'sqlite' (offline / local only); env CHECKPOINTER."""
    kind = (kind or os.getenv('CHECKPOINTER', 'postgres')).lower()
    if kind == 'sqlite':
        return build(SqliteSaver(sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)))
    return build(_postgres_saver())


def thread(change_id):
    return {'configurable': {'thread_id': f'change-{change_id}'}}
