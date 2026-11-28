"""One service layer for the CLI (agents/run.py), the API (api/main.py) and the app (app/main.py).

    changes_geojson()                  every detected spot + its case outcome, for the map
    zones_geojson()                    protected zones (approximate), simplified for display
    case_detail(change_id)             evidence, zones, rules, drafts, signed image links
    run_case(graph, change_id)         run the agents up to the human-review pause
    decide(graph, change_id, ...)      resume the paused case with approved / edited / rejected
    stats()                            counts for the header

Errors a user can fix raise ValueError with a readable message (the API turns it into HTTP 400).
"""
import json

from agents import tools
from agents.graph import thread
from agents.guardrails import MAX_WHATSAPP_WORDS, problems

DECISIONS = ('approved', 'edited', 'rejected')
MAP_ZONES = ('HTL_50m', 'NDZ_200m', 'CRZ_500m', 'water_buffer_50m', 'paddy', 'wetland')


def changes_geojson():
    rows = tools.query("""
        select c.id, c.confidence, c.area_m2, c.status, c.date_before, c.date_after,
               ST_AsGeoJSON(c.geom, 6) as geom,
               ST_Y(ST_Centroid(c.geom)) as lat, ST_X(ST_Centroid(c.geom)) as lon,
               cs.id as case_id, cs.outcome, cs.status as case_status, cs.triage_score, cs.zone_hits
        from changes c left join cases cs on cs.change_id = c.id
        order by c.id""")
    feats = []
    for r in rows:
        geom = json.loads(r.pop('geom'))
        r['date_before'], r['date_after'] = str(r['date_before']), str(r['date_after'])
        r['zones'] = r.pop('zone_hits') or []
        feats.append({'type': 'Feature', 'geometry': geom, 'properties': r})
    return {'type': 'FeatureCollection', 'features': feats}


def zones_geojson(types=MAP_ZONES, tolerance=0.00003):
    rows = tools.query("""
        select zone_type, is_approx, source,
               ST_AsGeoJSON(ST_SimplifyPreserveTopology(geom, %s), 6) as geom
        from zones where zone_type = any(%s)""", (tolerance, list(types)))
    return {'type': 'FeatureCollection',
            'features': [{'type': 'Feature', 'geometry': json.loads(r.pop('geom')), 'properties': r}
                         for r in rows]}


def case_detail(change_id, sign_images=True):
    change = tools.get_change(change_id)
    cases = tools.query("""select id, outcome, status, reason, legal_summary, triage_score, zone_hits, rules,
                                  evidence, usage, updated_at from cases where change_id = %s""", (change_id,))
    case = cases[0] if cases else None
    drafts = tools.query("""select id, kind, lang, body, original_body, decision, decided_at from drafts
                            where case_id = %s order by id""", (case['id'],)) if case else []
    for x in [change, case or {}] + drafts:
        for k, v in list(x.items()):
            if hasattr(v, 'isoformat'):
                x[k] = v.isoformat()
    images = tools.get_chips(change_id) if sign_images else {}
    return {'change': change, 'case': case, 'drafts': drafts, 'images': images,
            'zones': [z['zone_type'] for z in tools.check_zones(change_id)]}


def run_case(graph, change_id, languages=()):
    """Fresh run of the case graph; returns the state at the review pause (or at the end if dropped)."""
    tools.get_change(change_id)                                   # ValueError if it does not exist
    cfg = thread(change_id)
    try:
        graph.checkpointer.delete_thread(cfg['configurable']['thread_id'])
    except Exception:  # noqa: BLE001 — nothing to delete on a first run
        pass
    state = graph.invoke({'change_id': change_id, 'languages': list(languages), 'usage': []}, cfg)
    state['waiting_for_review'] = graph.get_state(cfg).next == ('approve',)
    return state


def check_edits(graph, change_id, edits):
    """Reviewer edits follow the golden rule too (but may call it a building - they saw the images)."""
    allowed = [r['clause'] for r in graph.get_state(thread(change_id)).values.get('rules') or []]
    return [f'{k}: {p}' for k, body in edits.items()
            for p in problems(body, allowed, MAX_WHATSAPP_WORDS if k == 'whatsapp' else None, model_text=False)]


def decide(graph, change_id, decision, edits=None):
    if decision not in DECISIONS:
        raise ValueError(f'decision must be one of {DECISIONS}')
    cfg = thread(change_id)
    if graph.get_state(cfg).next != ('approve',):
        raise ValueError(f'change #{change_id} is not waiting for review (run the case first)')
    edits = {k: v.strip() for k, v in (edits or {}).items() if v and v.strip()}
    if decision == 'edited':
        if not edits:
            raise ValueError('an edited decision needs new WhatsApp and/or letter text')
        if issues := check_edits(graph, change_id, edits):
            raise ValueError('edit not saved — fix these first:\n- ' + '\n- '.join(issues))
    else:
        edits = {}
    graph.update_state(cfg, {'decision': decision, 'edits': edits})
    graph.invoke(None, cfg)
    return {'change_id': change_id, 'decision': decision,
            'note': f'Nothing has been sent — drafts are marked {decision}.'}


def stats():
    r = tools.query("""
        select count(*) as spots,
               count(*) filter (where cs.zone_hits is not null and jsonb_array_length(cs.zone_hits) > 0) as zone_hits,
               count(*) filter (where cs.status = 'awaiting_approval' and cs.outcome = 'drafted') as drafts_waiting,
               count(*) filter (where cs.outcome = 'drafted') as drafted,
               count(*) filter (where cs.outcome = 'insufficient_evidence') as refused,
               count(*) filter (where cs.status in ('approved', 'edited')) as approved,
               count(*) filter (where cs.status = 'rejected') as rejected,
               coalesce(sum(c.area_m2), 0) as area_m2
        from changes c left join cases cs on cs.change_id = c.id""")[0]
    return {k: (float(v) if k == 'area_m2' else int(v)) for k, v in r.items()}
