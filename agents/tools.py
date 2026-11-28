"""Tools the agents use. Each reads from Supabase (or the rule index) and returns plain dicts.

    get_change(id)     one detected change: dates, area, confidence, centroid, polygon
    check_zones(id)    protected zones it intersects (PostGIS ST_Intersects via check_zones())
    get_chips(id)      signed, time-limited URLs for the before/after images in Storage
    search_rules(q)    clause-level CRZ rule search (Phase 3 retriever)
"""
import json
import os
import urllib.request
from functools import lru_cache

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from rag.db import connect
from rag.retrieve import search

SUPABASE_URL = os.getenv('SUPABASE_URL', '').rstrip('/')
DRY_RUN = False   # True = reads still hit Supabase, writes are skipped (used by eval/run_eval.py)
_conn = None


def db():
    """One reusable autocommit connection (reconnects if dropped)."""
    global _conn
    if _conn is None or _conn.closed:
        _conn = connect()
        _conn.autocommit = True
    return _conn


def _run(fn):
    """Run fn(connection); reconnect once if the server dropped an idle connection (long-lived app)."""
    global _conn
    try:
        return fn(db())
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        _conn = None
        return fn(db())


def query(sql, args=()):
    def go(conn):
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, args)
            return [dict(r) for r in cur.fetchall()] if cur.description else []
    return _run(go)


def execute(sql, args=()):
    if DRY_RUN:
        return -1 if 'returning' in sql.lower() else None

    def go(conn):
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchone()[0] if cur.description else None
    return _run(go)


def get_change(change_id):
    rows = query("""
        select id, date_before, date_after, area_m2, confidence, chip_before, chip_after, status,
               ST_Y(ST_Centroid(geom)) as lat, ST_X(ST_Centroid(geom)) as lon
        from changes where id = %s""", (change_id,))
    if not rows:
        raise ValueError(f'change {change_id} not found')
    c = rows[0]
    c['date_before'], c['date_after'] = str(c['date_before']), str(c['date_after'])
    return c


def check_zones(change_id):
    rows = query('select distinct zone_type, is_approx from check_zones(%s) order by zone_type', (change_id,))
    return rows


def _sign(path, expires=7 * 24 * 3600):
    key = os.getenv('SUPABASE_KEY', '').strip()
    if not (path and key and SUPABASE_URL):
        return None
    req = urllib.request.Request(f'{SUPABASE_URL}/storage/v1/object/sign/chips/{path}',
                                 data=json.dumps({'expiresIn': expires}).encode(),
                                 headers={'apikey': key, 'Authorization': f'Bearer {key}',
                                          'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return SUPABASE_URL + '/storage/v1' + json.load(r)['signedURL']
    except Exception:  # noqa: BLE001 — missing image should not stop the case
        return None


def get_chips(change_id):
    c = get_change(change_id)
    return {'before': _sign(c['chip_before']), 'after': _sign(c['chip_after']),
            'before_path': c['chip_before'], 'after_path': c['chip_after']}


@lru_cache(maxsize=256)
def _cached_search(q, k):
    return tuple(search(q, k))


def search_rules(q, k=4):
    out = []
    for h in _cached_search(q, k):
        body = h.content.split('\n', 1)[-1]
        out.append({'id': h.id, 'doc': h.doc, 'clause': h.clause, 'page': h.page,
                    'cite': h.cite(), 'text': body[len(h.clause) + 2:] if body.startswith(h.clause) else body})
    return out


__all__ = ['get_change', 'check_zones', 'get_chips', 'search_rules', 'query', 'execute', 'Json']
