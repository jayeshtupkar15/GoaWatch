"""GoaWatch REST API (FastAPI).

    uvicorn api.main:app --reload            then open http://127.0.0.1:8000/docs

Read endpoints are open. Endpoints that call the LLM or record a decision need the header
X-Reviewer-Key = REVIEWER_PASSWORD (from .env); without that variable they are switched off.
Nothing is ever sent to an authority: a decision only marks drafts in Supabase.
"""
import os
import secrets
from functools import lru_cache
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents import service
from agents.graph import get_graph

app = FastAPI(title='GoaWatch API', version='0.6',
              description='Potential coastal / land-use changes in Goa for human review. '
                          'GoaWatch never says "illegal"; a human always decides.')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET', 'POST'], allow_headers=['*'])


@lru_cache(maxsize=1)
def graph():
    return get_graph()


def reviewer(x_reviewer_key: Optional[str] = Header(default=None)):
    expected = os.getenv('REVIEWER_PASSWORD', '')
    if not expected:
        raise HTTPException(403, 'review actions are disabled (REVIEWER_PASSWORD is not set)')
    if not x_reviewer_key or not secrets.compare_digest(x_reviewer_key, expected):
        raise HTTPException(401, 'missing or wrong X-Reviewer-Key')


class RunIn(BaseModel):
    languages: list[Literal['mr', 'kok']] = []


class DecisionIn(BaseModel):
    decision: Literal['approved', 'edited', 'rejected']
    whatsapp: Optional[str] = None
    letter: Optional[str] = None


@app.get('/health')
def health():
    return {'ok': True}


@app.get('/stats')
def stats():
    return service.stats()


@app.get('/changes', summary='All detected spots with their case outcome (GeoJSON)')
def changes():
    return service.changes_geojson()


@app.get('/zones', summary='Approximate protected zones (GeoJSON)')
def zones():
    return service.zones_geojson()


@app.get('/cases/{change_id}', summary='Evidence, zones, cited rules and drafts for one spot')
def case(change_id: int):
    try:
        return service.case_detail(change_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.post('/cases/{change_id}/run', dependencies=[Depends(reviewer)],
          summary='Run the agents up to the human-review pause')
def run(change_id: int, body: RunIn = RunIn()):
    try:
        s = service.run_case(graph(), change_id, body.languages)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return {'change_id': change_id, 'outcome': s.get('outcome'), 'reason': s.get('reason'),
            'waiting_for_review': s['waiting_for_review'],
            'rules': [{'cite': r['cite'], 'reason': r['reason']} for r in s.get('rules') or []],
            'drafts': s.get('drafts') or []}


@app.post('/cases/{change_id}/decision', dependencies=[Depends(reviewer)],
          summary='Approve, edit or reject the paused drafts (nothing is sent)')
def decision(change_id: int, body: DecisionIn):
    try:
        return service.decide(graph(), change_id, body.decision,
                              {'whatsapp': body.whatsapp, 'letter': body.letter})
    except ValueError as e:
        raise HTTPException(400, str(e))
