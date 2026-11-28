"""Clause parser on the real CRZ Notification PDF (skipped if the PDF is not present)."""
import json
from pathlib import Path

import pytest

from rag.chunker import clause_chunks, fixed_chunks, load, roman_to_int

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / 'docs' / 'legal' / 'CRZ_Notification_2019_with_amendments.pdf'
pytestmark = pytest.mark.skipif(not PDF.exists(), reason='CRZ PDF not downloaded')


@pytest.fixture(scope='module')
def parsed():
    return load(PDF)


def test_roman_numerals():
    assert [roman_to_int(s) for s in ('i', 'iv', 'ix', 'xiv', 'xx')] == [1, 4, 9, 14, 20]


def test_key_clauses_found(parsed):
    keys = {u.key for u in parsed[0]}
    for k in ('Notification|1(i)(a)', 'Notification|2.3.1', 'Notification|2.3.2',
              'Notification|5.3(ii)(a)', 'Notification|5.3(iii)(b)', 'Notification|10.4',
              'Annexure-III|2(vii)', 'Annexure-I|1.9(iii)(a)'):
        assert k in keys, k


def test_ndz_clause_text(parsed):
    u = next(u for u in parsed[0] if u.key == 'Notification|5.3(ii)(a)')
    assert u.text.startswith('(a) No construction shall be permitted within NDZ')
    assert 'Regulation of activities in NDZ' in u.context          # parent heading kept as context


def test_every_eval_answer_is_reachable(parsed):
    units, oms = parsed
    for strategy in (clause_chunks, fixed_chunks):
        chunks = strategy(units, oms)
        covered = {c for ch in chunks for c in ch.covers}
        for f in ('questions.jsonl', 'questions_heldout.jsonl'):
            for line in open(ROOT / 'eval' / f, encoding='utf-8'):
                q = json.loads(line)
                assert any(c == a or c.startswith(a + '(') for a in q['answers'] for c in covered), \
                    (strategy.__name__, q['id'])
