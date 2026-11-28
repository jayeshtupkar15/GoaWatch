"""Eval scoring rules (pure functions, no database / LLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))

from scoring import MAIN_DOC, fact_checks, matches, score_case, unexpected_numbers  # noqa: E402

R = lambda c, d=MAIN_DOC: {'doc': d, 'clause': c}   # noqa: E731


def test_clause_prefix_matching():
    assert matches('5.3(ii)(a)', ['5.3(ii)'])
    assert not matches('1(ii)', ['1(i)'])
    assert not matches('5.3(iii)(b)', ['5.3(ii)'])


def test_ndz_clause_is_forbidden_200_to_500_m():
    case = {'zones': ['CRZ_500m'], 'expected': 'drafted', 'category': 'crz_beyond_ndz'}
    bad = score_case(case, {'outcome': 'drafted', 'rules': [R('5.3(ii)(a)'), R('7(i)')]})
    assert bad['n_forbidden'] == 1 and bad['category_ok'] is False
    good = score_case(case, {'outcome': 'drafted', 'rules': [R('5.3(iii)(b)'), R('7(i)')]})
    assert good['n_forbidden'] == 0 and good['category_ok'] and good['n_acceptable'] == 2


def test_annexure_clause_with_same_number_does_not_count():
    case = {'zones': ['water_buffer_50m'], 'expected': 'drafted', 'category': 'creek_ndz'}
    s = score_case(case, {'outcome': 'drafted', 'rules': [R('1(ii)', 'CRZ Notification 2019 – Annexure-I')]})
    assert s['category_ok'] is False and s['n_acceptable'] == 0


def test_refusal_and_drop_outcomes():
    paddy = {'zones': ['paddy'], 'expected': 'insufficient_evidence', 'category': None}
    assert score_case(paddy, {'outcome': 'insufficient_evidence', 'rules': []})['outcome_ok']
    assert not score_case(paddy, {'outcome': 'drafted', 'rules': [R('4(iv)')]})['outcome_ok']


def test_unexpected_numbers():
    allowed = {'1500', '15.52608', '73.76256', '2023', '2026', '7', '500', '2.3.3'}
    assert unexpected_numbers('About 1,500 m² at 15.52608, 73.76256 (2023-2026), para 2.3.3.', allowed) == []
    assert unexpected_numbers('A 3-storey hotel of 1500 m²', allowed) == ['3']


def test_fact_checks_catch_wrong_area():
    ev = {'area_m2': 1500, 'lat': 15.52608, 'lon': 73.76256, 'place': 'near Candolim (approx.)',
          'period': '2023-01-01 to 2026-04-30', 'map': 'https://maps.google.com/?q=15.52608,73.76256'}
    wa = f"Potential change near Candolim (15.52608, 73.76256), 2023-2026, 1500 m², para 7(i). {ev['map']}"
    letter = ('Near Candolim at 15.52608, 73.76256, about 1,500 m² between 2023 and 2026. Boundaries are '
              'approximate; pixels are 10 m; existing approvals cannot be known.')
    ok = fact_checks(ev, 46, [{'kind': 'whatsapp', 'lang': 'en', 'body': wa},
                              {'kind': 'letter', 'lang': 'en', 'body': letter}], ['7(i)'])
    assert ok['all'], ok
    bad = fact_checks(ev, 46, [{'kind': 'whatsapp', 'lang': 'en', 'body': wa.replace('1500', '2500')},
                               {'kind': 'letter', 'lang': 'en', 'body': letter}], ['7(i)'])
    assert not bad['area'] and '2500' in bad['unexpected']
