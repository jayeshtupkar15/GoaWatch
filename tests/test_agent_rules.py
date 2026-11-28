"""Agent rules that do not need the database or the LLM."""
from agents.graph import CRZ_ZONES, NDZ_CLAUSES, NDZ_ZONES, facts, village


def _state(zones):
    return {'change_id': 1, 'zones': zones,
            'evidence': {'place': 'near Calangute (approx.)', 'lat': 15.54, 'lon': 73.75,
                         'period_text': 'between the 2023 and 2026 images', 'area_m2': 500,
                         'confidence': 0.9, 'zones': zones, 'source': 'Sentinel-2'}}


def test_village_bands():
    assert village(15.51) == 'Candolim'
    assert village(15.54) == 'Calangute'
    assert village(15.57) == 'Baga / Arpora'


def test_not_in_ndz_note_only_when_200_to_500_m():
    assert 'NOT inside the approximate No Development Zone' in facts(_state(['CRZ_500m']))
    assert 'NOT inside' not in facts(_state(['CRZ_500m', 'NDZ_200m']))
    assert 'NOT inside' not in facts(_state(['water_buffer_50m']))     # creek NDZ, para 2.3.3


def test_paddy_and_wetland_alone_are_outside_crz_scope():
    assert not {'paddy'} & CRZ_ZONES
    assert not {'paddy', 'wetland'} & CRZ_ZONES
    assert {'paddy', 'water_buffer_50m'} & CRZ_ZONES


def test_ndz_clause_filter_targets():
    assert '5.3(ii)(a)'.startswith(NDZ_CLAUSES)
    assert '2.3.2'.startswith(NDZ_CLAUSES)
    assert not '5.3(iii)(b)'.startswith(NDZ_CLAUSES)
    assert not '7(i)'.startswith(NDZ_CLAUSES)
    assert 'water_buffer_50m' in NDZ_ZONES and 'CRZ_500m' not in NDZ_ZONES
