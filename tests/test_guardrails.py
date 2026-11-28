"""Guardrails: the golden rule, privacy, word limit, and citation checks."""
from agents.guardrails import MAX_WHATSAPP_WORDS, problems, word_count

ALLOWED = ['5.3(ii)(a)', '7(i)']


def test_clean_draft_passes():
    text = ('Potential change for review near Calangute, 15.54, 73.75; 2023-2026; ~500 m²; '
            'approx. 200 m NDZ; para 5.3(ii)(a). https://maps.google.com/?q=15.54,73.75')
    assert problems(text, ALLOWED, MAX_WHATSAPP_WORDS) == []


def test_map_link_not_counted():
    assert word_count('one two three https://maps.google.com/?q=1,2') == 3


def test_too_long_is_flagged():
    assert any('too long' in p for p in problems('word ' * 31, ALLOWED, MAX_WHATSAPP_WORDS))


def test_never_says_illegal():
    for bad in ('This is an illegal building', 'built illegally', 'a clear violation of CRZ',
                'unauthorised structure', 'the owner is guilty'):
        assert any('forbidden word' in p for p in problems(bad, ALLOWED)), bad


def test_no_people_named():
    assert any('person' in p for p in problems('Structure owned by a local hotelier', ALLOWED))
    assert any('person' in p for p in problems('Built by Mr. Fernandes last year', ALLOWED))


def test_no_overclaiming_in_model_text():
    for bad in ('Potential new construction for review', 'a new building near the beach',
                'The site is located in CRZ-III', 'it falls within CRZ II'):
        assert any('over-claims' in p for p in problems(bad, ALLOWED)), bad
    ok = 'the CRZ category (CRZ-II or CRZ-III) is not confirmed; potential change for review'
    assert problems(ok, ALLOWED) == []
    # a reviewer who has looked at the images may call it a building
    assert problems('Potential new building for review', ALLOWED, model_text=False) == []


def test_only_retrieved_clauses_may_be_cited():
    assert problems('see para 5.3(ii)(a) and para 7(i)', ALLOWED) == []
    assert problems('see para 5.3', ALLOWED) == []                      # parent of a cited clause
    assert any('not among' in p for p in problems('see para 8(v)', ALLOWED))
