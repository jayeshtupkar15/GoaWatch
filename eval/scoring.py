"""Pure scoring functions for the Phase 5 evaluation (no database, no LLM — unit-tested in CI).

Legal expectations are written here independently of agents/graph.py, so the eval does not just
re-check the agent's own rules. A clause counts only if it comes from the main CRZ Notification 2019
(clause numbers such as "1(ii)" or "7(i)" repeat inside the annexures with different meanings).
"""
import re

MAIN_DOC = 'CRZ Notification 2019'

# What a correct citation must include, per hand-labelled case category
CATEGORY = {
    'sea_ndz': ['5.3(ii)', '2.3.1', '2.3.2'],         # NDZ rule / CRZ-III A-B NDZ definitions
    'creek_ndz': ['1(ii)', '2.3.3', '5.3(ii)'],       # CRZ + NDZ along tidal-influenced water bodies
    'crz_beyond_ndz': ['5.3(iii)', '5.2', '7(i)'],    # 200-500 m: CRZ-III beyond NDZ, CRZ-II, clearance
}
# Clauses that are reasonable to cite for each zone (used for citation precision)
ZONE_OK = {
    'HTL_50m': ['5.3(ii)', '2.3.1', '2.3.2'],
    'NDZ_200m': ['5.3(ii)', '2.3.1', '2.3.2'],
    'CRZ_500m': ['5.3(iii)', '5.2', '1(i)'],
    'water_buffer_50m': ['1(ii)', '2.3.3', '5.3(ii)', '4(iv)'],
    'water': ['1(ii)', '2.3.3', '4(iv)'],
}
ALWAYS_OK = ['7(i)']                                   # prior CRZ clearance applies to any CRZ project
NDZ_ONLY = ['5.3(ii)', '2.3.1', '2.3.2', '2.3.3']      # wrong when the spot is outside every NDZ
NDZ_ZONES = {'HTL_50m', 'NDZ_200m', 'water_buffer_50m'}


def matches(clause, prefixes):
    """'5.3(ii)(a)' matches '5.3(ii)'; '1(ii)' does not match '1(i)'."""
    return any(clause == p or clause.startswith(p + '(') for p in prefixes)


def score_case(case, result):
    """case = row of eval/agent_cases.jsonl; result = {'outcome', 'rules': [{'doc', 'clause'}...]}."""
    zones = set(case['zones'])
    cited = [(r['doc'], r['clause']) for r in (result.get('rules') or [])]
    ok = ALWAYS_OK + [p for z in zones for p in ZONE_OK.get(z, [])]
    acceptable = [d == MAIN_DOC and matches(c, ok) for d, c in cited]
    forbidden = [d == MAIN_DOC and matches(c, NDZ_ONLY) for d, c in cited] if not zones & NDZ_ZONES else []
    category_ok = None
    if case.get('category') and result.get('outcome') == 'drafted':
        need = CATEGORY[case['category']]
        category_ok = any(d == MAIN_DOC and matches(c, need) for d, c in cited) and not any(forbidden)
    return {'outcome_ok': result.get('outcome') == case['expected'],
            'n_cited': len(cited), 'n_acceptable': sum(acceptable), 'n_forbidden': sum(forbidden),
            'category_ok': category_ok,
            'cited': '; '.join(f"{'' if d == MAIN_DOC else d + ' '}{c}" for d, c in cited)}


_NUM = re.compile(r'\d[\d,]*(?:\.\d+)*')          # whole "2.3.3", not "2.3" + "3"


def allowed_numbers(ev, change_id, clauses):
    nums = {str(ev['area_m2']), str(ev['lat']), str(ev['lon']), str(change_id),
            ev['period'][:4], ev['period'][-10:-6], '50', '200', '500', '10', '2', '2019', '30'}
    for c in clauses:
        nums.update(re.findall(r'\d+', c))
        nums.add(c.split('(')[0])                       # "5.3" from "5.3(ii)(a)"
    return nums


def unexpected_numbers(text, allowed):
    """Numbers in a draft that are not in the evidence, zone distances or cited clause numbers."""
    text = re.sub(r'https?://\S+', ' ', text)
    trim = lambda s: s.rstrip('0').rstrip('.') if '.' in s else s     # noqa: E731  15.50720 == 15.5072
    ok = {trim(a) for a in allowed}
    out = []
    for n in _NUM.findall(text):
        n = n.replace(',', '').rstrip('.')
        if n and trim(n) not in ok:
            out.append(n)
    return sorted(set(out))


def fact_checks(ev, change_id, drafts, clauses):
    """Deterministic grounding checks on the English WhatsApp + letter of one case."""
    wa = next((d['body'] for d in drafts if d['kind'] == 'whatsapp' and d['lang'] == 'en'), '')
    letter = next((d['body'] for d in drafts if d['kind'] == 'letter' and d['lang'] == 'en'), '')
    area = ev['area_m2']
    area_in = lambda t: str(area) in t.replace(',', '')          # noqa: E731
    place = ev['place'].replace('near ', '').replace(' (approx.)', '').split(' / ')[0]
    y0, y1 = ev['period'][:4], ev['period'][-10:-6]
    allowed = allowed_numbers(ev, change_id, clauses)
    extra = unexpected_numbers(wa + '\n' + letter, allowed)
    checks = {
        'area': area_in(wa) and area_in(letter),
        'coordinates': all(str(ev[k]) in t for k in ('lat', 'lon') for t in (wa, letter)),
        'years': all(y in t for y in (y0, y1) for t in (wa, letter)),
        'place': place in wa and place in letter,
        'map_link': ev['map'] in wa,
        'caveats': bool(re.search(r'approximat', letter, re.I) and re.search(r'10\s*-?\s*m', letter)
                        and re.search(r'approval', letter, re.I)),
        'no_unexpected_numbers': not extra,
    }
    checks['all'] = all(checks.values())
    checks['unexpected'] = ' '.join(extra)
    return checks
