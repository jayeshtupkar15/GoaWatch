"""Checks every draft must pass before it is shown to a reviewer.

Golden rule: GoaWatch never says "illegal". It says "potential change for review".
"""
import re

MAX_WHATSAPP_WORDS = 30
BANNED = re.compile(r'\b(illegal(ly)?|unlawful(ly)?|criminal|guilty|culprit|offender|'
                    r'violat(ed|ion|or|es)|unauthori[sz]ed)\b', re.I)
# honorifics / ownership phrasing that would point at a person
PERSONAL = re.compile(r"\b(Mr|Mrs|Ms|Shri|Smt|Sri|Dr)\.?\s+[A-Z][a-z]+|\bowned by\b|\bowner,? [A-Z][a-z]+", re.I)
CLAUSE_REF = re.compile(r'(?:para(?:graph)?\.?|clause|sub-paragraph)\s*([0-9]{1,2}(?:\.[0-9]{1,2}){0,3}(?:\([ivx]+\)|\([a-z]\))*)',
                        re.I)
URL = re.compile(r'https?://\S+')
# Over-claims found by the Phase 5 judge: the model sees a surface CHANGE (new roof, cleared land,
# even demolition), not "construction"; and the CRZ category is not confirmed.
OVERCLAIM = re.compile(r'\bnew\s+(construction|building|structure)s?\b|'
                       r'\b(is|lies|located|situated|falls)\s+(with)?in\s+(the\s+)?CRZ[- ]?(II|III|2|3)\b', re.I)


def word_count(text):
    return len(URL.sub('', text).split())


def problems(text, allowed_clauses, max_words=None, model_text=True):
    """List of human-readable problems; empty list = passes.
    model_text=False for reviewer edits: a person who has looked at the images may call it a building."""
    out = []
    if model_text and (m := OVERCLAIM.search(text)):
        out.append(f'over-claims "{m.group(0)}" — the images only show a potential change, and the CRZ '
                   f'category is not confirmed; write "potential change for review"')
    if max_words and word_count(text) > max_words:
        out.append(f'too long: {word_count(text)} words (max {max_words})')
    if m := BANNED.search(text):
        out.append(f'uses forbidden word "{m.group(0)}" — say "potential change for review"')
    if m := PERSONAL.search(text):
        out.append(f'mentions a person or owner ("{m.group(0)}") — never name people')
    for ref in CLAUSE_REF.findall(text):
        if not any(c.startswith(ref) for c in allowed_clauses):
            out.append(f'cites clause {ref}, which was not among the retrieved rules')
    return out
