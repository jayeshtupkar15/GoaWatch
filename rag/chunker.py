"""Turn the CRZ Notification PDF into chunks.

Two strategies, so we can compare them (plan, Phase 3 "Post"):
  clause : one chunk per clause, e.g. "5.3(ii)(a)", with its parent headings as context
  fixed  : 1,000-character windows with 200 overlap, ignoring structure

Every chunk records `covers`: the clause keys ("part|clause") whose text it contains.
That is what the evaluation uses to decide whether retrieval found the right clause,
so both strategies are scored the same way.

The PDF (Kerala CZMA consolidated copy, amendments up to 24.11.2022) has three parts:
  pages 3–28   the notification (para 1 has no number; 2.0 ... 10.4)
  pages 29–48  Annexures I–V (numbering restarts at 1 in each)
  pages 49+    MoEFCC Office Memoranda / circulars / orders ("F.No. ... Subject: ...")
"""
import re
from dataclasses import dataclass, field

from pypdf import PdfReader

HEADER_RE = re.compile(r'^CRZ Notification 2019 with Amendments', re.I)
PAGE_NUM_RE = re.compile(r'^\d{1,3}$')
SECTION_RE = re.compile(r'^\[?(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s*[:\-–]?\s+(?=[A-Za-z\[(])')
ROMAN_RE = re.compile(r'^\[?\(([ivx]{1,5})\)\s*')
LETTER_RE = re.compile(r'^\[?\(?([a-z])\)\s+')
ANNEX_RE = re.compile(r'^ANNEXURE[-\s]?([IVX]+)\s*$')
OM_START_RE = re.compile(r'^OFFICE MEMORANDUM/\s*$')
FNO_RE = re.compile(r'^F\.\s?No\.?', re.I)
SUBJECT_RE = re.compile(r'^Sub(?:ject)?\s*[:.\-]\s*', re.I)
DECLARE_RE = re.compile(r'as Coastal Regulation Zone as under', re.I)

PART_DOC = {'Notification': 'CRZ Notification 2019'}
OM_DOC = 'MoEFCC Office Memoranda / Circulars (CRZ)'
ROMAN_VAL = {'i': 1, 'v': 5, 'x': 10}


def roman_to_int(s):
    total = 0
    for a, b in zip(s, s[1:] + ' '):
        v = ROMAN_VAL[a]
        total += -v if b != ' ' and ROMAN_VAL[b] > v else v
    return total


def normalise(s):
    for a, b in (('―', '"'), ('‖', '"'), ('‗', "'"), ('‘', "'"), ('’', "'"),
                 ('“', '"'), ('”', '"'), (' ', ' ')):
        s = s.replace(a, b)
    return re.sub(r'\s+', ' ', s).strip()


def read_lines(pdf_path):
    """[(pdf_page, line), ...] without running headers, page numbers or blank lines."""
    out = []
    for pno, page in enumerate(PdfReader(pdf_path).pages, 1):
        for raw in (page.extract_text() or '').splitlines():
            line = normalise(raw)
            if line and not HEADER_RE.match(line) and not PAGE_NUM_RE.match(line):
                out.append((pno, line))
    return out


@dataclass
class Unit:
    part: str                       # 'Notification', 'Annexure-III', 'OM'
    clause: str                     # '5.3(ii)(a)'
    page: int
    lines: list = field(default_factory=list)
    covers: list = field(default_factory=list)
    context: str = ''

    @property
    def text(self):
        return ' '.join(self.lines)

    @property
    def key(self):
        return f'{self.part}|{self.clause}'

    @property
    def doc(self):
        return PART_DOC.get(self.part, f'CRZ Notification 2019 – {self.part}')


def _clean_sec(num):
    parts = num.split('.')
    while len(parts) > 1 and parts[-1] == '0':
        parts.pop()
    return '.'.join(parts)


def parse_legal(lines):
    """Notification + annexures -> list of Units in reading order (before merging)."""
    units, titles = [], {}
    part, top, sec, stack = 'Notification', 0, 'preamble', []
    cur = None

    def start(clause, page, first):
        nonlocal cur
        cur = Unit(part, clause, page, [first] if first else [])
        units.append(cur)
        titles[(part, clause)] = first

    start('preamble', lines[0][0], '')
    for page, line in lines:
        m = ANNEX_RE.match(line)
        if m:
            part, top, sec, stack = f'Annexure-{m.group(1)}', 0, 'intro', []
            start('intro', page, line)
            continue
        if part == 'Notification' and top == 0 and DECLARE_RE.search(line):
            cur.lines.append(line)
            top, sec, stack = 1, '1', []
            start('1', page, '1. Declaration of the Coastal Regulation Zone')
            continue

        m = SECTION_RE.match(line)
        if m:
            num = _clean_sec(m.group(1))
            first = int(num.split('.')[0])
            if first in (top, top + 1) and num != sec and (first > 0):
                top, sec, stack = first, num, []
                start(sec, page, line)
                continue

        kind = token = None
        m_r, m_l = ROMAN_RE.match(line), LETTER_RE.match(line)
        if m_r:
            tok = m_r.group(1)
            letter_lvl = next((s for s in stack if s[0] == 'letter'), None)
            if len(tok) == 1 and letter_lvl and ord(tok) == ord(letter_lvl[1]) + 1:
                kind, token = 'letter', tok
            else:
                kind, token = 'roman', tok
        elif m_l:
            kind, token = 'letter', m_l.group(1)

        if kind:
            val = roman_to_int if kind == 'roman' else ord
            idx = next((i for i, s in enumerate(stack) if s[0] == kind), None)
            if idx is None:
                valid = token in ('i', 'a')
            else:
                valid = 1 <= val(token) - val(stack[idx][1]) <= 2   # allow one gap (amendments)
            if valid:
                if idx is None:
                    stack.append([kind, token])
                else:
                    stack = stack[:idx + 1]
                    stack[idx][1] = token
                start(sec + ''.join(f'({t})' for _, t in stack), page, line)
                continue
        cur.lines.append(line)

    # context = chain of ancestor headings, e.g. "5 Regulation ... > 5.3 CRZ-III: > (ii) Regulation of activities in NDZ:"
    for u in units:
        anc, base = [], u.clause.split('(')[0]
        nums = base.split('.') if base[0].isdigit() else [base]
        for i in range(1, len(nums) + 1):
            anc.append('.'.join(nums[:i]))
        markers = re.findall(r'\([^)]+\)', u.clause)
        for i in range(1, len(markers)):
            anc.append(base + ''.join(markers[:i]))
        heads = [titles.get((u.part, a), '') for a in anc if a != u.clause]
        heads = [h[:160] for h in heads if h]
        u.context = f'{u.doc}' + (' > ' + ' > '.join(heads) if heads else '')
        u.covers = [u.key]
    return units


def parse_oms(lines):
    """Office memoranda part -> one Unit per 'F.No.' block."""
    units = []
    for page, line in lines:
        if FNO_RE.match(line):
            units.append(Unit('OM', line[:80], page, [line]))
            units[-1].context = OM_DOC
            continue
        if not units:
            continue
        u = units[-1]
        if SUBJECT_RE.match(line) and ' — ' not in u.clause:
            u.clause = f'{u.clause} — {SUBJECT_RE.sub("", line)[:90]}'
        u.lines.append(line)
    for u in units:
        u.covers = [u.key]
    return units


def load(pdf_path):
    lines = read_lines(pdf_path)
    cut = next((i for i, (_, l) in enumerate(lines) if OM_START_RE.match(l)), len(lines))
    start = next((i for i, (p, _) in enumerate(lines) if p >= 3), 0)
    return parse_legal(lines[start:cut]), parse_oms(lines[cut:])


# ----------------------------------------------------------------- chunk builders
@dataclass
class Chunk:
    doc: str
    clause: str
    page: int
    content: str
    covers: list


def _windows(text, size=1000, overlap=200):
    """Split text into ~size-char windows, preferring to cut at sentence ends."""
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):
            cut = text.rfind('. ', i + size // 2, j)
            j = cut + 1 if cut != -1 else j
        out.append((i, j))
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return out


def _is_leaf(u, units):
    return not any(o.part == u.part and o.clause.startswith(u.clause + '(') for o in units)


def _parent(clause):
    i = clause.rfind('(')
    return clause[:i] if i > 0 else None


def clause_chunks(units, oms, merge_below=150, merge_max=600, split_above=1400, heading_max=250):
    # Drop heading-only units: annexure titles, and short parents such as
    # "5.3(ii) Regulation of activities in NDZ:" whose text is already carried as
    # context in every child chunk. On their own they out-rank the real rules.
    units = [u for u in units
             if not (u.clause == 'intro' and len(u.text) < 300)
             and not (not _is_leaf(u, units) and len(u.text) < heading_max)
             and (len(u.text) >= 30 or _is_leaf(u, units))]   # keep short real rules, e.g. "(iii) Sand dunes;"

    # merge runs of short sibling leaves, e.g. 2.1.1(a)(ii) Corals; (iii) Sand dunes; ...
    merged, i = [], 0
    while i < len(units):
        u = units[i]
        group = [u]
        if len(u.text) < merge_below and _is_leaf(u, units) and _parent(u.clause):
            j = i + 1
            while (j < len(units) and units[j].part == u.part
                   and _parent(units[j].clause) == _parent(u.clause)
                   and len(units[j].text) < merge_below and _is_leaf(units[j], units)
                   and sum(len(g.text) for g in group) + len(units[j].text) < merge_max):
                group.append(units[j]); j += 1
        if len(group) > 1:
            first, last = group[0].clause, group[-1].clause
            label = f'{first}-{last[len(_parent(last)):]}'
            m = Unit(u.part, label, u.page, [g.text for g in group])
            m.context, m.covers = u.context, [g.key for g in group]
            merged.append(m)
        else:
            merged.append(u)
        i += len(group)

    chunks = []
    for u in merged + oms:
        text = u.text
        spans = _windows(text, 1000, 150) if len(text) > split_above else [(0, len(text))]
        for k, (a, b) in enumerate(spans):
            label = u.clause if len(spans) == 1 else f'{u.clause} [part {k + 1}/{len(spans)}]'
            doc = OM_DOC if u.part == 'OM' else u.doc
            chunks.append(Chunk(doc, label, u.page, f'{u.context}\n{label}: {text[a:b]}', u.covers))
    return chunks


def fixed_chunks(units, oms, size=1000, overlap=200):
    chunks = []
    for group, doc_of in ((units, lambda u: u.doc), (oms, lambda u: OM_DOC)):
        text, spans = '', []
        for u in group:
            spans.append((len(text), len(text) + len(u.text) + 1, u))
            text += u.text + ' '
        for a, b in _windows(text, size, overlap):
            hit = [u for s, e, u in spans if s < b and e > a]
            if not hit:
                continue
            chunks.append(Chunk(doc_of(hit[0]), f'chars {a}-{b}', hit[0].page,
                                text[a:b], [u.key for u in hit]))
    return chunks
