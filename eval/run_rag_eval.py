"""Retrieval evaluation: recall@1, recall@5 and MRR on eval/questions.jsonl.

    python eval/run_rag_eval.py                 # clause/fixed x vector/hybrid
    python eval/run_rag_eval.py --rerank        # also clause+hybrid+rerank
    python eval/run_rag_eval.py --log-db        # write results to Supabase eval_runs

A question counts as answered at rank r if the r-th chunk `covers` one of its
acceptable clauses (or a sub-clause of it). Both chunking strategies record covers
the same way, so they are scored on equal terms.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rag.db import connect  # noqa: E402
from rag.retrieve import search  # noqa: E402


def first_hit_rank(hits, answers):
    for r, h in enumerate(hits, 1):
        if any(c == a or c.startswith(a + '(') for c in (h.covers or []) for a in answers):
            return r
    return None


def run(questions, strategy, mode, rerank, include_om=False, k=5, rerank_model=None):
    ranks, misses = [], []
    for q in questions:
        hits = search(q['question'], k, strategy, mode, rerank, include_om=include_om,
                      rerank_model=rerank_model)
        r = first_hit_rank(hits, q['answers'])
        ranks.append(r)
        if r is None:
            misses.append(q['id'])
    n = len(questions)
    return {'strategy': strategy, 'mode': mode + ('+rerank' if rerank else ''),
            'sources': 'law + OMs' if include_om else 'law only',
            'recall@1': sum(r == 1 for r in ranks) / n,
            'recall@5': sum(r is not None for r in ranks) / n,
            'MRR@5': sum(1 / r for r in ranks if r) / n,
            'missed_ids': misses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rerank', action='store_true')
    ap.add_argument('--rerank-model', default=None, help='fastembed cross-encoder name')
    ap.add_argument('--questions', default='questions.jsonl', help='file in eval/')
    ap.add_argument('--final-only', action='store_true',
                    help='only the chosen config (clause/vector/law only [+rerank])')
    ap.add_argument('--log-db', action='store_true')
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(ROOT / 'eval' / a.questions, encoding='utf-8') if l.strip()]
    configs = [('fixed', 'vector', False, True), ('clause', 'vector', False, True),
               ('fixed', 'vector', False, False), ('fixed', 'hybrid', False, False),
               ('clause', 'vector', False, False), ('clause', 'hybrid', False, False)]
    if a.final_only:
        configs = [('clause', 'vector', False, False)]
    if a.rerank:
        configs += [('clause', 'vector', True, False)] if a.final_only else \
                   [('clause', 'vector', True, False), ('clause', 'hybrid', True, False)]

    rows = []
    for s, m, rr, om in configs:
        rows.append(run(qs, s, m, rr, om, rerank_model=a.rerank_model))
        print(f"{s:6s} {rows[-1]['mode']:14s} {rows[-1]['sources']:10s} recall@5={rows[-1]['recall@5']:.3f}")
    df = pd.DataFrame(rows)
    print(f'\n{len(qs)} questions\n')
    print(df.drop(columns='missed_ids').round(3).to_string(index=False))
    best = df.loc[df['recall@5'].idxmax()]
    print(f"\nmissed by best config ({best.strategy}/{best['mode']}/{best.sources}): {best.missed_ids}")
    df.to_csv(ROOT / 'eval' / f"results_rag_{a.questions.replace('.jsonl', '')}.csv", index=False)

    if a.log_db:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True, cwd=ROOT).stdout.strip() or 'uncommitted'
        with connect() as conn, conn.cursor() as cur:
            for r in rows:
                for metric in ('recall@1', 'recall@5', 'MRR@5'):
                    cur.execute('insert into eval_runs (layer, metric, value, git_sha) values (%s, %s, %s, %s)',
                                ('rag', f"{metric} {a.questions} {r['strategy']}/{r['mode']}/{r['sources']}",
                                 r[metric], sha))
        print('logged to eval_runs, git', sha)


if __name__ == '__main__':
    main()
