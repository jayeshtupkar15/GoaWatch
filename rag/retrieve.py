"""Search the legal rules.

    python -m rag.retrieve "Can I build a house within 200 m of the beach?"
    python -m rag.retrieve "..." --mode vector --strategy fixed -k 5
    python -m rag.retrieve "..." --no-rerank

Modes:
  vector : pgvector cosine similarity only (match_rules)
  hybrid : vector + keyword search fused with Reciprocal Rank Fusion (match_rules_hybrid)
  Reranking (on by default) re-scores the top `pool` results with a small cross-encoder.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache

from rag.db import connect, vec_literal
from rag.embed import embed_query

# Chosen on the 60-question dev set (before the held-out run): MiniLM-L6 matched
# bge-reranker-base on recall@5 (1.000) at 1.5 s/query vs 8.2 s/query on a laptop CPU.
RERANK_MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2'


@dataclass
class Hit:
    id: int
    doc: str
    clause: str
    content: str
    page: int
    covers: list
    score: float

    def cite(self):
        return f'{self.doc}, {self.clause} (PDF p.{self.page})'


@lru_cache(maxsize=1)
def _conn():
    return connect()


@lru_cache(maxsize=3)
def _reranker(name):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(name)


def search(query, k=5, strategy='clause', mode='vector', rerank=True, pool=20, include_om=False,
           rerank_model=None):
    """Default = the evaluated best setup: clause chunks, vector search, MiniLM rerank, law only."""
    qv = vec_literal(embed_query(query))
    n = pool if rerank else k
    cur = _conn().cursor()
    if mode == 'vector':
        cur.execute('select * from match_rules(%s::vector, %s, %s, %s)', (qv, n, strategy, include_om))
    else:
        cur.execute('select * from match_rules_hybrid(%s::vector, %s, %s, %s, %s)',
                    (qv, query, n, strategy, include_om))
    hits = [Hit(*row) for row in cur.fetchall()]
    cur.close()
    if rerank and hits:
        scores = list(_reranker(rerank_model or RERANK_MODEL).rerank(query, [h.content for h in hits]))
        for h, s in zip(hits, scores):
            h.score = float(s)
        hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query')
    ap.add_argument('-k', type=int, default=5)
    ap.add_argument('--strategy', choices=['clause', 'fixed'], default='clause')
    ap.add_argument('--mode', choices=['vector', 'hybrid'], default='vector')
    ap.add_argument('--no-rerank', action='store_true')
    ap.add_argument('--with-om', action='store_true', help='also search office memoranda / orders')
    a = ap.parse_args()
    for i, h in enumerate(search(a.query, a.k, a.strategy, a.mode, not a.no_rerank, include_om=a.with_om), 1):
        body = h.content.split('\n', 1)[-1]
        print(f'{i}. [{h.score:.3f}] {h.cite()}\n   {body[:300]}{"..." if len(body) > 300 else ""}\n')


if __name__ == '__main__':
    main()
