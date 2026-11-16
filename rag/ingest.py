"""PDF -> chunks -> embeddings -> Supabase rule_chunks.

Usage:
    python -m rag.ingest                       # both strategies (clause + fixed)
    python -m rag.ingest --strategy clause
    python -m rag.ingest --dry-run             # chunk + print stats, no DB writes

Re-running replaces the rows for that source file + strategy.
"""
import argparse
import time
from collections import Counter

from psycopg2.extras import execute_values

from rag.chunker import clause_chunks, fixed_chunks, load
from rag.db import ROOT, connect, vec_literal
from rag.embed import embed_docs

DEFAULT_PDF = ROOT / 'docs' / 'legal' / 'CRZ_Notification_2019_with_amendments.pdf'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', default=str(DEFAULT_PDF))
    ap.add_argument('--strategy', choices=['clause', 'fixed', 'both'], default='both')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    units, oms = load(args.pdf)
    source = DEFAULT_PDF.name if args.pdf == str(DEFAULT_PDF) else args.pdf.replace('\\', '/').split('/')[-1]
    builders = {'clause': clause_chunks, 'fixed': fixed_chunks}
    strategies = ['clause', 'fixed'] if args.strategy == 'both' else [args.strategy]
    print(f'{source}: {len(units)} clauses, {len(oms)} office memoranda')

    for strat in strategies:
        chunks = builders[strat](units, oms)
        print(f'\n[{strat}] {len(chunks)} chunks', dict(Counter(c.doc for c in chunks)))
        if args.dry_run:
            continue
        t = time.time()
        vecs = embed_docs([c.content for c in chunks])
        print(f'[{strat}] embedded in {time.time() - t:.0f}s')
        rows = [(c.doc, c.clause, c.content, vec_literal(v), strat, source, c.page, c.covers)
                for c, v in zip(chunks, vecs)]
        with connect() as conn, conn.cursor() as cur:
            cur.execute('delete from rule_chunks where source = %s and strategy = %s', (source, strat))
            execute_values(cur,
                           'insert into rule_chunks (doc, clause, content, embedding, strategy, source, page, covers) '
                           'values %s',
                           rows, template='(%s, %s, %s, %s::vector, %s, %s, %s, %s)', page_size=100)
            cur.execute('select count(*) from rule_chunks where strategy = %s', (strat,))
            print(f'[{strat}] rows in rule_chunks: {cur.fetchone()[0]}')


if __name__ == '__main__':
    main()
