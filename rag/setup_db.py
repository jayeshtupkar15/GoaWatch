"""Apply SQL migration files to the database.

    python -m rag.setup_db                          # supabase/rag.sql
    python -m rag.setup_db supabase/agents.sql      # any other file(s)
"""
import sys

from rag.db import ROOT, connect


def main():
    files = sys.argv[1:] or ['supabase/rag.sql']
    with connect() as conn, conn.cursor() as cur:
        for f in files:
            cur.execute((ROOT / f).read_text(encoding='utf-8'))
            print('applied', f)
        for table in ('rule_chunks', 'cases', 'drafts'):
            cur.execute('select column_name from information_schema.columns '
                        'where table_name = %s order by ordinal_position', (table,))
            print(f'{table} columns:', [r[0] for r in cur.fetchall()])
        cur.execute("select proname from pg_proc where proname like 'match_rules%' or proname = 'check_zones'")
        print('functions:', sorted(r[0] for r in cur.fetchall()))


if __name__ == '__main__':
    main()
