"""Apply supabase/rag.sql to the database.  Usage:  python -m rag.setup_db"""
from rag.db import ROOT, connect


def main():
    sql = (ROOT / 'supabase' / 'rag.sql').read_text(encoding='utf-8')
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql)
        cur.execute("select column_name from information_schema.columns "
                    "where table_name = 'rule_chunks' order by ordinal_position")
        print('rule_chunks columns:', [r[0] for r in cur.fetchall()])
        cur.execute("select proname from pg_proc where proname like 'match_rules%'")
        print('functions:', sorted(r[0] for r in cur.fetchall()))


if __name__ == '__main__':
    main()
