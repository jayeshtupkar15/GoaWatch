"""Database connection shared by the RAG, agents and API code.

Reads SUPABASE_DB_URL from .env. The string is parsed by hand so passwords
containing @ : / # $ ! still work (same logic as the Colab scripts).
"""
import os
import re
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')

_URL_RE = re.compile(r'^postgres(?:ql)?(?:\+\w+)?://([^:]+):(.*)@([^@/:]+):(\d+)/(\w+)')


def db_params():
    """Connection keywords parsed from SUPABASE_DB_URL (shared by psycopg2 and psycopg 3)."""
    url = os.getenv('SUPABASE_DB_URL', '').strip()
    m = _URL_RE.match(url)
    if not m:
        raise RuntimeError('SUPABASE_DB_URL in .env is missing or not in the form '
                           'postgresql://USER:PASSWORD@HOST:PORT/DBNAME')
    user, password, host, port, dbname = m.groups()
    return {'user': user, 'password': password, 'host': host, 'port': int(port), 'dbname': dbname,
            'sslmode': 'require', 'connect_timeout': 15}


def connect():
    return psycopg2.connect(**db_params())


def vec_literal(v) -> str:
    """numpy vector -> pgvector text literal '[0.1,0.2,...]'."""
    return '[' + ','.join(f'{x:.6f}' for x in v) + ']'
