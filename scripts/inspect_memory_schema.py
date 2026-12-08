from pathlib import Path
import os
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from .env")

tables = [
    "conversations",
    "messages",
    "conversation_summaries",
]

query = """
SELECT
    tc.table_name,
    tc.constraint_name,
    tc.constraint_type,
    pg_get_constraintdef(
        pc.oid
    ) AS constraint_definition
FROM information_schema.table_constraints AS tc
JOIN pg_constraint AS pc
    ON pc.conname = tc.constraint_name
JOIN pg_class AS tbl
    ON tbl.oid = pc.conrelid
JOIN pg_namespace AS ns
    ON ns.oid = tbl.relnamespace
WHERE ns.nspname = 'public'
  AND tc.table_name = ANY(%s)
ORDER BY tc.table_name, tc.constraint_name;
"""

with psycopg.connect(
    DATABASE_URL,
    row_factory=dict_row,
) as connection:
    with connection.cursor() as cursor:
        cursor.execute(query, (tables,))
        results = cursor.fetchall()

        print("\n========== VERIFIED CONSTRAINT DEFINITIONS ==========")

        for row in results:
            print(row)