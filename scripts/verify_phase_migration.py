import os
from pathlib import Path
import psycopg
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")

expected_tables = {
    "approval_requests",
    "audit_events",
}

query = """
    SELECT table_name
    FROM information_schema.tables
    WHERE table_schema = 'public'
      AND table_name IN (%s, %s)
    ORDER BY table_name;
"""

with psycopg.connect(DATABASE_URL, connect_timeout=5) as connection:
    with connection.cursor() as cursor:
        cursor.execute(
            query,
            ("approval_requests", "audit_events"),
        )
        actual_tables = {row[0] for row in cursor.fetchall()}

print("Verified tables:", sorted(actual_tables))

missing_tables = expected_tables - actual_tables

if missing_tables:
    raise RuntimeError(f"Missing tables: {sorted(missing_tables)}")

print("PASSED: Phase 5 database migration verification")
