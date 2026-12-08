from pathlib import Path
import psycopg
from dotenv import load_dotenv
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

MIGRATION_FILE = (
    PROJECT_ROOT / "src" / "database" / "phase_operations.sql"
)


def apply_migration() -> None:
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is missing from .env")

    if not MIGRATION_FILE.exists():
        raise FileNotFoundError(
            f"Migration file not found: {MIGRATION_FILE}"
        )

    sql = MIGRATION_FILE.read_text(encoding="utf-8")

    if not sql.strip():
        raise ValueError("Migration file is empty")

    with psycopg.connect(
        DATABASE_URL,
        connect_timeout=5,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, prepare=False)

    print("Database migration applied successfully")
    print("Created or verified:")
    print("- approval_requests")
    print("- audit_events")


if __name__ == "__main__":
    apply_migration()
