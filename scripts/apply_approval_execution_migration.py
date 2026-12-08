from pathlib import Path
import os
import psycopg
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

MIGRATION_FILE = (
    PROJECT_ROOT
    / "src"
    / "database"
    / "approval_execution_lifecycle.sql"
)


def apply_migration() -> None:
    if not DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL is missing from .env"
        )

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

    print("Approval execution migration applied successfully")
    print("Updated:")
    print("- approval_requests status constraint")
    print("- execution_started_at")
    print("- executed_at")
    print("- execution_error")
    print("- idx_approval_execution_status")


if __name__ == "__main__":
    apply_migration()
