from pathlib import Path
import psycopg
from dotenv import load_dotenv
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = (
    PROJECT_ROOT
    / "src"
    / "database"
    / "schema.sql"
)


def initialize_database():
    load_dotenv(PROJECT_ROOT / ".env")

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError("DATABASE_URL is missing from .env")

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Database schema not found: {SCHEMA_PATH}"
        )

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    print("DATABASE INITIALIZATION")
    print("=" * 55)

    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(schema_sql)

        connection.commit()

    print("Database connection: SUCCESS")
    print("Conversations table: CREATED / VERIFIED")
    print("Messages table: CREATED / VERIFIED")
    print("Database indexes: CREATED / VERIFIED")
    print("\nDATABASE INITIALIZATION COMPLETED")


if __name__ == "__main__":
    initialize_database()