import os
from pathlib import Path
import psycopg
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from .env")

SQL_FILE = ROOT / "src" / "database" / "approval_agent_state.sql"


def main():
    sql = SQL_FILE.read_text(encoding="utf-8")

    with psycopg.connect(
        DATABASE_URL,
        connect_timeout=5,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql)

    print("PASSED: agent_state column migration applied")


if __name__ == "__main__":
    main()
