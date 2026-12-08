import os
import psycopg
from dotenv import load_dotenv


load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")


def verify_migration():
    with psycopg.connect(
        DATABASE_URL,
        connect_timeout=5,
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'approval_requests'
                  AND column_name IN (
                      'execution_started_at',
                      'executed_at',
                      'execution_error'
                  )
                ORDER BY column_name;
            """)

            columns = [row[0] for row in cursor.fetchall()]

            expected_columns = {
                "execution_started_at",
                "executed_at",
                "execution_error",
            }

            if set(columns) != expected_columns:
                raise AssertionError(
                    f"Missing execution columns: "
                    f"{expected_columns - set(columns)}"
                )

            print("PASSED: All execution columns exist")

            cursor.execute("""
                SELECT pg_get_constraintdef(oid)
                FROM pg_constraint
                WHERE conname = 'valid_approval_status'
                  AND conrelid = 'approval_requests'::regclass;
            """)

            row = cursor.fetchone()

            if row is None:
                raise AssertionError(
                    "Approval status constraint not found"
                )

            constraint = row[0]

            expected_statuses = [
                "PENDING",
                "APPROVED",
                "REJECTED",
                "EXPIRED",
                "EXECUTING",
                "EXECUTED",
                "FAILED",
            ]

            missing = [
                status
                for status in expected_statuses
                if status not in constraint
            ]

            if missing:
                raise AssertionError(
                    f"Missing statuses in constraint: {missing}"
                )

            print("PASSED: All seven approval statuses exist")

            cursor.execute("""
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND tablename = 'approval_requests'
                  AND indexname = 'idx_approval_execution_status';
            """)

            if cursor.fetchone() is None:
                raise AssertionError(
                    "Execution status index not found"
                )

            print("PASSED: Execution status index exists")


if __name__ == "__main__":
    verify_migration()
    print("ALL APPROVAL EXECUTION MIGRATION TESTS PASSED")
