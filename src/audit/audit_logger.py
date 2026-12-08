from __future__ import annotations
import os
from pathlib import Path
from typing import Any
from uuid import UUID
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class AuditLogger:
    """Persist and retrieve operational audit events."""

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError("DATABASE_URL is missing from the environment.")

    def _connect(self):
        return psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=5,
        )

    @staticmethod
    def _validate_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validate_uuid(
        value: UUID | str | None,
        field_name: str,
    ) -> UUID | None:
        if value is None:
            return None

        try:
            return UUID(str(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{field_name} must be a valid UUID") from exc

    def log_event(
        self,
        event_type: str,
        entity_type: str,
        actor: str,
        details: dict[str, Any] | None = None,
        conversation_id: UUID | str | None = None,
        approval_id: UUID | str | None = None,
        entity_id: str | None = None,
    ) -> dict[str, Any]:
        event_type = self._validate_text(event_type, "event_type")
        entity_type = self._validate_text(entity_type, "entity_type")
        actor = self._validate_text(actor, "actor")

        if details is None:
            details = {}

        if not isinstance(details, dict):
            raise TypeError("details must be a dictionary")

        if entity_id is not None:
            if not isinstance(entity_id, str):
                raise TypeError("entity_id must be a string or None")
            entity_id = entity_id.strip() or None

        conversation_uuid = self._validate_uuid(
            conversation_id, "conversation_id"
        )
        approval_uuid = self._validate_uuid(
            approval_id, "approval_id"
        )

        query = """
            INSERT INTO audit_events (
                conversation_id,
                approval_id,
                event_type,
                entity_type,
                entity_id,
                actor,
                details
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING *;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        conversation_uuid,
                        approval_uuid,
                        event_type,
                        entity_type,
                        entity_id,
                        actor,
                        Jsonb(details),
                    ),
                )
                row = cursor.fetchone()

        return row

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        if (
            not isinstance(event_id, int)
            or isinstance(event_id, bool)
            or event_id <= 0
        ):
            raise ValueError("event_id must be a positive integer")

        query = """
            SELECT *
            FROM audit_events
            WHERE event_id = %s;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (event_id,))
                return cursor.fetchone()

    def list_events(
        self,
        conversation_id: UUID | str | None = None,
        approval_id: UUID | str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 1000
        ):
            raise ValueError("limit must be an integer between 1 and 1000")

        conversation_uuid = self._validate_uuid(
            conversation_id, "conversation_id"
        )
        approval_uuid = self._validate_uuid(
            approval_id, "approval_id"
        )

        conditions = []
        parameters: list[Any] = []

        if conversation_uuid is not None:
            conditions.append("conversation_id = %s")
            parameters.append(conversation_uuid)

        if approval_uuid is not None:
            conditions.append("approval_id = %s")
            parameters.append(approval_uuid)

        query = "SELECT * FROM audit_events"

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY created_at DESC, event_id DESC LIMIT %s"
        parameters.append(limit)

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, tuple(parameters))
                return cursor.fetchall()
