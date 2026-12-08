from __future__ import annotations
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.approval.approval_models import (
    ApprovalRequest,
    ApprovalRiskLevel,
    ApprovalStatus,
    validate_approval_decision,
    validate_approval_request,
)
from psycopg.types.json import Jsonb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class ApprovalManager:
    """Create, retrieve, and decide human approval requests."""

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
    def _to_model(row: dict[str, Any]) -> ApprovalRequest:
        return ApprovalRequest(
            approval_id=row["approval_id"],
            conversation_id=row["conversation_id"],
            tool_name=row["tool_name"],
            tool_input=row["tool_input"],
            risk_level=ApprovalRiskLevel(row["risk_level"]),
            status=ApprovalStatus(row["status"]),
            requested_by=row["requested_by"],
            decided_by=row["decided_by"],
            decision_reason=row["decision_reason"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
            expires_at=row["expires_at"],
            updated_at=row["updated_at"],
            execution_started_at=row["execution_started_at"],
            executed_at=row["executed_at"],
            execution_error=row["execution_error"],
        )

    def create_request(
        self,
        conversation_id: UUID | str,
        tool_name: str,
        tool_input: dict[str, Any],
        risk_level: ApprovalRiskLevel | str,
        requested_by: str = "agent",
        expires_in_minutes: int = 30,
    ) -> ApprovalRequest:
        validate_approval_request(
            tool_name=tool_name,
            tool_input=tool_input,
            requested_by=requested_by,
        )

        try:
            conversation_uuid = UUID(str(conversation_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("conversation_id must be a valid UUID") from exc

        try:
            risk = ApprovalRiskLevel(risk_level)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid approval risk level") from exc

        if (
            not isinstance(expires_in_minutes, int)
            or isinstance(expires_in_minutes, bool)
            or expires_in_minutes <= 0
        ):
            raise ValueError("expires_in_minutes must be a positive integer")

        approval_id = uuid.uuid4()
        expires_at = datetime.now(timezone.utc) + timedelta(
            minutes=expires_in_minutes
        )

        query = """
            INSERT INTO approval_requests (
                approval_id,
                conversation_id,
                tool_name,
                tool_input,
                risk_level,
                status,
                requested_by,
                expires_at
            )
            VALUES (%s, %s, %s, %s, %s, 'PENDING', %s, %s)
            RETURNING *;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        approval_id,
                        conversation_uuid,
                        tool_name.strip(),
                        Jsonb(tool_input),
                        risk.value,
                        requested_by.strip(),
                        expires_at,
                    ),
                )
                row = cursor.fetchone()

        return self._to_model(row)

    def get_request(
        self,
        approval_id: UUID | str,
    ) -> ApprovalRequest | None:
        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("approval_id must be a valid UUID") from exc

        query = """
            SELECT *
            FROM approval_requests
            WHERE approval_id = %s;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (approval_uuid,))
                row = cursor.fetchone()

        return self._to_model(row) if row else None

    def list_pending(
        self,
        conversation_id: UUID | str | None = None,
    ) -> list[ApprovalRequest]:
        query = """
            SELECT *
            FROM approval_requests
            WHERE status = 'PENDING'
              AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
        """
        parameters: tuple[Any, ...] = ()

        if conversation_id is not None:
            try:
                conversation_uuid = UUID(str(conversation_id))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError("conversation_id must be a valid UUID") from exc

            query += " AND conversation_id = %s"
            parameters = (conversation_uuid,)

        query += " ORDER BY created_at ASC;"

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                rows = cursor.fetchall()

        return [self._to_model(row) for row in rows]

    def decide(
        self,
        approval_id: UUID | str,
        approved: bool,
        decided_by: str,
        decision_reason: str | None = None,
    ) -> ApprovalRequest:
        if not isinstance(approved, bool):
            raise TypeError("approved must be a boolean")

        validate_approval_decision(
            decided_by=decided_by,
            decision_reason=decision_reason,
        )

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("approval_id must be a valid UUID") from exc

        new_status = (
            ApprovalStatus.APPROVED
            if approved
            else ApprovalStatus.REJECTED
        )

        update_query = """
            UPDATE approval_requests
            SET
                status = %s,
                decided_by = %s,
                decision_reason = %s,
                decided_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'PENDING'
              AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
            RETURNING *;
        """

        expired = False

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    update_query,
                    (
                        new_status.value,
                        decided_by.strip(),
                        decision_reason,
                        approval_uuid,
                    ),
                )
                row = cursor.fetchone()

                if row is None:
                    cursor.execute(
                        """
                        SELECT status, expires_at
                        FROM approval_requests
                        WHERE approval_id = %s
                        FOR UPDATE;
                        """,
                        (approval_uuid,),
                    )
                    existing = cursor.fetchone()

                    if existing is None:
                        raise ValueError("Approval request not found")

                    if existing["status"] != "PENDING":
                        raise ValueError(
                            "Approval request has already been decided "
                            "or is no longer pending."
                        )

                    if (
                        existing["expires_at"] is not None
                        and existing["expires_at"] <= datetime.now(timezone.utc)
                    ):
                        cursor.execute(
                            """
                            UPDATE approval_requests
                            SET
                                status = 'EXPIRED',
                                updated_at = CURRENT_TIMESTAMP
                            WHERE approval_id = %s
                              AND status = 'PENDING';
                            """,
                            (approval_uuid,),
                        )
                        expired = True
                    else:
                        raise RuntimeError(
                            "Could not update the approval request."
                        )

        if expired:
            raise ValueError("Approval request has expired")

        return self._to_model(row)

    def expire_pending(self) -> int:
        """Mark all expired pending requests as EXPIRED."""

        query = """
            UPDATE approval_requests
            SET
                status = 'EXPIRED',
                updated_at = CURRENT_TIMESTAMP
            WHERE status = 'PENDING'
              AND expires_at IS NOT NULL
              AND expires_at <= CURRENT_TIMESTAMP
            RETURNING approval_id;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query)
                rows = cursor.fetchall()

        return len(rows)

    
    def claim_approved_request(
        self,
        approval_id: UUID | str,
    ) -> ApprovalRequest:
        """
        Atomically claim an approved request for execution.

        Only one caller can transition APPROVED to EXECUTING.
        The returned tool name and input come from the database.
        """

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("approval_id must be a valid UUID") from exc

        query = """
            UPDATE approval_requests
            SET
                status = 'EXECUTING',
                execution_started_at = CURRENT_TIMESTAMP,
                execution_error = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'APPROVED'
            RETURNING *;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (approval_uuid,))
                row = cursor.fetchone()

                if row is None:
                    cursor.execute(
                        """
                        SELECT status
                        FROM approval_requests
                        WHERE approval_id = %s;
                        """,
                        (approval_uuid,),
                    )
                    existing = cursor.fetchone()

                    if existing is None:
                        raise ValueError("Approval request not found")

                    raise ValueError(
                        "Approval request cannot be claimed. "
                        f"Current status: {existing['status']}"
                    )

        return self._to_model(row)

    def mark_executed(
        self,
        approval_id: UUID | str,
    ) -> ApprovalRequest:
        """Mark a claimed request as successfully executed."""

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("approval_id must be a valid UUID") from exc

        query = """
            UPDATE approval_requests
            SET
                status = 'EXECUTED',
                executed_at = CURRENT_TIMESTAMP,
                execution_error = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'EXECUTING'
            RETURNING *;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (approval_uuid,))
                row = cursor.fetchone()

                if row is None:
                    raise ValueError(
                        "Request not found or not currently executing."
                    )

        return self._to_model(row)

    def mark_execution_failed(
        self,
        approval_id: UUID | str,
        error: str,
    ) -> ApprovalRequest:
        """Record a failed execution without automatically retrying."""

        if not isinstance(error, str) or not error.strip():
            raise ValueError("error must be a non-empty string")

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("approval_id must be a valid UUID") from exc

        query = """
            UPDATE approval_requests
            SET
                status = 'FAILED',
                execution_error = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'EXECUTING'
            RETURNING *;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (error.strip()[:5000], approval_uuid),
                )
                row = cursor.fetchone()

                if row is None:
                    raise ValueError(
                        "Request not found or not currently executing."
                    )

        return self._to_model(row)


    
    def save_agent_state(
        self,
        approval_id: UUID | str,
        agent_state: dict[str, Any],
    ) -> None:
        """Persist the paused agent state against its approval request."""

        if not isinstance(agent_state, dict):
            raise ValueError("agent_state must be a dictionary")

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid approval_id") from exc

        query = """
            UPDATE approval_requests
            SET
                agent_state = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'PENDING'
            RETURNING approval_id;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (Jsonb(agent_state), approval_uuid),
                )
                row = cursor.fetchone()

                if row is None:
                    raise ValueError(
                        "Pending approval request not found "
                        "while saving agent state."
                    )

    def get_agent_state(
        self,
        approval_id: UUID | str,
    ) -> dict[str, Any] | None:
        """Retrieve the saved state for an approval request."""

        try:
            approval_uuid = UUID(str(approval_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid approval_id") from exc

        query = """
            SELECT agent_state
            FROM approval_requests
            WHERE approval_id = %s;
        """

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (approval_uuid,))
                row = cursor.fetchone()

        if row is None:
            raise ValueError("Approval request not found")

        return row["agent_state"]
