from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    EXECUTING = "EXECUTING"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


class ApprovalRiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class ApprovalRequest:
    approval_id: UUID
    conversation_id: UUID
    tool_name: str
    tool_input: dict[str, Any]
    risk_level: ApprovalRiskLevel
    status: ApprovalStatus
    requested_by: str
    decided_by: str | None
    decision_reason: str | None
    created_at: datetime
    decided_at: datetime | None
    expires_at: datetime | None
    updated_at: datetime
    execution_started_at: datetime | None = None
    executed_at: datetime | None = None
    execution_error: str | None = None


@dataclass
class ApprovalDecision:
    approval_id: UUID
    status: ApprovalStatus
    decided_by: str
    decision_reason: str | None = None


def validate_approval_request(
    tool_name: str,
    tool_input: dict[str, Any],
    requested_by: str,
) -> None:
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")

    if not isinstance(tool_input, dict):
        raise TypeError("tool_input must be a dictionary")

    if not isinstance(requested_by, str) or not requested_by.strip():
        raise ValueError("requested_by must be a non-empty string")


def validate_approval_decision(
    decided_by: str,
    decision_reason: str | None,
) -> None:
    if not isinstance(decided_by, str) or not decided_by.strip():
        raise ValueError("decided_by must be a non-empty string")

    if decision_reason is not None and not isinstance(
        decision_reason, str
    ):
        raise TypeError("decision_reason must be a string or None")
