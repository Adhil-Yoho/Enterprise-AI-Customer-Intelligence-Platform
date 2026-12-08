from typing import Any
from uuid import UUID
from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import ApprovalRequest
from src.agent.platform_tools import execute_platform_tool
from src.audit.audit_logger import AuditLogger


class ApprovalService:
    """
    Manage human approval decisions and controlled tool execution.

    Approval and execution are separate operations.
    Tool details are always loaded from the approved database record.
    """

    def __init__(
        self,
        approval_manager: ApprovalManager | None = None,
        audit_logger: AuditLogger | None = None,
    ):
        self.approval_manager = approval_manager or ApprovalManager()
        self.audit_logger = audit_logger or AuditLogger()

    def decide_request(
        self,
        approval_id: UUID | str,
        approved: bool,
        decided_by: str,
        decision_reason: str | None = None,
    ) -> ApprovalRequest:
        """
        Approve or reject a pending request.

        This method does not execute the tool.
        """

        request = self.approval_manager.decide(
            approval_id=approval_id,
            approved=approved,
            decided_by=decided_by,
            decision_reason=decision_reason,
        )

        self.audit_logger.log_event(
            event_type=(
                "APPROVAL_GRANTED"
                if approved
                else "APPROVAL_REJECTED"
            ),
            entity_type="approval_request",
            entity_id=str(request.approval_id),
            actor=decided_by.strip(),
            conversation_id=request.conversation_id,
            approval_id=request.approval_id,
            details={
                "tool_name": request.tool_name,
                "risk_level": request.risk_level.value,
                "status": request.status.value,
                "decision_reason": decision_reason,
            },
        )

        return request

    def execute_approved_request(
        self,
        approval_id: UUID | str,
    ) -> dict[str, Any]:
        """
        Execute an approved request exactly once through an atomic claim.

        The tool name and input are retrieved from PostgreSQL.
        Caller-supplied tool details are never accepted.
        """

        request = self.approval_manager.claim_approved_request(
            approval_id
        )

        try:
            tool_result = execute_platform_tool(
                request.tool_name,
                request.tool_input,
            )

        except Exception as exc:
            failed_request = self.approval_manager.mark_execution_failed(
                approval_id=request.approval_id,
                error=str(exc),
            )

            self.audit_logger.log_event(
                event_type="APPROVAL_EXECUTION_FAILED",
                entity_type="approval_request",
                entity_id=str(failed_request.approval_id),
                actor="system",
                conversation_id=failed_request.conversation_id,
                approval_id=failed_request.approval_id,
                details={
                    "tool_name": failed_request.tool_name,
                    "status": failed_request.status.value,
                    "error": str(exc)[:1000],
                },
            )

            return {
                "approval_id": str(failed_request.approval_id),
                "status": failed_request.status.value,
                "tool_name": failed_request.tool_name,
                "error": str(exc),
                "result": None,
            }

        executed_request = self.approval_manager.mark_executed(
            request.approval_id
        )

        self.audit_logger.log_event(
            event_type="APPROVAL_EXECUTED",
            entity_type="approval_request",
            entity_id=str(executed_request.approval_id),
            actor="system",
            conversation_id=executed_request.conversation_id,
            approval_id=executed_request.approval_id,
            details={
                "tool_name": executed_request.tool_name,
                "status": executed_request.status.value,
                "result_type": type(tool_result).__name__,
            },
        )

        return {
            "approval_id": str(executed_request.approval_id),
            "status": executed_request.status.value,
            "tool_name": executed_request.tool_name,
            "error": None,
            "result": tool_result,
        }
