from typing import Any, Callable
from src.agent.agent_loop import run_agent
from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import ApprovalStatus
from src.approval.approval_service import ApprovalService


class AgentResumptionService:
    """Resume a paused agent after an approved tool has executed."""

    def __init__(self, approval_manager=None, approval_service=None):
        self.approval_manager = approval_manager or ApprovalManager()
        self.approval_service = approval_service or ApprovalService(
            approval_manager=self.approval_manager
        )

    def resume(
        self,
        approval_id,
        reason_fn,
        tool_executor,
        max_steps=15,
    ):
        approval = self.approval_manager.get_request(approval_id)

        if approval is None:
            raise ValueError("Approval request not found.")

        if approval.status != ApprovalStatus.APPROVED:
            raise ValueError(
                "Only approved requests can be resumed."
            )

        saved_state = self.approval_manager.get_agent_state(
            approval_id
        )

        if not saved_state:
            raise ValueError(
                "Saved agent state not found for this approval."
            )

        pending = saved_state.get("pending_tool") or {}

        if pending.get("tool") != approval.tool_name:
            raise ValueError(
                "Saved pending tool does not match the approval request."
            )

        if pending.get("input") != approval.tool_input:
            raise ValueError(
                "Saved tool input does not match the approval request."
            )

        execution = self.approval_service.execute_approved_request(
            approval_id
        )

        if execution["status"] != "EXECUTED":
            return {
                "status": "FAILED",
                "approval_id": str(approval_id),
                "execution": execution,
                "agent_state": None,
            }

        saved_state["history"].append(
            {
                "step": saved_state["step_count"] + 1,
                "tool": approval.tool_name,
                "input": approval.tool_input,
                "observation": execution["result"],
                "approval_status": "APPROVED",
                "execution_status": "EXECUTED",
                "approval_id": str(approval_id),
            }
        )

        saved_state["step_count"] += 1

        result = run_agent(
            user_query=saved_state["user_query"],
            reason_fn=reason_fn,
            tool_executor=tool_executor,
            max_steps=max_steps,
            initial_state=saved_state,
        )

        return {
            "status": result["status"],
            "approval_id": str(approval_id),
            "execution": execution,
            "agent_state": result,
        }