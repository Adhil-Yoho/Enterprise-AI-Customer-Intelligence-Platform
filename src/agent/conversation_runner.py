from typing import Any
from uuid import UUID
from src.agent.agent_loop import ApprovalRequired, run_agent
from src.agent.conversation_reasoner import create_conversation_reasoner
from src.agent.platform_tools import execute_platform_tool
from src.agent.agent_resumption import AgentResumptionService
from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import ApprovalRiskLevel
from src.approval.approval_service import ApprovalService
from src.audit.audit_logger import AuditLogger
from src.database.conversation_context import ConversationContext
from src.database.conversation_manager import ConversationManager
from src.security.input_validator import InputValidator
from src.security.prompt_injection_detector import PromptInjectionDetector
from src.security.output_validator import OutputValidator
from src.security.risk_classifier import RiskClassifier, RiskLevel


AVAILABLE_TOOLS = [
    {
        "name": "document_search",
        "description": (
            "Search internal business documents and return relevant passages. "
            "Use this for questions about company policies and documents."
        ),
        "input": {
            "query": "string",
            "result_limit": "integer, optional",
        },
    },
    {
        "name": "skill_extraction",
        "description": (
            "Extract skills and related information from supplied text."
        ),
        "input": {
            "text": "string",
        },
    },
    {
        "name": "document_analysis",
        "description": (
            "Analyze an eligible PDF or TXT resume file. "
            "This tool does not make hiring decisions."
        ),
        "input": {
            "file_path": "string",
            "job_criteria": "array of strings, optional",
        },
    },
]


def _normalize_conversation_id(value: Any) -> str:
    """Accept a UUID or a UUID string returned by the manager."""

    if isinstance(value, dict):
        value = value.get("conversation_id")

    if value is None:
        raise ValueError(
            "ConversationManager did not return a conversation ID."
        )

    return str(UUID(str(value)))


def run_conversation(
    user_query: str,
    conversation_id: str | UUID | None = None,
    max_steps: int = 15,
) -> dict[str, Any]:
    """
    Run one user turn with security checks and human approval.

    LOW-risk tools execute immediately.
    MEDIUM-risk tools require human approval.
    HIGH-risk tools are blocked.
    """

    input_validator = InputValidator(max_length=5000)
    input_result = input_validator.validate(user_query)

    if not input_result.is_valid:
        raise ValueError(
            f"Input rejected: {input_result.message}"
        )

    cleaned_query = input_result.cleaned_input

    injection_detector = PromptInjectionDetector()
    injection_result = injection_detector.detect(cleaned_query)

    if injection_result.is_suspicious:
        raise ValueError(
            "Input rejected: potential prompt injection detected"
        )

    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer")

    risk_classifier = RiskClassifier()
    output_validator = OutputValidator(max_length=10000)

    approval_manager = ApprovalManager()
    audit_logger = AuditLogger()

    tool_risk_assessments = []
    manager = ConversationManager()

    def safe_log_event(**kwargs):
        """
        Persist audit events without interrupting agent execution.

        Audit logging failures are intentionally prevented from
        changing the outcome of the conversation.
        """
        try:
            audit_logger.log_event(**kwargs)
        except Exception:
            pass

    if conversation_id is None:
        created = manager.create_conversation(
            title=cleaned_query[:100]
        )

        conversation_id = _normalize_conversation_id(created)

        safe_log_event(
            event_type="CONVERSATION_STARTED",
            entity_type="conversation",
            actor="user",
            conversation_id=conversation_id,
            details={
                "source": "conversation_runner",
            },
        )

    else:
        conversation_id = _normalize_conversation_id(
            conversation_id
        )

        existing = manager.get_conversation(conversation_id)

        if existing is None:
            raise ValueError(
                f"Conversation not found: {conversation_id}"
            )

    context_builder = ConversationContext(
        conversation_manager=manager
    )

    conversation_context = context_builder.build_context(
        conversation_id=conversation_id
    )

    manager.add_message(
        conversation_id=conversation_id,
        role="user",
        content=cleaned_query,
        metadata={
            "source": "conversation_runner",
            "input_validation": "PASSED",
            "prompt_injection_check": "PASSED",
        },
    )

    reason_fn = create_conversation_reasoner(
        conversation_context=conversation_context,
        available_tools=AVAILABLE_TOOLS,
    )

    def secure_tool_executor(
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> Any:
        risk_context = (
            f"{cleaned_query}\n"
            f"{tool_input!r}"
        )

        risk_result = risk_classifier.classify(
            tool_name=tool_name,
            user_input=risk_context,
        )

        tool_risk_assessments.append({
            "tool_name": tool_name,
            "risk_level": risk_result.risk_level.value,
            "reason": risk_result.reason,
        })

        if risk_result.risk_level == RiskLevel.HIGH:
            safe_log_event(
                event_type="HIGH_RISK_TOOL_BLOCKED",
                entity_type="tool",
                actor="agent",
                details={
                    "tool_name": tool_name,
                    "risk_level": risk_result.risk_level.value,
                    "reason": risk_result.reason,
                },
                conversation_id=conversation_id,
            )

            raise PermissionError(
                "Tool execution blocked because the tool is "
                "classified as HIGH risk."
            )

        if risk_result.risk_level == RiskLevel.MEDIUM:
            approval_request = approval_manager.create_request(
                conversation_id=conversation_id,
                tool_name=tool_name,
                tool_input=tool_input,
                risk_level=ApprovalRiskLevel.MEDIUM,
                requested_by="agent",
            )

            safe_log_event(
                event_type="APPROVAL_REQUESTED",
                entity_type="approval_request",
                actor="agent",
                details={
                    "tool_name": tool_name,
                    "risk_level": risk_result.risk_level.value,
                    "status": "PENDING",
                },
                conversation_id=conversation_id,
                approval_id=approval_request.approval_id,
                entity_id=str(approval_request.approval_id),
            )

            raise ApprovalRequired(
                approval_id=str(approval_request.approval_id),
                tool_name=tool_name,
                tool_input=tool_input,
            )

        return execute_platform_tool(
            tool_name,
            tool_input,
        )

    try:
        result = run_agent(
            user_query=cleaned_query,
            reason_fn=reason_fn,
            tool_executor=secure_tool_executor,
            max_steps=max_steps,
        )

    except Exception as exc:
        safe_log_event(
            event_type="AGENT_FAILED",
            entity_type="conversation",
            actor="system",
            conversation_id=conversation_id,
            details={
                "status": "FAILED",
                "error": str(exc)[:1000],
                "failure_type": type(exc).__name__,
            },
        )

        raise

    if result.get("status") == "AWAITING_APPROVAL":
        approval_manager.save_agent_state(
            approval_id=result["approval_id"],
            agent_state=result,
        )

    if result.get("status") == "COMPLETED":
        output_result = output_validator.validate(
            result.get("final_answer")
        )

        if not output_result.is_valid:
            result["status"] = "FAILED"
            result["final_answer"] = None

            result["security_error"] = (
                "Assistant output rejected by output validation."
            )

            result["output_validation"] = {
                "status": "REJECTED",
                "detected_issues": (
                    output_result.detected_issues or []
                ),
            }

            safe_log_event(
                event_type="AGENT_OUTPUT_REJECTED",
                entity_type="conversation",
                actor="system",
                conversation_id=conversation_id,
                details={
                    "reason": "Output validation failed",
                    "detected_issues": (
                        output_result.detected_issues or []
                    ),
                },
            )

        else:
            result["final_answer"] = output_result.cleaned_output

            result["output_validation"] = {
                "status": "PASSED",
                "detected_issues": [],
            }

            manager.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=output_result.cleaned_output,
                metadata={
                    "source": "conversation_runner",
                    "status": result["status"],
                    "step_count": result.get("step_count", 0),
                    "output_validation": "PASSED",
                },
            )

            safe_log_event(
                event_type="AGENT_COMPLETED",
                entity_type="conversation",
                actor="system",
                conversation_id=conversation_id,
                details={
                    "status": "COMPLETED",
                    "step_count": result.get("step_count", 0),
                    "output_validation": "PASSED",
                },
            )

    if result.get("status") == "FAILED":
        safe_log_event(
            event_type="AGENT_FAILED",
            entity_type="conversation",
            actor="system",
            conversation_id=conversation_id,
            details={
                "status": "FAILED",
                "error": str(
                    result.get("error")
                    or result.get("security_error")
                    or "Agent execution failed"
                )[:1000],
                "step_count": result.get("step_count", 0),
            },
        )

    result["tool_risk_assessments"] = tool_risk_assessments
    result["conversation_id"] = conversation_id

    return result


def resume_approved_conversation(
    approval_id: str,
    decided_by: str,
    decision_reason: str | None = None,
    approved: bool = True,
    max_steps: int = 15,
) -> dict[str, Any]:
    """
    Decide an approval and, if approved, resume its paused conversation.

    Rejected requests are recorded but never executed.
    Approved requests execute their database-stored tool input.
    """

    if not isinstance(approved, bool):
        raise TypeError("approved must be a boolean")

    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer")

    approval_manager = ApprovalManager()
    audit_logger = AuditLogger()

    approval = approval_manager.get_request(approval_id)

    if approval is None:
        raise ValueError("Approval request not found")

    approval_service = ApprovalService(
        approval_manager=approval_manager,
        audit_logger=audit_logger,
    )

    decided_request = approval_service.decide_request(
        approval_id=approval_id,
        approved=approved,
        decided_by=decided_by,
        decision_reason=decision_reason,
    )

    if not approved:
        conversation_id = str(decided_request.conversation_id)

        final_answer = (
            "Your request was rejected by the administrator. "
            "The requested operation was not executed.\n\n"
            f"Tool: {decided_request.tool_name}\n"
            f"Decision reason: "
            f"{decision_reason or 'No reason provided.'}"
        )

        manager = ConversationManager()

        manager.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=final_answer,
            metadata={
                "source": "conversation_runner",
                "status": "REJECTED",
                "approval_id": str(decided_request.approval_id),
                "output_validation": "NOT_REQUIRED",
            },
        )

        audit_logger.log_event(
            event_type="AGENT_RESUMED_REJECTED",
            entity_type="conversation",
            actor="system",
            conversation_id=conversation_id,
            approval_id=decided_request.approval_id,
            details={
                "status": "REJECTED",
                "tool_name": decided_request.tool_name,
                "decision_reason": decision_reason,
                "tool_executed": False,
            },
        )

        return {
            "status": "REJECTED",
            "approval_id": str(decided_request.approval_id),
            "conversation_id": conversation_id,
            "finished": True,
            "final_answer": final_answer,
            "message": final_answer,
        }


    saved_state = approval_manager.get_agent_state(approval_id)

    if not saved_state:
        raise ValueError("Saved agent state not found")

    conversation_id = str(decided_request.conversation_id)
    original_query = saved_state["user_query"]

    manager = ConversationManager()

    context_builder = ConversationContext(
        conversation_manager=manager
    )

    conversation_context = context_builder.build_context(
        conversation_id=conversation_id
    )

    reason_fn = create_conversation_reasoner(
        conversation_context=conversation_context,
        available_tools=AVAILABLE_TOOLS,
    )

    risk_classifier = RiskClassifier()
    tool_risk_assessments = []

    def secure_tool_executor(
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> Any:
        """Apply the same risk policy to tools requested after resumption."""

        risk_context = (
            f"{original_query}\n"
            f"{tool_input!r}"
        )

        risk_result = risk_classifier.classify(
            tool_name=tool_name,
            user_input=risk_context,
        )

        tool_risk_assessments.append({
            "tool_name": tool_name,
            "risk_level": risk_result.risk_level.value,
            "reason": risk_result.reason,
        })

        if risk_result.risk_level == RiskLevel.HIGH:
            audit_logger.log_event(
                event_type="HIGH_RISK_TOOL_BLOCKED",
                entity_type="tool",
                actor="agent",
                conversation_id=conversation_id,
                details={
                    "tool_name": tool_name,
                    "risk_level": risk_result.risk_level.value,
                    "reason": risk_result.reason,
                },
            )

            raise PermissionError(
                "Tool execution blocked because it is HIGH risk."
            )

        if risk_result.risk_level == RiskLevel.MEDIUM:
            new_request = approval_manager.create_request(
                conversation_id=conversation_id,
                tool_name=tool_name,
                tool_input=tool_input,
                risk_level=ApprovalRiskLevel.MEDIUM,
                requested_by="agent",
            )

            audit_logger.log_event(
                event_type="APPROVAL_REQUESTED",
                entity_type="approval_request",
                actor="agent",
                conversation_id=conversation_id,
                approval_id=new_request.approval_id,
                entity_id=str(new_request.approval_id),
                details={
                    "tool_name": tool_name,
                    "risk_level": risk_result.risk_level.value,
                    "status": "PENDING",
                },
            )

            raise ApprovalRequired(
                approval_id=str(new_request.approval_id),
                tool_name=tool_name,
                tool_input=tool_input,
            )

        return execute_platform_tool(
            tool_name,
            tool_input,
        )

    resumption_service = AgentResumptionService(
        approval_manager=approval_manager,
        approval_service=approval_service,
    )

    result = resumption_service.resume(
        approval_id=str(approval_id),
        reason_fn=reason_fn,
        tool_executor=secure_tool_executor,
        max_steps=max_steps,
    )

    agent_state = result.get("agent_state")

    if (
        agent_state
        and agent_state.get("status") == "AWAITING_APPROVAL"
    ):
        approval_manager.save_agent_state(
            approval_id=agent_state["approval_id"],
            agent_state=agent_state,
        )

    if agent_state and agent_state.get("status") == "COMPLETED":
        output_validator = OutputValidator(max_length=10000)

        output_result = output_validator.validate(
            agent_state.get("final_answer")
        )

        if not output_result.is_valid:
            agent_state["status"] = "FAILED"
            agent_state["final_answer"] = None

            agent_state["security_error"] = (
                "Assistant output rejected by output validation."
            )

            audit_logger.log_event(
                event_type="AGENT_OUTPUT_REJECTED",
                entity_type="conversation",
                actor="system",
                conversation_id=conversation_id,
                details={
                    "reason": "Output validation failed",
                    "detected_issues": (
                        output_result.detected_issues or []
                    ),
                },
            )

        else:
            final_answer = output_result.cleaned_output
            agent_state["final_answer"] = final_answer

            manager.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=final_answer,
                metadata={
                    "source": "conversation_runner",
                    "status": "COMPLETED",
                    "resumed_after_approval": True,
                    "approval_id": str(approval_id),
                    "output_validation": "PASSED",
                },
            )

            audit_logger.log_event(
                event_type="AGENT_RESUMED_COMPLETED",
                entity_type="conversation",
                actor="system",
                conversation_id=conversation_id,
                approval_id=approval_id,
                details={
                    "status": "COMPLETED",
                    "step_count": agent_state.get("step_count", 0),
                },
            )

    result["conversation_id"] = conversation_id
    result["tool_risk_assessments"] = tool_risk_assessments

    return result