import json
from unittest.mock import patch
from src.agent.conversation_runner import run_conversation
from src.approval.approval_manager import ApprovalManager
from src.audit.audit_logger import AuditLogger


def fake_model_response(**kwargs):
    """Return a predictable MEDIUM-risk tool decision."""
    return json.dumps({
        "action": "tool",
        "tool": "skill_extraction",
        "input": {
            "text": "Python, SQL, machine learning"
        },
    })


def main():
    print("Starting conversation approval integration test...")

    with patch(
        "src.agent.conversation_reasoner.generate_response",
        side_effect=fake_model_response,
    ):
        result = run_conversation(
            user_query=(
                "Extract the skills from this text: "
                "Python, SQL, and machine learning."
            )
        )

    assert result["status"] == "AWAITING_APPROVAL", (
        f"Unexpected status: {result['status']}"
    )
    print("PASSED: Agent paused for human approval")

    approval_id = result.get("approval_id")
    assert approval_id, "Approval ID was not returned"
    print("PASSED: Approval ID returned")

    pending_tool = result.get("pending_tool")
    assert pending_tool is not None
    assert pending_tool["tool"] == "skill_extraction"
    assert pending_tool["input"] == {
        "text": "Python, SQL, machine learning"
    }
    print("PASSED: Pending tool and original input preserved")

    approval_manager = ApprovalManager()
    approval = approval_manager.get_request(approval_id)

    assert approval is not None
    assert approval.status.value == "PENDING"
    assert approval.tool_name == "skill_extraction"
    assert approval.tool_input == {
        "text": "Python, SQL, machine learning"
    }
    assert str(approval.conversation_id) == result["conversation_id"]
    print("PASSED: PENDING approval persisted in PostgreSQL")

    audit_logger = AuditLogger()
    events = audit_logger.list_events(
        conversation_id=result["conversation_id"],
        approval_id=approval_id,
    )

    assert any(
        event["event_type"] == "APPROVAL_REQUESTED"
        for event in events
    ), "APPROVAL_REQUESTED audit event was not found"

    print("PASSED: APPROVAL_REQUESTED audit event recorded")

    assert approval.execution_started_at is None
    assert approval.executed_at is None
    print("PASSED: Tool was not executed before approval")

    print("\nALL CONVERSATION APPROVAL INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
