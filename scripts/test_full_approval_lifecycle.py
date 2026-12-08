import json
from unittest.mock import patch
from src.agent.conversation_runner import (
    run_conversation,
    resume_approved_conversation,
)
from src.approval.approval_manager import ApprovalManager
from src.audit.audit_logger import AuditLogger
from src.database.conversation_manager import ConversationManager


def main():
    print("Starting full approval lifecycle integration test...")

    model_responses = [
        json.dumps({
            "action": "tool",
            "tool": "skill_extraction",
            "input": {
                "text": "Python, SQL, machine learning"
            },
        }),
        json.dumps({
            "action": "finish",
            "answer": (
                "The extracted skills are Python, SQL, "
                "and machine learning."
            ),
        }),
    ]

    def fake_model_response(**kwargs):
        if not model_responses:
            raise AssertionError("Unexpected additional model call")
        return model_responses.pop(0)

    fake_tool_result = {
        "skills": ["Python", "SQL", "Machine Learning"]
    }

    with (
        patch(
            "src.agent.conversation_reasoner.generate_response",
            side_effect=fake_model_response,
        ),
        patch(
            "src.approval.approval_service.execute_platform_tool",
            return_value=fake_tool_result,
        ),
    ):
        paused = run_conversation(
            user_query=(
                "Extract skills from this text: "
                "Python, SQL, and machine learning."
            )
        )

        assert paused["status"] == "AWAITING_APPROVAL"
        approval_id = paused["approval_id"]
        conversation_id = paused["conversation_id"]

        print("PASSED: Initial conversation paused for approval")

        approval_manager = ApprovalManager()
        saved_state = approval_manager.get_agent_state(approval_id)

        assert saved_state is not None
        assert saved_state["status"] == "AWAITING_APPROVAL"

        print("PASSED: Paused agent state persisted in PostgreSQL")

        resumed = resume_approved_conversation(
            approval_id=approval_id,
            decided_by="integration_test_reviewer",
            decision_reason="Approved for integration testing",
            approved=True,
        )

    assert resumed["status"] == "COMPLETED"

    agent_state = resumed["agent_state"]
    assert agent_state["status"] == "COMPLETED"
    assert agent_state["finished"] is True

    print("PASSED: Approval decision and tool execution completed")
    print("PASSED: Agent resumed and generated final answer")

    approval = approval_manager.get_request(approval_id)

    assert approval.status.value == "EXECUTED"
    assert approval.executed_at is not None

    print("PASSED: Approval lifecycle persisted as EXECUTED")

    conversation_manager = ConversationManager()
    messages = conversation_manager.get_history(conversation_id)

    assert any(
        message["role"] == "assistant"
        and "Python" in message["content"]
        for message in messages
    )

    print("PASSED: Final assistant answer persisted")

    audit_logger = AuditLogger()
    events = audit_logger.list_events(
        approval_id=approval_id
    )

    event_types = {
        event["event_type"]
        for event in events
    }

    assert "APPROVAL_GRANTED" in event_types
    assert "APPROVAL_EXECUTED" in event_types
    assert "AGENT_RESUMED_COMPLETED" in event_types

    print("PASSED: Complete approval audit trail recorded")

    print("\nALL FULL APPROVAL LIFECYCLE TESTS PASSED")


if __name__ == "__main__":
    main()
