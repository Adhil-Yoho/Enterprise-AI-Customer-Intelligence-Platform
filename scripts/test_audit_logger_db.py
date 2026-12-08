from uuid import uuid4
from src.audit.audit_logger import AuditLogger
from src.database.conversation_manager import ConversationManager


def main():
    conversation_manager = ConversationManager()
    audit_logger = AuditLogger()

    conversation = conversation_manager.create_conversation(
        title="Phase 5 Audit Integration Test"
    )
    conversation_id = conversation["conversation_id"]

    approval_id = uuid4()

    created = audit_logger.log_event(
        event_type="APPROVAL_REQUESTED",
        entity_type="approval",
        entity_id=str(approval_id),
        actor="test_agent",
        conversation_id=conversation_id,
        approval_id=approval_id,
        details={
            "tool_name": "document_analysis",
            "risk_level": "MEDIUM",
        },
    )

    assert created["event_type"] == "APPROVAL_REQUESTED"
    assert created["actor"] == "test_agent"
    assert created["details"]["risk_level"] == "MEDIUM"
    print("PASSED: audit event created in PostgreSQL")

    retrieved = audit_logger.get_event(created["event_id"])

    assert retrieved is not None
    assert retrieved["event_id"] == created["event_id"]
    print("PASSED: audit event retrieved")

    events = audit_logger.list_events(
        conversation_id=conversation_id,
        approval_id=approval_id,
    )

    assert len(events) == 1
    assert events[0]["event_type"] == "APPROVAL_REQUESTED"
    print("PASSED: audit events filtered by conversation and approval")

    second = audit_logger.log_event(
        event_type="TOOL_EXECUTION_BLOCKED",
        entity_type="tool",
        entity_id="document_analysis",
        actor="test_agent",
        conversation_id=conversation_id,
        approval_id=approval_id,
        details={"reason": "Awaiting approval"},
    )

    assert second["event_type"] == "TOOL_EXECUTION_BLOCKED"

    events = audit_logger.list_events(
        approval_id=approval_id,
        limit=10,
    )

    assert len(events) == 2
    print("PASSED: multiple audit events recorded")

    try:
        audit_logger.log_event(
            event_type="",
            entity_type="approval",
            actor="test_agent",
        )
    except ValueError:
        print("PASSED: invalid event type rejected")
    else:
        raise AssertionError("Empty event type was accepted")

    print("\nALL AUDIT LOGGER DATABASE TESTS PASSED")


if __name__ == "__main__":
    main()
