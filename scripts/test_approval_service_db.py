from unittest.mock import patch
from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import (
    ApprovalRiskLevel,
    ApprovalStatus,
)
from src.approval.approval_service import ApprovalService
from src.audit.audit_logger import AuditLogger


def main():
    manager = ApprovalManager()
    audit = AuditLogger()
    service = ApprovalService(
        approval_manager=manager,
        audit_logger=audit,
    )


    request = manager.create_request(
        conversation_id=_create_test_conversation(),
        tool_name="skill_extraction",
        tool_input={
            "text": "Python, SQL, machine learning"
        },
        risk_level=ApprovalRiskLevel.MEDIUM,
        requested_by="integration_test",
    )

    approved_request = service.decide_request(
        approval_id=request.approval_id,
        approved=True,
        decided_by="test_reviewer",
        decision_reason="Approved for testing",
    )

    assert approved_request.status == ApprovalStatus.APPROVED
    assert approved_request.execution_started_at is None

    print("PASSED: Approval decision saved")
    print("PASSED: Approval does not execute the tool")


    expected_tool_input = {
        "text": "Python, SQL, machine learning"
    }

    def fake_tool_executor(tool_name, tool_input):
        assert tool_name == "skill_extraction"
        assert tool_input == expected_tool_input
        return {"skills": ["Python", "SQL", "Machine Learning"]}

    with patch(
        "src.approval.approval_service.execute_platform_tool",
        side_effect=fake_tool_executor,
    ):
        execution = service.execute_approved_request(
            request.approval_id
        )

    assert execution["status"] == "EXECUTED"
    assert execution["result"]["skills"] == [
        "Python",
        "SQL",
        "Machine Learning",
    ]

    saved_request = manager.get_request(request.approval_id)
    assert saved_request.status == ApprovalStatus.EXECUTED
    assert saved_request.execution_started_at is not None
    assert saved_request.executed_at is not None

    print("PASSED: Approved tool executed with stored input")
    print("PASSED: EXECUTED status persisted")


    try:
        service.execute_approved_request(request.approval_id)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Duplicate execution should have been rejected"
        )

    print("PASSED: Duplicate execution rejected")


    rejected = manager.create_request(
        conversation_id=request.conversation_id,
        tool_name="skill_extraction",
        tool_input={"text": "Rejected test"},
        risk_level=ApprovalRiskLevel.MEDIUM,
        requested_by="integration_test",
    )

    rejected_request = service.decide_request(
        approval_id=rejected.approval_id,
        approved=False,
        decided_by="test_reviewer",
        decision_reason="Rejected for testing",
    )

    assert rejected_request.status == ApprovalStatus.REJECTED

    with patch(
        "src.approval.approval_service.execute_platform_tool"
    ) as mocked_executor:
        try:
            service.execute_approved_request(rejected.approval_id)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Rejected request should not execute"
            )

        mocked_executor.assert_not_called()

    print("PASSED: Rejected request cannot execute")


    events = audit.list_events(
        approval_id=request.approval_id
    )

    event_types = {
        event["event_type"]
        for event in events
    }

    assert "APPROVAL_GRANTED" in event_types
    assert "APPROVAL_EXECUTED" in event_types

    rejected_events = audit.list_events(
        approval_id=rejected.approval_id
    )

    assert any(
        event["event_type"] == "APPROVAL_REJECTED"
        for event in rejected_events
    )

    print("PASSED: Approval and execution audit events recorded")
    print("PASSED: Rejection audit event recorded")

    print("\nALL APPROVAL SERVICE DATABASE TESTS PASSED")


def _create_test_conversation():
    from src.database.conversation_manager import ConversationManager

    manager = ConversationManager()
    created = manager.create_conversation(
        title="Approval service integration test"
    )

    if isinstance(created, dict):
        return created["conversation_id"]

    return created


if __name__ == "__main__":
    main()
