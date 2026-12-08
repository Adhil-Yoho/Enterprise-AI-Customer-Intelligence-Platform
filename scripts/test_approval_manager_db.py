from uuid import uuid4
from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import (
    ApprovalRiskLevel,
    ApprovalStatus,
)
from src.database.conversation_manager import ConversationManager


def main():
    conversation_manager = ConversationManager()
    approval_manager = ApprovalManager()

    conversation = conversation_manager.create_conversation(
        title="Phase 5 Approval Integration Test"
    )
    conversation_id = conversation["conversation_id"]

    created = approval_manager.create_request(
        conversation_id=conversation_id,
        tool_name="document_analysis",
        tool_input={
            "file_path": "sample_resume.pdf",
            "job_criteria": ["Python", "SQL"],
        },
        risk_level=ApprovalRiskLevel.MEDIUM,
        requested_by="test_agent",
    )

    assert created.status == ApprovalStatus.PENDING
    assert created.tool_name == "document_analysis"
    assert created.conversation_id == conversation_id
    print("PASSED: approval request created in PostgreSQL")

    retrieved = approval_manager.get_request(created.approval_id)

    assert retrieved is not None
    assert retrieved.approval_id == created.approval_id
    assert retrieved.tool_input["job_criteria"] == ["Python", "SQL"]
    print("PASSED: approval request retrieved")

    pending = approval_manager.list_pending(conversation_id)

    assert any(
        item.approval_id == created.approval_id
        for item in pending
    )
    print("PASSED: pending approval request listed")

    approved = approval_manager.decide(
        approval_id=created.approval_id,
        approved=True,
        decided_by="test_reviewer",
        decision_reason="Approved for controlled testing",
    )

    assert approved.status == ApprovalStatus.APPROVED
    assert approved.decided_by == "test_reviewer"
    assert approved.decided_at is not None
    print("PASSED: approval decision saved")

    final_record = approval_manager.get_request(created.approval_id)

    assert final_record.status == ApprovalStatus.APPROVED
    print("PASSED: final approval status verified")

    try:
        approval_manager.decide(
            approval_id=created.approval_id,
            approved=False,
            decided_by="second_reviewer",
            decision_reason="Attempt to overwrite decision",
        )
    except ValueError:
        print("PASSED: repeated decision rejected")
    else:
        raise AssertionError("Repeated approval decision was accepted")

    print("\nALL APPROVAL MANAGER DATABASE TESTS PASSED")


if __name__ == "__main__":
    main()
