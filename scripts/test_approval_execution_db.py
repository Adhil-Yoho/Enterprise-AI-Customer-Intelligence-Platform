from src.approval.approval_manager import ApprovalManager
from src.approval.approval_models import (
    ApprovalRiskLevel,
    ApprovalStatus,
)
from src.database.conversation_manager import ConversationManager


def create_approved_request(
    conversation_id,
    approval_manager,
    tool_name,
    tool_input,
):
    """Create and approve a test request."""

    created = approval_manager.create_request(
        conversation_id=conversation_id,
        tool_name=tool_name,
        tool_input=tool_input,
        risk_level=ApprovalRiskLevel.MEDIUM,
        requested_by="test_agent",
    )

    approved = approval_manager.decide(
        approval_id=created.approval_id,
        approved=True,
        decided_by="test_reviewer",
        decision_reason="Approved for execution lifecycle testing",
    )

    assert approved.status == ApprovalStatus.APPROVED

    return created


def test_successful_execution(
    conversation_id,
    approval_manager,
):
    created = create_approved_request(
        conversation_id,
        approval_manager,
        "skill_extraction",
        {"text": "Python, SQL, FastAPI"},
    )

    claimed = approval_manager.claim_approved_request(
        created.approval_id
    )

    assert claimed.status == ApprovalStatus.EXECUTING
    assert claimed.execution_started_at is not None
    print("PASSED: Approved request claimed for execution")

    # Verify the exact stored tool information.
    assert claimed.tool_name == "skill_extraction"
    assert claimed.tool_input == {
        "text": "Python, SQL, FastAPI"
    }
    print("PASSED: Original tool name and input preserved")

    try:
        approval_manager.claim_approved_request(
            created.approval_id
        )
    except ValueError:
        print("PASSED: Duplicate execution claim rejected")
    else:
        raise AssertionError(
            "Duplicate execution claim was accepted"
        )

    executed = approval_manager.mark_executed(
        created.approval_id
    )

    assert executed.status == ApprovalStatus.EXECUTED
    assert executed.executed_at is not None
    print("PASSED: Successful execution recorded")

    final_record = approval_manager.get_request(
        created.approval_id
    )

    assert final_record.status == ApprovalStatus.EXECUTED
    assert final_record.execution_started_at is not None
    assert final_record.executed_at is not None
    print("PASSED: Executed status persisted in PostgreSQL")


def test_failed_execution(
    conversation_id,
    approval_manager,
):
    created = create_approved_request(
        conversation_id,
        approval_manager,
        "document_analysis",
        {
            "file_path": "sample_resume.pdf",
            "job_criteria": ["Python", "SQL"],
        },
    )

    claimed = approval_manager.claim_approved_request(
        created.approval_id
    )

    assert claimed.status == ApprovalStatus.EXECUTING
    print("PASSED: Second request claimed")

    failed = approval_manager.mark_execution_failed(
        approval_id=created.approval_id,
        error="Simulated tool execution failure",
    )

    assert failed.status == ApprovalStatus.FAILED
    assert failed.execution_error == (
        "Simulated tool execution failure"
    )
    print("PASSED: Execution failure recorded")

    final_record = approval_manager.get_request(
        created.approval_id
    )

    assert final_record.status == ApprovalStatus.FAILED
    assert final_record.execution_error == (
        "Simulated tool execution failure"
    )
    print("PASSED: Failure details persisted in PostgreSQL")


def main():
    conversation_manager = ConversationManager()
    approval_manager = ApprovalManager()

    conversation = conversation_manager.create_conversation(
        title="Approval Execution Lifecycle Test"
    )

    conversation_id = conversation["conversation_id"]

    test_successful_execution(
        conversation_id,
        approval_manager,
    )

    test_failed_execution(
        conversation_id,
        approval_manager,
    )

    print("\nALL APPROVAL EXECUTION DATABASE TESTS PASSED")


if __name__ == "__main__":
    main()
