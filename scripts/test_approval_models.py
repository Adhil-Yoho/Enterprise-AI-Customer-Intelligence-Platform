from uuid import uuid4
from src.approval.approval_models import (
    ApprovalRiskLevel,
    ApprovalStatus,
    validate_approval_request,
    validate_approval_decision,
)


def test_valid_approval_request():
    validate_approval_request(
        tool_name="document_analysis",
        tool_input={"file_path": "resume.pdf"},
        requested_by="agent",
    )
    print("PASSED: valid approval request")


def test_empty_tool_name_rejected():
    try:
        validate_approval_request("", {}, "agent")
    except ValueError:
        print("PASSED: empty tool name rejected")
    else:
        raise AssertionError("Empty tool name was accepted")


def test_invalid_tool_input_rejected():
    try:
        validate_approval_request(
            "document_search", "invalid", "agent"
        )
    except TypeError:
        print("PASSED: invalid tool input rejected")
    else:
        raise AssertionError("Invalid tool input was accepted")


def test_invalid_reviewer_rejected():
    try:
        validate_approval_decision("", None)
    except ValueError:
        print("PASSED: empty reviewer rejected")
    else:
        raise AssertionError("Empty reviewer was accepted")


def test_enum_values():
    assert ApprovalStatus.PENDING.value == "PENDING"
    assert ApprovalStatus.APPROVED.value == "APPROVED"
    assert ApprovalStatus.REJECTED.value == "REJECTED"
    assert ApprovalStatus.EXPIRED.value == "EXPIRED"

    assert ApprovalRiskLevel.LOW.value == "LOW"
    assert ApprovalRiskLevel.MEDIUM.value == "MEDIUM"
    assert ApprovalRiskLevel.HIGH.value == "HIGH"

    print("PASSED: approval enum values")


if __name__ == "__main__":
    test_valid_approval_request()
    test_empty_tool_name_rejected()
    test_invalid_tool_input_rejected()
    test_invalid_reviewer_rejected()
    test_enum_values()

    print("\nALL APPROVAL MODEL TESTS PASSED")
