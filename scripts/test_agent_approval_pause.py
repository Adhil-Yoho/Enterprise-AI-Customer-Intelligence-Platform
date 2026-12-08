from src.agent.agent_loop import (
    ApprovalRequired,
    run_agent,
)


def test_agent_pauses_for_approval():

    def reason_fn(state):
        return {
            "action": "tool",
            "tool": "skill_extraction",
            "input": {"text": "Python developer"},
        }

    def tool_executor(tool_name, tool_input):
        raise ApprovalRequired(
            approval_id="test-approval-123",
            tool_name=tool_name,
            tool_input=tool_input,
        )

    result = run_agent(
        user_query="Extract skills",
        reason_fn=reason_fn,
        tool_executor=tool_executor,
    )

    assert result["status"] == "AWAITING_APPROVAL"
    assert result["approval_id"] == "test-approval-123"
    assert result["pending_tool"]["tool"] == "skill_extraction"

    print("PASSED: Agent pauses for human approval")
    print("PASSED: Approval ID returned")
    print("PASSED: Pending tool details preserved")


if __name__ == "__main__":
    test_agent_pauses_for_approval()
    print("ALL AGENT APPROVAL PAUSE TESTS PASSED")
