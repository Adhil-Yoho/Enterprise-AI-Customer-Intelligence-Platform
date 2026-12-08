from src.agent.agent_loop import ApprovalRequired, run_agent


def main():
    original_state = run_agent(
        user_query="Extract skills from this text",
        reason_fn=lambda state: {
            "action": "tool",
            "tool": "skill_extraction",
            "input": {"text": "Python and SQL"},
        },
        tool_executor=lambda name, data: (
            _raise_approval()
        ),
    )

    assert original_state["status"] == "AWAITING_APPROVAL"
    assert original_state["step_count"] == 0

    decisions = [
        {
            "action": "finish",
            "answer": "The text contains Python and SQL skills.",
        }
    ]

    def reason_fn(state):
        assert state["user_query"] == "Extract skills from this text"
        assert len(state["history"]) == 1
        assert state["history"][0]["observation"] == {
            "skills": ["Python", "SQL"]
        }
        return decisions.pop(0)

    resumed = run_agent(
        user_query=original_state["user_query"],
        reason_fn=reason_fn,
        tool_executor=lambda name, data: None,
        initial_state={
            **original_state,
            "history": [
                {
                    "step": 1,
                    "tool": "skill_extraction",
                    "input": {"text": "Python and SQL"},
                    "observation": {
                        "skills": ["Python", "SQL"]
                    },
                }
            ],
            "step_count": 1,
        },
    )

    assert resumed["status"] == "COMPLETED"
    assert resumed["finished"] is True
    assert "Python and SQL" in resumed["final_answer"]

    print("PASSED: Paused agent state preserved")
    print("PASSED: Agent resumed with previous tool observation")
    print("PASSED: Agent generated final answer")
    print("\nALL AGENT RESUMPTION TESTS PASSED")


def _raise_approval():
    raise ApprovalRequired(
        approval_id="test-approval-id",
        tool_name="skill_extraction",
        tool_input={"text": "Python and SQL"},
    )


if __name__ == "__main__":
    main()
