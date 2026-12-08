from src.agent.agent_loop import run_agent


def mock_reasoner(state):
    """Simulate the LLM's decisions."""

    if state["step_count"] == 0:
        return {
            "action": "tool",
            "tool": "search_policy",
            "input": {
                "query": state["user_query"]
            },
        }

    return {
        "action": "finish",
        "answer": (
            "The retrieved policy states that employees "
            "receive 15 annual PTO days."
        ),
    }


def mock_tool_executor(tool_name, tool_input):
    """Simulate a tool response."""

    if tool_name == "search_policy":
        return {
            "result": "15 annual PTO days",
            "source": "01_PTO_and_Leave_Policy.pdf",
        }

    raise ValueError("Unknown tool")


def main():
    result = run_agent(
        user_query="How many annual PTO days are provided?",
        reason_fn=mock_reasoner,
        tool_executor=mock_tool_executor,
    )

    print("Agent status:", result["status"])
    print("Steps:", result["step_count"])
    print("History:", result["history"])
    print("Final answer:", result["final_answer"])


if __name__ == "__main__":
    main()
