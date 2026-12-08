from unittest.mock import patch
from src.agent.conversation_reasoner import (
    create_conversation_reasoner,
    _parse_decision,
)


def test_tool_decision():
    result = _parse_decision(
        '{"action": "tool", "tool": "document_search", '
        '"input": {"query": "leave policy"}}'
    )

    assert result["action"] == "tool"
    assert result["tool"] == "document_search"
    assert result["input"]["query"] == "leave policy"


def test_finish_decision():
    result = _parse_decision(
        '{"action": "finish", "answer": "The answer is 15 days."}'
    )

    assert result["action"] == "finish"
    assert result["answer"] == "The answer is 15 days."


def test_invalid_decision():
    try:
        _parse_decision('{"action": "unknown"}')
        raise AssertionError("Invalid action should have been rejected.")
    except ValueError:
        pass


def test_reasoner_callback():
    context = {
        "summary": "The user previously asked about HR policies.",
        "messages": [],
        "covered_through_message_id": 5,
    }

    tools = [
        {
            "name": "document_search",
            "description": "Search enterprise documents.",
            "parameters": {"query": "string"},
        }
    ]

    with patch(
        "src.agent.conversation_reasoner.generate_response",
        return_value=(
            '{"action": "tool", '
            '"tool": "document_search", '
            '"input": {"query": "annual leave"}}'
        ),
    ) as mocked_generate:

        reasoner = create_conversation_reasoner(
            conversation_context=context,
            available_tools=tools,
        )

        state = {
            "user_query": "How much annual leave do employees receive?",
            "history": [],
            "step_count": 0,
        }

        result = reasoner(state)

        assert result["action"] == "tool"
        assert result["tool"] == "document_search"
        mocked_generate.assert_called_once()


if __name__ == "__main__":
    test_tool_decision()
    print("PASSED: tool decision")

    test_finish_decision()
    print("PASSED: finish decision")

    test_invalid_decision()
    print("PASSED: invalid decision rejected")

    test_reasoner_callback()
    print("PASSED: reasoner callback")

    print("ALL CONVERSATION REASONER TESTS PASSED")
