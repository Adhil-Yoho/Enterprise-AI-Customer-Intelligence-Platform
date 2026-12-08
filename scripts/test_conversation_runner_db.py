from unittest.mock import patch
from src.agent import conversation_runner
from src.database.conversation_manager import ConversationManager


def fake_run_agent(
    user_query,
    reason_fn,
    tool_executor,
    max_steps,
):
    return {
        "status": "COMPLETED",
        "final_answer": f"Database integration response to: {user_query}",
        "step_count": 1,
    }


def main():
    manager = ConversationManager()

    with (
        patch.object(
            conversation_runner,
            "ConversationManager",
            return_value=manager,
        ),
        patch.object(
            conversation_runner,
            "create_conversation_reasoner",
            return_value=lambda state: {
                "action": "finish",
                "answer": "Mocked response",
            },
        ),
        patch.object(
            conversation_runner,
            "run_agent",
            side_effect=fake_run_agent,
        ),
    ):
        first_result = conversation_runner.run_conversation(
            "Explain our company leave policy."
        )

        conversation_id = first_result["conversation_id"]

        assert first_result["status"] == "COMPLETED"

        second_result = conversation_runner.run_conversation(
            user_query="Summarize that in one sentence.",
            conversation_id=conversation_id,
        )

        assert second_result["status"] == "COMPLETED"
        assert second_result["conversation_id"] == conversation_id

    history = manager.get_history(conversation_id)

    assert len(history) == 4, (
        f"Expected 4 messages, received {len(history)}"
    )

    expected_roles = ["user", "assistant", "user", "assistant"]
    actual_roles = [message["role"] for message in history]

    assert actual_roles == expected_roles, (
        f"Unexpected message sequence: {actual_roles}"
    )

    assert history[0]["content"] == (
        "Explain our company leave policy."
    )
    assert history[2]["content"] == (
        "Summarize that in one sentence."
    )

    print("PASSED: conversation created in PostgreSQL")
    print("PASSED: first user and assistant messages persisted")
    print("PASSED: existing conversation resumed")
    print("PASSED: second user and assistant messages persisted")
    print("PASSED: message order verified")
    print(f"Conversation ID: {conversation_id}")
    print("\nALL POSTGRESQL RUNNER INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
