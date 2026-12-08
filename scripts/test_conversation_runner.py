from unittest.mock import patch
from uuid import uuid4
from src.agent import conversation_runner

class FakeConversationManager:
    def __init__(self):
        self.messages = []
        self.created_id = str(uuid4())

    def create_conversation(self, title=None):
        return self.created_id

    def get_conversation(self, conversation_id):
        return {"conversation_id": conversation_id}

    def add_message(
        self,
        conversation_id,
        role,
        content,
        token_count=None,
        metadata=None,
    ):
        self.messages.append(
            {
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "metadata": metadata or {},
            }
        )


class FakeConversationContext:
    def __init__(self, conversation_manager):
        self.manager = conversation_manager

    def build_context(self, conversation_id):
        return {
            "conversation_id": conversation_id,
            "summary": None,
            "messages": [],
            "estimated_tokens": 0,
        }


def fake_run_agent(
    user_query,
    reason_fn,
    tool_executor,
    max_steps,
):
    return {
        "status": "COMPLETED",
        "final_answer": "Test assistant response",
        "step_count": 2,
    }


def test_new_conversation():
    manager = FakeConversationManager()

    with (
        patch.object(
            conversation_runner,
            "ConversationManager",
            return_value=manager,
        ),
        patch.object(
            conversation_runner,
            "ConversationContext",
            FakeConversationContext,
        ),
        patch.object(
            conversation_runner,
            "create_conversation_reasoner",
            return_value=lambda state: {
                "action": "finish",
                "answer": "Test assistant response",
            },
        ),
        patch.object(
            conversation_runner,
            "run_agent",
            side_effect=fake_run_agent,
        ),
    ):
        result = conversation_runner.run_conversation(
            "Summarize the company policy."
        )

    assert result["status"] == "COMPLETED"
    assert result["final_answer"] == "Test assistant response"
    assert result["conversation_id"] == manager.created_id

    assert len(manager.messages) == 2
    assert manager.messages[0]["role"] == "user"
    assert manager.messages[1]["role"] == "assistant"

    print("PASSED: new conversation and message persistence")


def test_existing_conversation():
    manager = FakeConversationManager()
    existing_id = str(uuid4())

    with (
        patch.object(
            conversation_runner,
            "ConversationManager",
            return_value=manager,
        ),
        patch.object(
            conversation_runner,
            "ConversationContext",
            FakeConversationContext,
        ),
        patch.object(
            conversation_runner,
            "create_conversation_reasoner",
            return_value=lambda state: {
                "action": "finish",
                "answer": "Test assistant response",
            },
        ),
        patch.object(
            conversation_runner,
            "run_agent",
            side_effect=fake_run_agent,
        ),
    ):
        result = conversation_runner.run_conversation(
            user_query="What did we discuss?",
            conversation_id=existing_id,
        )

    assert result["conversation_id"] == existing_id
    assert len(manager.messages) == 2
    assert manager.messages[0]["role"] == "user"
    assert manager.messages[1]["role"] == "assistant"

    print("PASSED: existing conversation continuation")


def test_failed_agent_does_not_save_assistant_answer():
    manager = FakeConversationManager()

    with (
        patch.object(
            conversation_runner,
            "ConversationManager",
            return_value=manager,
        ),
        patch.object(
            conversation_runner,
            "ConversationContext",
            FakeConversationContext,
        ),
        patch.object(
            conversation_runner,
            "create_conversation_reasoner",
            return_value=lambda state: {},
        ),
        patch.object(
            conversation_runner,
            "run_agent",
            return_value={
                "status": "FAILED",
                "final_answer": None,
                "step_count": 1,
            },
        ),
    ):
        result = conversation_runner.run_conversation(
            "Run a test query."
        )

    assert result["status"] == "FAILED"
    assert len(manager.messages) == 1
    assert manager.messages[0]["role"] == "user"

    print("PASSED: failed agent does not save a final assistant answer")


if __name__ == "__main__":
    test_new_conversation()
    test_existing_conversation()
    test_failed_agent_does_not_save_assistant_answer()

    print("\nALL CONVERSATION RUNNER TESTS PASSED")
