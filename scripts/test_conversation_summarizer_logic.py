from unittest.mock import patch
from uuid import uuid4
from src.database.conversation_summarizer import ConversationSummarizer


class FakeConversationManager:
    def __init__(self, messages):
        self.messages = messages

    def get_history(self, conversation_id):
        return self.messages


class FakeSummaryManager:
    def __init__(self, existing_summary=None):
        self.existing_summary = existing_summary
        self.saved_summary = None

    def get_summary(self, conversation_id):
        return self.existing_summary

    def save_summary(
        self,
        conversation_id,
        summary,
        covered_through_message_id,
    ):
        self.saved_summary = {
            "summary": summary,
            "covered_through_message_id": (
                covered_through_message_id
            ),
        }

        return self.saved_summary


def create_messages(count):
    return [
        {
            "message_id": message_id,
            "role": (
                "user" if message_id % 2 else "assistant"
            ),
            "content": f"Conversation message {message_id}",
        }
        for message_id in range(1, count + 1)
    ]


def test_incremental_summarization():
    conversation_id = str(uuid4())

    messages = create_messages(10)

    existing_summary = {
        "summary": "Existing summary covering messages 1 to 4.",
        "covered_through_message_id": 4,
    }

    manager = FakeConversationManager(messages)
    summary_manager = FakeSummaryManager(existing_summary)

    summarizer = ConversationSummarizer(
        conversation_manager=manager,
        summary_manager=summary_manager,
        keep_recent=4,
        minimum_old_messages=3,
    )

    result = summarizer.summarize_if_needed(conversation_id)

    assert result["status"] == "NOT_REQUIRED"
    assert summary_manager.saved_summary is None

    messages.append({
        "message_id": 11,
        "role": "user",
        "content": "Conversation message 11",
    })

    with patch(
        "src.database.conversation_summarizer.generate_response",
        return_value="Updated summary covering messages 1 to 7.",
    ) as mock_generate:
        result = summarizer.summarize_if_needed(conversation_id)

    assert result["status"] == "SUMMARY_UPDATED"
    assert result["summarized_message_count"] == 3
    assert result["covered_through_message_id"] == 7

    assert summary_manager.saved_summary[
        "covered_through_message_id"
    ] == 7

    prompt = mock_generate.call_args.kwargs["user_prompt"]

    assert "Existing summary covering messages 1 to 4." in prompt
    assert "Conversation message 5" in prompt
    assert "Conversation message 6" in prompt
    assert "Conversation message 7" in prompt
    assert "Conversation message 8" not in prompt

    print("PASSED: incremental summarization")


def test_missing_checkpoint_is_rejected():
    manager = FakeConversationManager(create_messages(10))

    summary_manager = FakeSummaryManager({
        "summary": "Previous summary",
        "covered_through_message_id": None,
    })

    summarizer = ConversationSummarizer(
        conversation_manager=manager,
        summary_manager=summary_manager,
        keep_recent=4,
        minimum_old_messages=3,
    )

    try:
        summarizer.summarize_if_needed(str(uuid4()))
    except ValueError as error:
        assert "Manual review is required" in str(error)
        print("PASSED: missing checkpoint rejected")
    else:
        raise AssertionError("Expected ValueError")


def main():
    print("CONVERSATION SUMMARIZER LOGIC TESTS")
    print("=" * 60)

    test_incremental_summarization()
    test_missing_checkpoint_is_rejected()

    print("\nALL SUMMARIZER LOGIC TESTS PASSED")


if __name__ == "__main__":
    main()