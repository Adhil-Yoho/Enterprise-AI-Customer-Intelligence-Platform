from uuid import uuid4
from src.database.conversation_context import ConversationContext

class FakeMemory:
    def count_tokens(self, text):
        return len(text.split())

    def get_context(
        self,
        conversation_id,
        max_messages=None,
        max_tokens=None,
    ):
        messages = [
            {
                "message_id": 5,
                "role": "user",
                "content": "Latest question",
            },
            {
                "message_id": 6,
                "role": "assistant",
                "content": "Latest answer",
            },
        ]

        selected = []
        total_tokens = 0

        for message in reversed(messages[-max_messages:]):
            tokens = self.count_tokens(message["content"]) + 5

            if total_tokens + tokens > max_tokens:
                break

            selected.append(message)
            total_tokens += tokens

        selected.reverse()

        return {
            "messages": selected,
            "message_count": len(selected),
            "estimated_tokens": total_tokens,
            "history_truncated": len(selected) < len(messages),
        }


class FakeSummaryManager:
    def __init__(self, summary=None):
        self.summary = summary

    def get_summary(self, conversation_id):
        return self.summary


def test_context_without_summary():
    context = ConversationContext(
        conversation_memory=FakeMemory(),
        summary_manager=FakeSummaryManager(),
        max_tokens=100,
        max_messages=10,
    )

    result = context.build_context(str(uuid4()))

    assert result["summary"] is None
    assert result["summary_tokens"] == 0
    assert result["message_count"] == 2
    assert result["estimated_tokens"] <= 100

    print("PASSED: context without summary")


def test_context_with_summary():
    saved_summary = {
        "summary": "User is building an enterprise support platform.",
        "covered_through_message_id": 4,
    }

    context = ConversationContext(
        conversation_memory=FakeMemory(),
        summary_manager=FakeSummaryManager(saved_summary),
        max_tokens=100,
        max_messages=10,
    )

    result = context.build_context(str(uuid4()))

    assert result["summary"] == saved_summary["summary"]
    assert result["covered_through_message_id"] == 4
    assert result["summary_tokens"] > 0
    assert result["message_count"] == 2
    assert result["estimated_tokens"] <= 100

    print("PASSED: context with summary")


def test_context_rejects_invalid_token_limit():
    context = ConversationContext(
        conversation_memory=FakeMemory(),
        summary_manager=FakeSummaryManager(),
    )

    try:
        context.build_context(str(uuid4()), max_tokens=0)
    except ValueError:
        print("PASSED: invalid token limit rejected")
    else:
        raise AssertionError("Expected ValueError")


def test_context_rejects_missing_summary_checkpoint():
    saved_summary = {
        "summary": "Previous conversation summary.",
        "covered_through_message_id": None,
    }

    context = ConversationContext(
        conversation_memory=FakeMemory(),
        summary_manager=FakeSummaryManager(saved_summary),
    )

    try:
        context.build_context(str(uuid4()))
    except ValueError:
        print("PASSED: missing summary checkpoint rejected")
    else:
        raise AssertionError("Expected ValueError")


def main():
    print("CONVERSATION CONTEXT TESTS")
    print("=" * 60)

    test_context_without_summary()
    test_context_with_summary()
    test_context_rejects_invalid_token_limit()
    test_context_rejects_missing_summary_checkpoint()

    print("\nALL CONVERSATION CONTEXT TESTS PASSED")


if __name__ == "__main__":
    main()