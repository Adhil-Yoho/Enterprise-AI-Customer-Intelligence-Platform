from src.database.conversation_manager import ConversationManager
from src.database.conversation_memory import ConversationMemory


def main():
    print("SLIDING-WINDOW CONVERSATION MEMORY TEST")
    print("=" * 60)

    manager = ConversationManager()

    conversation = manager.create_conversation(
        title="Sliding Window Memory Test"
    )
    conversation_id = conversation["conversation_id"]

    print("\n1. TEST CONVERSATION CREATED")
    print("Conversation ID:", conversation_id)

    test_messages = [
        ("user", "Hello, I need help."),
        ("assistant", "Of course. What do you need?"),
        ("user", "Explain retrieval augmented generation."),
        ("assistant", "RAG retrieves relevant information before answering."),
        ("user", "What is reranking?"),
        ("assistant", "Reranking sorts retrieved documents by relevance."),
    ]

    for role, content in test_messages:
        manager.add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )

    print("\n2. MESSAGES SAVED")
    print("Total messages:", len(manager.get_history(conversation_id)))

    recent_history = manager.get_history(
        conversation_id,
        limit=4,
    )

    print("\n3. LATEST FOUR MESSAGES FROM DATABASE")
    for message in recent_history:
        print(f"{message['message_id']} | {message['role']}: {message['content']}")

    assert len(recent_history) == 4
    assert recent_history[0]["content"] == (
        "Explain retrieval augmented generation."
    )
    assert recent_history[-1]["content"] == (
        "Reranking sorts retrieved documents by relevance."
    )

    memory = ConversationMemory(
        conversation_manager=manager,
        max_messages=4,
        max_tokens=1000,
    )

    context = memory.get_context(conversation_id)

    print("\n4. SLIDING-WINDOW CONTEXT")
    print("Messages selected:", context["message_count"])
    print("Estimated tokens:", context["estimated_tokens"])
    print("History truncated:", context["history_truncated"])

    for message in context["messages"]:
        print(f"\n{message['role'].upper()}: {message['content']}")

    assert context["message_count"] == 4
    assert context["messages"][0]["content"] == (
        "Explain retrieval augmented generation."
    )
    assert context["messages"][-1]["content"] == (
        "Reranking sorts retrieved documents by relevance."
    )

    small_context = memory.get_context(
        conversation_id,
        max_messages=4,
        max_tokens=20,
    )

    print("\n5. TOKEN-LIMIT TEST")
    print("Messages selected:", small_context["message_count"])
    print("Estimated tokens:", small_context["estimated_tokens"])
    print("Token limit:", small_context["max_tokens"])

    assert small_context["estimated_tokens"] <= 20

    print("\n6. SLIDING-WINDOW TEST: PASSED")
    print("Older messages remain stored in PostgreSQL")
    print("Only recent messages are selected for LLM context")

    print("\nSLIDING-WINDOW MEMORY TEST COMPLETED")


if __name__ == "__main__":
    main()
