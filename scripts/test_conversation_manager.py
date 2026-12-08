from src.database.conversation_manager import ConversationManager


def main():
    print("CONVERSATION MANAGER TEST")
    print("=" * 60)

    manager = ConversationManager()

    conversation = manager.create_conversation(
        title="RAG Customer Support Test"
    )

    conversation_id = conversation["conversation_id"]

    print("\n1. CONVERSATION CREATED")
    print("Conversation ID:", conversation_id)
    print("Title:", conversation["title"])

    user_message = manager.add_message(
        conversation_id=conversation_id,
        role="user",
        content="How many annual leave days are available?",
        token_count=10,
        metadata={"source": "test_script"},
    )

    print("\n2. USER MESSAGE SAVED")
    print("Message ID:", user_message["message_id"])
    print("Role:", user_message["role"])

    assistant_message = manager.add_message(
        conversation_id=conversation_id,
        role="assistant",
        content=(
            "The available policy documents contain conflicting "
            "annual leave entitlements. Please check with HR."
        ),
        token_count=25,
        metadata={
            "source": "rag",
            "status": "CONFLICT_DETECTED",
        },
    )

    print("\n3. ASSISTANT MESSAGE SAVED")
    print("Message ID:", assistant_message["message_id"])
    print("Role:", assistant_message["role"])

    saved_conversation = manager.get_conversation(conversation_id)

    print("\n4. CONVERSATION RETRIEVED")
    print("Title:", saved_conversation["title"])
    print("Updated at:", saved_conversation["updated_at"])

    history = manager.get_history(conversation_id)

    print("\n5. CONVERSATION HISTORY")
    for message in history:
        print(f"\n{message['role'].upper()}:")
        print(message["content"])
        print("Metadata:", message["metadata"])

    new_manager = ConversationManager()
    persisted_history = new_manager.get_history(conversation_id)

    assert len(persisted_history) == 2
    assert persisted_history[0]["role"] == "user"
    assert persisted_history[1]["role"] == "assistant"

    print("\n6. PERSISTENCE CHECK: PASSED")
    print("Messages retrieved using a new manager instance")

    print("\nCONVERSATION MANAGER TEST COMPLETED")


if __name__ == "__main__":
    main()
