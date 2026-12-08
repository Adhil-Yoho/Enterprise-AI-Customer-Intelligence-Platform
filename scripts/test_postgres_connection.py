from src.database.conversation_manager import ConversationManager

def main():
    manager = ConversationManager()

    conversation = manager.create_conversation(
        title="PostgreSQL Connection Test"
    )

    conversation_id = conversation["conversation_id"]

    print("PASSED: PostgreSQL connection")
    print("PASSED: Conversation created")
    print("Conversation ID:", conversation_id)

    manager.add_message(
        conversation_id=conversation_id,
        role="user",
        content="PostgreSQL integration test message",
    )

    history = manager.get_history(conversation_id)

    assert len(history) == 1
    assert history[0]["content"] == (
        "PostgreSQL integration test message"
    )

    print("PASSED: Message inserted")
    print("PASSED: Message retrieved")
    print("\nALL POSTGRESQL CONNECTION TESTS PASSED")


if __name__ == "__main__":
    main()
