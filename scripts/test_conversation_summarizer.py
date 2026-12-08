from src.database.conversation_manager import ConversationManager
from src.database.summary_manager import SummaryManager
from src.database.conversation_summarizer import ConversationSummarizer


def main():
    print("CONVERSATION SUMMARISATION TEST")
    print("=" * 60)

    manager = ConversationManager()
    summary_manager = SummaryManager(manager)

    summarizer = ConversationSummarizer(
        conversation_manager=manager,
        summary_manager=summary_manager,
        keep_recent=4,
        minimum_old_messages=3,
    )

    conversation = manager.create_conversation(
        title="Conversation Summarisation Test"
    )
    conversation_id = conversation["conversation_id"]

    print("\n1. TEST CONVERSATION CREATED")
    print("Conversation ID:", conversation_id)

    messages = [
        ("user", "I am building an enterprise customer support platform."),
        ("assistant", "We can use RAG to retrieve company policy documents."),
        ("user", "The platform must preserve conversation history."),
        ("assistant", "PostgreSQL can store conversations and messages."),
        ("user", "The project uses NVIDIA Nemotron for LLM requests."),
        ("assistant", "The LLM can generate grounded answers using retrieved evidence."),
        ("user", "Conflicting HR policies must be reported, not silently resolved."),
        ("assistant", "The answer should cite both conflicting policy documents."),
    ]

    for role, content in messages:
        manager.add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )

    print("\n2. MESSAGES SAVED")
    print("Total messages:", len(manager.get_history(conversation_id)))

    print("\n3. GENERATING SUMMARY")
    print("Older messages will be summarised")
    print("The latest four messages will remain outside the summary")

    result = summarizer.summarize_if_needed(
        str(conversation_id)
    )

    print("\n4. SUMMARISATION RESULT")
    print("Status:", result["status"])
    print(
        "Summarised message count:",
        result["summarized_message_count"],
    )

    if result["status"] == "SUMMARY_UPDATED":
        print(
            "Covered through message ID:",
            result["covered_through_message_id"],
        )
        print("\nGENERATED SUMMARY:")
        print(result["summary"])

    saved_summary = summary_manager.get_summary(conversation_id)

    assert saved_summary is not None
    assert saved_summary["summary"].strip()
    assert saved_summary["covered_through_message_id"] is not None

    original_history = manager.get_history(conversation_id)
    assert len(original_history) == 8

    print("\n5. PERSISTENCE CHECK: PASSED")
    print("Summary retrieved from PostgreSQL.")
    print("Original messages remain stored:", len(original_history))

    second_result = summarizer.summarize_if_needed(
        str(conversation_id)
    )

    print("\n6. REPEATED SUMMARISATION CHECK")
    print("Status:", second_result["status"])
    print("Reason:", second_result["reason"])

    assert second_result["status"] == "NOT_REQUIRED"

    print("\n7. SUMMARISATION TEST: PASSED")
    print("\nCONVERSATION SUMMARISATION TEST COMPLETED")


if __name__ == "__main__":
    main()
