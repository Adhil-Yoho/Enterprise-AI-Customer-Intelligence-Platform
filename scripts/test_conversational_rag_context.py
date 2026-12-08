from __future__ import annotations
from src.database.conversation_manager import ConversationManager
from src.database.conversation_memory import ConversationMemory
from src.database.summary_manager import SummaryManager
from src.rag.conversation_context_builder import (
    build_conversation_context,
)
from src.rag.context_builder import build_context
from src.rag import answer_generator


def main():
    print("CONVERSATIONAL RAG CONTEXT INTEGRATION TEST")
    print("=" * 65)

    print("\n1. CREATE TEST CONVERSATION")

    manager = ConversationManager()

    memory = ConversationMemory(
        conversation_manager=manager,
        max_messages=10,
        max_tokens=3000,
    )

    summary_manager = SummaryManager(
        conversation_manager=manager,
    )

    conversation = manager.create_conversation(
        title="Conversational RAG Integration Test"
    )

    conversation_id = str(conversation["conversation_id"])

    print("Conversation created successfully.")
    print(f"Conversation ID: {conversation_id}")


    print("\n2. ADD CONVERSATION MESSAGES")

    messages = [
        (
            "user",
            "I want to understand our company's annual leave policy.",
        ),
        (
            "assistant",
            "I can search the available HR policy documents.",
        ),
        (
            "user",
            "How many annual leave days are available?",
        ),
        (
            "assistant",
            "The retrieved documents contain different annual leave values.",
        ),
        (
            "user",
            "Does the same policy mention sick leave?",
        ),
        (
            "assistant",
            "I will check the available policy evidence for sick leave.",
        ),
    ]

    saved_message_ids = []

    for role, content in messages:
        saved = manager.add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata={"test": "conversational_rag"},
        )

        saved_message_ids.append(saved["message_id"])

    print(f"Messages saved: {len(saved_message_ids)}")


    print("\n3. SAVE CONVERSATION SUMMARY")

    summary_text = (
        "The user is discussing the company's HR policies. "
        "The conversation has covered annual leave entitlement "
        "and the need to examine sick leave information."
    )

    summary_manager.save_summary(
        conversation_id=conversation_id,
        summary=summary_text,
        covered_through_message_id=saved_message_ids[1],
    )

    print("Conversation summary saved")


    print("\n4. BUILD CONVERSATION CONTEXT")

    conversation_context = build_conversation_context(
        conversation_id=conversation_id,
        memory=memory,
        summary_manager=summary_manager,
        max_recent_messages=4,
        max_recent_tokens=2000,
        max_summary_tokens=500,
    )

    print(
        "Summary found:",
        conversation_context["summary_found"],
    )

    print(
        "Recent messages:",
        conversation_context["recent_message_count"],
    )

    print(
        "Recent message tokens:",
        conversation_context["recent_tokens"],
    )

    print(
        "History truncated:",
        conversation_context["history_truncated"],
    )

    assert conversation_context["summary_found"] is True
    assert conversation_context["recent_message_count"] == 4


    print("\n5. BUILD RETRIEVED DOCUMENT EVIDENCE")

    evidence_result = {
        "status": "CONFLICT_DETECTED",
        "conflict_detected": True,
        "selected_evidence": [
            {
                "source_file": "hr_policy_01_leave.pdf",
                "page_number": 1,
                "text": (
                    "Annual leave entitlement is 24 days per year."
                ),
            },
            {
                "source_file": "01_PTO_and_Leave_Policy.pdf",
                "page_number": 1,
                "text": (
                    "Annual PTO entitlement is 15 days per year."
                ),
            },
        ],
    }

    evidence_context = build_context(evidence_result)

    print("Evidence context status:", evidence_context["status"])
    print(
        "Conflict detected:",
        evidence_context["conflict_detected"],
    )
    print("Retrieved sources:", len(evidence_context["sources"]))

    assert evidence_context["conflict_detected"] is True


    print("\n6. PREPARE MOCK LLM RESPONSE")

    def fake_generate_response(
        system_prompt,
        user_prompt,
        max_tokens=1200,
    ):
        assert "CONVERSATION SUMMARY" in user_prompt
        assert "RECENT CONVERSATION" in user_prompt

        assert "RETRIEVED DOCUMENT EVIDENCE" in user_prompt

        assert "24 days per year" in user_prompt
        assert "15 days per year" in user_prompt

        assert "Conversation memory is NOT verified company policy evidence." in (
            system_prompt
        )

        return (
            "The available documents contain conflicting annual leave "
            "entitlements. One document states 24 days per year "
            "[Source: hr_policy_01_leave.pdf, Page 1], while another "
            "states 15 days per year "
            "[Source: 01_PTO_and_Leave_Policy.pdf, Page 1]. "
            "Please confirm the applicable policy with HR."
        )

    original_generate_response = answer_generator.generate_response

    answer_generator.generate_response = fake_generate_response

    try:

        print("\n7. GENERATE CONVERSATIONAL RAG ANSWER")

        result = answer_generator.generate_rag_answer(
            question="Does the same policy mention sick leave?",
            context_result=evidence_context,
            conversation_context=conversation_context,
        )

    finally:
        answer_generator.generate_response = original_generate_response

    print("Answer status:", result["status"])
    print("LLM called:", result["llm_called"])

    print(
        "Citation validation:",
        result["citation_validation"]["valid"],
    )

    print("\nGenerated answer:")
    print(result["answer"])

    assert result["status"] == "ANSWER_GENERATED"
    assert result["llm_called"] is True
    assert result["citation_validation"]["valid"] is True


    print("\n8. VERIFY ORIGINAL CONVERSATION HISTORY")

    original_history = manager.get_history(conversation_id)

    print("Original messages:", len(original_history))

    assert len(original_history) == 6

    print("Original conversation history preserved")


    print("\n" + "=" * 65)
    print("CONVERSATIONAL RAG CONTEXT INTEGRATION TEST PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()