from __future__ import annotations
from typing import Any
from src.database.conversation_memory import ConversationMemory
from src.database.summary_manager import SummaryManager
from src.rag.token_tracker import (
    count_message_tokens,
    count_text_tokens,
)


def build_conversation_context(
    conversation_id: str,
    memory: ConversationMemory | None = None,
    summary_manager: SummaryManager | None = None,
    max_recent_messages: int = 10,
    max_recent_tokens: int = 2000,
    max_summary_tokens: int = 500,
) -> dict[str, Any]:
    """
    Retrieve the saved summary and recent conversation messages.

    Conversation memory is contextual information, not factual
    evidence. Factual claims must be supported by retrieved documents.
    """

    if not conversation_id or not str(conversation_id).strip():
        raise ValueError("conversation_id cannot be empty")

    if max_recent_messages <= 0:
        raise ValueError("max_recent_messages must be positive")

    if max_recent_tokens <= 0 or max_summary_tokens <= 0:
        raise ValueError("Token limits must be positive")

    memory = memory or ConversationMemory()
    summary_manager = summary_manager or SummaryManager(
        conversation_manager=memory.manager
    )

    recent_result = memory.get_context(
        conversation_id=conversation_id,
        max_messages=max_recent_messages,
        max_tokens=max_recent_tokens,
    )

    recent_messages = recent_result["messages"]

    saved_summary = summary_manager.get_summary(conversation_id)

    summary_text = ""

    if saved_summary:
        summary_text = str(saved_summary.get("summary", "")).strip()

    summary_tokens = count_text_tokens(summary_text) if summary_text else 0

    summary_truncated = False

    if summary_text and summary_tokens > max_summary_tokens:
        encoding = memory.encoding
        summary_token_ids = encoding.encode(summary_text)
        summary_text = encoding.decode(
            summary_token_ids[:max_summary_tokens]
        )
        summary_tokens = count_text_tokens(summary_text)
        summary_truncated = True

    recent_tokens = count_message_tokens(recent_messages)

    total_memory_tokens = summary_tokens + recent_tokens

    formatted_messages = []

    for message in recent_messages:
        role = str(message.get("role", "unknown")).upper()
        content = str(message.get("content", ""))

        formatted_messages.append(
            f"{role}: {content}"
        )

    return {
        "conversation_id": str(conversation_id),
        "summary": summary_text,
        "summary_tokens": summary_tokens,
        "summary_found": bool(summary_text),
        "summary_truncated": summary_truncated,
        "recent_messages": recent_messages,
        "recent_message_count": len(recent_messages),
        "recent_messages_text": "\n".join(formatted_messages),
        "recent_tokens": recent_tokens,
        "history_truncated": recent_result["history_truncated"],
        "total_memory_tokens": total_memory_tokens,
        "max_summary_tokens": max_summary_tokens,
        "max_recent_tokens": max_recent_tokens,
    }
