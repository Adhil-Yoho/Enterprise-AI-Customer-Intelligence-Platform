from typing import Any
from uuid import UUID
from src.database.conversation_manager import ConversationManager
from src.database.conversation_memory import ConversationMemory
from src.database.summary_manager import SummaryManager


class ConversationContext:
    """
    Combine a saved conversation summary and recent messages.

    The summary provides older conversational context.
    Recent messages provide context after the summary checkpoint.

    Both are constrained by a shared token budget.
    """

    def __init__(
        self,
        conversation_manager: ConversationManager | None = None,
        conversation_memory: ConversationMemory | None = None,
        summary_manager: SummaryManager | None = None,
        max_tokens: int = 3000,
        max_messages: int = 10,
    ):
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        if (
            not isinstance(max_messages, int)
            or isinstance(max_messages, bool)
            or max_messages <= 0
        ):
            raise ValueError("max_messages must be a positive integer.")

        self.manager = conversation_manager or ConversationManager()

        self.memory = conversation_memory or ConversationMemory(
            conversation_manager=self.manager,
            max_messages=max_messages,
            max_tokens=max_tokens,
        )

        self.summary_manager = (
            summary_manager or SummaryManager(self.manager)
        )

        self.max_tokens = max_tokens
        self.max_messages = max_messages

    def build_context(
        self,
        conversation_id: str | UUID,
        max_tokens: int | None = None,
        max_messages: int | None = None,
    ) -> dict[str, Any]:
        """Build context from a saved summary and recent messages."""

        conversation_id = str(UUID(str(conversation_id)))

        token_limit = (
            self.max_tokens if max_tokens is None else max_tokens
        )

        message_limit = (
            self.max_messages if max_messages is None else max_messages
        )

        if (
            not isinstance(token_limit, int)
            or isinstance(token_limit, bool)
            or token_limit <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        if (
            not isinstance(message_limit, int)
            or isinstance(message_limit, bool)
            or message_limit <= 0
        ):
            raise ValueError("max_messages must be a positive integer.")

        saved_summary = self.summary_manager.get_summary(
            conversation_id
        )

        summary = None
        summary_tokens = 0
        covered_through_message_id = None

        if saved_summary:
            summary = saved_summary["summary"]

            covered_through_message_id = (
                saved_summary["covered_through_message_id"]
            )

            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("A saved conversation summary is empty.")

            if (
                not isinstance(covered_through_message_id, int)
                or isinstance(covered_through_message_id, bool)
            ):
                raise ValueError(
                    "The saved summary has no valid message checkpoint. "
                    "Manual review is required."
                )

            summary_tokens = self.memory.count_tokens(summary) + 4

            if summary_tokens > token_limit:
                raise ValueError(
                    "The saved conversation summary exceeds "
                    "the available context token budget."
                )

        remaining_tokens = token_limit - summary_tokens

        if remaining_tokens > 0:
            recent_context = self.memory.get_context(
                conversation_id=conversation_id,
                max_messages=message_limit,
                max_tokens=remaining_tokens,
            )

            recent_messages = recent_context["messages"]

            if covered_through_message_id is not None:
                recent_messages = [
                    message
                    for message in recent_messages
                    if message["message_id"]
                    > covered_through_message_id
                ]

            message_tokens = sum(
                self.memory.count_tokens(message["content"]) + 4
                for message in recent_messages
            )

            recent_context = {
                "messages": recent_messages,
                "message_count": len(recent_messages),
                "estimated_tokens": message_tokens,
                "history_truncated": recent_context["history_truncated"],
            }

        else:
            recent_context = {
                "messages": [],
                "message_count": 0,
                "estimated_tokens": 0,
                "history_truncated": True,
            }

        total_tokens = (
            summary_tokens + recent_context["estimated_tokens"]
        )

        return {
            "conversation_id": conversation_id,
            "summary": summary,
            "covered_through_message_id": covered_through_message_id,
            "messages": recent_context["messages"],
            "summary_tokens": summary_tokens,
            "message_tokens": recent_context["estimated_tokens"],
            "estimated_tokens": total_tokens,
            "max_tokens": token_limit,
            "message_count": recent_context["message_count"],
            "history_truncated": recent_context["history_truncated"],
        }
