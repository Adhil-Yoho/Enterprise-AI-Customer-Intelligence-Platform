from typing import Any
import tiktoken
from src.database.conversation_manager import ConversationManager


class ConversationMemory:
    """
    Build a recent-message context window from persisted conversation history.

    The complete history remains in PostgreSQL. This class only selects
    the messages that should be supplied to the next LLM request.
    """

    def __init__(
        self,
        conversation_manager: ConversationManager | None = None,
        max_messages: int = 10,
        max_tokens: int = 3000,
    ):
        if (
            not isinstance(max_messages, int)
            or isinstance(max_messages, bool)
            or max_messages <= 0
        ):
            raise ValueError("max_messages must be a positive integer.")

        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        self.manager = conversation_manager or ConversationManager()
        self.max_messages = max_messages
        self.max_tokens = max_tokens

        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Estimate the number of tokens in a text string."""
        return len(self.encoding.encode(text))

    def estimate_message_tokens(self, message: dict[str, Any]) -> int:
        """Estimate tokens for a role and its message content."""
        role_tokens = self.count_tokens(message["role"])
        content_tokens = self.count_tokens(message["content"])

        return role_tokens + content_tokens + 4

    def get_context(
        self,
        conversation_id: str,
        max_messages: int | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """
        Return the newest messages that fit both message and token limits.

        Fetches at most one extra message to determine whether older
        conversation history exists. Only one database retrieval is needed.
        """

        message_limit = (
            self.max_messages if max_messages is None else max_messages
        )

        token_limit = (
            self.max_tokens if max_tokens is None else max_tokens
        )

        if (
            not isinstance(message_limit, int)
            or isinstance(message_limit, bool)
            or message_limit <= 0
        ):
            raise ValueError("max_messages must be a positive integer.")

        if (
            not isinstance(token_limit, int)
            or isinstance(token_limit, bool)
            or token_limit <= 0
        ):
            raise ValueError("max_tokens must be a positive integer.")

        candidates = self.manager.get_history(
            conversation_id,
            limit=message_limit + 1,
        )

        history_truncated = len(candidates) > message_limit

        candidates = candidates[-message_limit:]

        selected_messages = []
        total_tokens = 0

        for message in reversed(candidates):
            message_tokens = self.estimate_message_tokens(message)

            if total_tokens + message_tokens > token_limit:
                history_truncated = True
                break

            selected_messages.append(message)
            total_tokens += message_tokens

        selected_messages.reverse()

        return {
            "conversation_id": str(conversation_id),
            "messages": selected_messages,
            "message_count": len(selected_messages),
            "estimated_tokens": total_tokens,
            "max_messages": message_limit,
            "max_tokens": token_limit,
            "history_truncated": history_truncated,
        }