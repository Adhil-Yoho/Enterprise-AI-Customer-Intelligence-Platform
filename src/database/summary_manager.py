from typing import Any
import uuid
import psycopg
from psycopg.rows import dict_row
from src.database.conversation_manager import ConversationManager

class SummaryManager:
    """Manage persisted summaries for conversations"""

    def __init__(
        self,
        conversation_manager: ConversationManager | None = None,
    ):
        self.manager = conversation_manager or ConversationManager()
        self.database_url = self.manager.database_url

    def save_summary(
        self,
        conversation_id: str | uuid.UUID,
        summary: str,
        covered_through_message_id: int | None,
    ) -> dict[str, Any]:
        """Insert or update the current conversation summary"""

        conversation_id = uuid.UUID(str(conversation_id))

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Summary cannot be empty.")

        query = """
            INSERT INTO conversation_summaries (
                conversation_id,
                summary,
                covered_through_message_id,
                updated_at
            )
            VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
            ON CONFLICT (conversation_id)
            DO UPDATE SET
                summary = EXCLUDED.summary,
                covered_through_message_id =
                    EXCLUDED.covered_through_message_id,
                updated_at = CURRENT_TIMESTAMP
            RETURNING
                conversation_id,
                summary,
                covered_through_message_id,
                updated_at;
        """

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        conversation_id,
                        summary.strip(),
                        covered_through_message_id,
                    ),
                )
                return cursor.fetchone()

    def get_summary(
        self,
        conversation_id: str | uuid.UUID,
    ) -> dict[str, Any] | None:
        """Retrieve the current summary for a conversation"""

        conversation_id = uuid.UUID(str(conversation_id))

        query = """
            SELECT
                conversation_id,
                summary,
                covered_through_message_id,
                updated_at
            FROM conversation_summaries
            WHERE conversation_id = %s;
        """

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (conversation_id,))
                return cursor.fetchone()