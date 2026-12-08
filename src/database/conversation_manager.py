import os
import uuid
from pathlib import Path
from typing import Any
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class ConversationManager:
    """Create conversations and persist their messages in PostgreSQL."""

    ALLOWED_ROLES = {"system", "user", "assistant", "tool"}

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or os.getenv("DATABASE_URL")

        if not self.database_url:
            raise ValueError("DATABASE_URL is missing from the environment.")

    def create_conversation(self, title: str | None = None) -> dict[str, Any]:
        """Create a conversation and return its database record."""

        conversation_id = uuid.uuid4()

        query = """
            INSERT INTO conversations (conversation_id, title)
            VALUES (%s, %s)
            RETURNING conversation_id, title, created_at, updated_at;
        """

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=5,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (conversation_id, title))
                conversation = cursor.fetchone()

        return conversation

    def add_message(
        self,
        conversation_id: str | uuid.UUID,
        role: str,
        content: str,
        token_count: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save a message and update its conversation timestamp."""

        if role not in self.ALLOWED_ROLES:
            raise ValueError(
                f"Invalid role: {role}. "
                f"Allowed roles: {sorted(self.ALLOWED_ROLES)}"
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        if token_count is not None and token_count < 0:
            raise ValueError("token_count cannot be negative.")

        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary.")

        conversation_id = uuid.UUID(str(conversation_id))
        message_metadata = Jsonb(metadata or {})

        insert_query = """
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                token_count,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s)
            RETURNING
                message_id,
                conversation_id,
                role,
                content,
                token_count,
                metadata,
                created_at;
        """

        update_query = """
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = %s;
        """

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=5,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    insert_query,
                    (
                        conversation_id,
                        role,
                        content.strip(),
                        token_count,
                        message_metadata,
                    ),
                )
                message = cursor.fetchone()

                cursor.execute(update_query, (conversation_id,))

                if cursor.rowcount == 0:
                    raise ValueError(
                        f"Conversation not found: {conversation_id}"
                    )

        return message

    def get_conversation(
        self,
        conversation_id: str | uuid.UUID
    ) -> dict[str, Any] | None:
        """Retrieve one conversation by its ID."""

        conversation_id = uuid.UUID(str(conversation_id))

        query = """
            SELECT conversation_id, title, created_at, updated_at
            FROM conversations
            WHERE conversation_id = %s;
        """

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=5,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (conversation_id,))
                return cursor.fetchone()

    
    def get_history(
        self,
        conversation_id: str | uuid.UUID,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve messages chronologically, optionally keeping the newest ones."""

        conversation_id = uuid.UUID(str(conversation_id))

        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero.")

        if limit is None:
            query = """
                SELECT
                    message_id,
                    conversation_id,
                    role,
                    content,
                    token_count,
                    metadata,
                    created_at
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC, message_id ASC;
            """
            parameters = (conversation_id,)

        else:
            query = """
                SELECT *
                FROM (
                    SELECT
                        message_id,
                        conversation_id,
                        role,
                        content,
                        token_count,
                        metadata,
                        created_at
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY created_at DESC, message_id DESC
                    LIMIT %s
                ) AS recent_messages
                ORDER BY created_at ASC, message_id ASC;
            """
            parameters = (conversation_id, limit)

        with psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=5,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                return cursor.fetchall()
