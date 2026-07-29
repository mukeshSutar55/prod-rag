"""
Long-term chat history, persisted in Supabase's `messages` and
`conversations` tables (see supabase_messages_table.sql).

This module uses the SERVICE ROLE client (get_admin_client), which bypasses
Postgres row-level security entirely. That means user isolation is enforced
HERE, in this file, not by the database — every function below takes a
user_id and every query/insert/delete filters or sets it explicitly. Do not
add a function to this module that touches the `messages` or
`conversations` tables without an explicit user_id filter.

(The RLS policies in supabase_messages_table.sql are still worth keeping
as a defense-in-depth backstop for any other client that might query these
tables directly with a user JWT — e.g. if you build a mobile app against
Supabase directly later — but this module doesn't rely on them.)

All functions are best-effort in normal operation: if persistence fails,
the caller can choose to surface it, but the in-memory chat itself keeps
working either way.
"""

import logging
from typing import Any, Dict, List, Optional

from app.auth import get_admin_client

logger = logging.getLogger(__name__)

MESSAGES_TABLE = "messages"
CONVERSATIONS_TABLE = "conversations"


def list_conversations(user_id: str) -> List[Dict[str, Any]]:
    """List a user's conversations, most recently created first."""
    client = get_admin_client()
    try:
        response = (
            client.table(CONVERSATIONS_TABLE)
            .select("id, title, index_name, created_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return response.data
    except Exception:
        logger.exception("Failed to list conversations for user_id=%s", user_id)
        return []


def create_conversation(
    user_id: str, index_name: str, title: Optional[str] = None
) -> Optional[str]:
    """Create a new conversation and return its id, or None on failure."""
    client = get_admin_client()
    try:
        response = (
            client.table(CONVERSATIONS_TABLE)
            .insert(
                {
                    "user_id": user_id,
                    "index_name": index_name,
                    "title": title or "New chat",
                }
            )
            .execute()
        )
        return response.data[0]["id"]
    except Exception:
        logger.exception("Failed to create conversation for user_id=%s", user_id)
        return None


def rename_conversation(user_id: str, conversation_id: str, title: str) -> None:
    """Rename a conversation (e.g. auto-title from the first user message)."""
    client = get_admin_client()
    try:
        client.table(CONVERSATIONS_TABLE).update({"title": title}).eq(
            "id", conversation_id
        ).eq("user_id", user_id).execute()
    except Exception:
        logger.exception(
            "Failed to rename conversation_id=%s for user_id=%s", conversation_id, user_id
        )


def fetch_history(user_id: str, conversation_id: str) -> List[Dict[str, Any]]:
    """Load one conversation's turns, oldest first."""
    client = get_admin_client()
    try:
        response = (
            client.table(MESSAGES_TABLE)
            .select("role, text, created_at")
            .eq("user_id", user_id)
            .eq("conversation_id", conversation_id)
            .order("created_at", desc=False)
            .execute()
        )
        return [{"role": row["role"], "text": row["text"]} for row in response.data]
    except Exception:
        logger.exception(
            "Failed to fetch chat history for user_id=%s conversation_id=%s",
            user_id,
            conversation_id,
        )
        return []


def save_message(
    user_id: str, conversation_id: str, role: str, text: str
) -> Optional[str]:
    """Persist a single turn to a specific conversation.

    Returns None on success, or an error message string on failure — the
    caller decides whether/how to surface it (this module stays silent by
    design so a persistence hiccup never breaks the live chat).
    """
    client = get_admin_client()
    try:
        client.table(MESSAGES_TABLE).insert(
            {
                "user_id": user_id,
                "conversation_id": conversation_id,
                "role": role,
                "text": text,
            }
        ).execute()
        return None
    except Exception as e:
        logger.exception(
            "Failed to save message for user_id=%s conversation_id=%s",
            user_id,
            conversation_id,
        )
        return str(e)


def delete_conversation(user_id: str, conversation_id: str) -> None:
    """Permanently delete one conversation and its messages.

    This is the explicit, opt-in destructive action — distinct from
    starting a 'New chat', which now only creates a new conversation and
    never deletes anything.
    """
    client = get_admin_client()
    try:
        client.table(MESSAGES_TABLE).delete().eq("user_id", user_id).eq(
            "conversation_id", conversation_id
        ).execute()
        client.table(CONVERSATIONS_TABLE).delete().eq("user_id", user_id).eq(
            "id", conversation_id
        ).execute()
    except Exception:
        logger.exception(
            "Failed to delete conversation_id=%s for user_id=%s", conversation_id, user_id
        )