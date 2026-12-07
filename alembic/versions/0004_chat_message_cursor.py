"""Index messages for stable cursor pagination.

Revision ID: 0004_chat_message_cursor
Revises: 0003_rag_lookup_indexes
"""
from alembic import op

revision = "0004_chat_message_cursor"
down_revision = "0003_rag_lookup_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_messages_conversation_created_id "
        "ON messages (conversation_id, created_at, id)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_messages_conversation_created_id")
