"""Add PostgreSQL full-text index for RAG keyword retrieval.

Revision ID: 0005_rag_full_text_search
Revises: 0004_chat_message_cursor
"""
from alembic import op

revision = "0005_rag_full_text_search"
down_revision = "0004_chat_message_cursor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts "
        "ON document_chunks USING gin (to_tsvector('simple', content))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_content_fts")
