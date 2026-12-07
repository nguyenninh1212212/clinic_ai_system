"""Add indexes for knowledge-base and vector retrieval.

Revision ID: 0003_rag_lookup_indexes
Revises: 0002_unify_staff_role
"""
from alembic import op

revision = "0003_rag_lookup_indexes"
down_revision = "0002_unify_staff_role"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_documents_knowledge_base_created "
        "ON documents (knowledge_base_id, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
        "ON document_chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64) WHERE embedding IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")
    op.execute("DROP INDEX IF EXISTS ix_documents_knowledge_base_created")
