"""Store clinician subtype separately from the staff role.

Revision ID: 0002_unify_staff_role
Revises: 0001_initial_schema
"""
from alembic import op

revision = "0002_unify_staff_role"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS staff_category varchar(30) NOT NULL DEFAULT 'MEDICAL_STAFF'")
    op.execute("UPDATE users SET role = 'STAFF', staff_category = 'DOCTOR' WHERE role = 'DOCTOR'")


def downgrade() -> None:
    op.execute("UPDATE users SET role = 'DOCTOR' WHERE staff_category = 'DOCTOR'")
    op.drop_column("users", "staff_category")
