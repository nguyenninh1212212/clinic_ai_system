from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentShare, DoctorPatientRelationship, KnowledgeBase, User

ADMIN_ROLES = {"ADMIN", "SUPER_ADMIN"}
SHARED_KNOWLEDGE_VISIBILITIES = {"PUBLIC", "APPROVED", "HOSPITAL"}


def can_manage_knowledge_base(user: User, knowledge_base: KnowledgeBase) -> bool:
    if knowledge_base.owner_id == user.id:
        return True
    return (user.role in ADMIN_ROLES and knowledge_base.owner_id is None
            and knowledge_base.visibility in SHARED_KNOWLEDGE_VISIBILITIES)


async def can_access_document(session: AsyncSession, user: User, document: Document) -> bool:
    if document.owner_id == user.id:
        return True
    shared = await session.scalar(select(DocumentShare.id).where(
        DocumentShare.document_id == document.id, DocumentShare.user_id == user.id))
    if shared:
        return True
    if document.knowledge_base_id:
        kb = await session.get(KnowledgeBase, document.knowledge_base_id)
        if kb and ((user.role == "PATIENT" and kb.visibility in SHARED_KNOWLEDGE_VISIBILITIES and kb.owner_id is None) or
                   (user.is_doctor and kb.visibility in SHARED_KNOWLEDGE_VISIBILITIES and kb.owner_id is None) or
                   (user.role in {"STAFF", "MANAGER", "ADMIN", "SUPER_ADMIN"}
                    and kb.visibility in SHARED_KNOWLEDGE_VISIBILITIES and kb.owner_id is None) or
                   (user.is_doctor and kb.visibility == "DOCTOR_INTERNAL" and kb.owner_id == user.id) or
                   (user.role in {"STAFF", "MANAGER", "ADMIN", "SUPER_ADMIN"}
                    and kb.visibility == "STAFF_INTERNAL" and kb.owner_id == user.id)):
            return True
    if user.is_doctor and document.patient_id:
        return bool(await session.scalar(select(DoctorPatientRelationship.id).where(
            DoctorPatientRelationship.doctor_id == user.id,
            DoctorPatientRelationship.patient_id == document.patient_id,
            DoctorPatientRelationship.active.is_(True))))
    return False


async def get_authorized_document(session: AsyncSession, user: User, document_id: UUID) -> Document:
    document = await session.get(Document, document_id)
    if not document or not await can_access_document(session, user, document):
        raise HTTPException(404, "Document not found")
    return document


async def authorize_patient_context(session: AsyncSession, user: User, patient_id: UUID | None) -> UUID | None:
    if patient_id is None:
        return user.id if user.role == "PATIENT" else None
    if user.role == "PATIENT" and patient_id == user.id:
        return patient_id
    if user.is_doctor:
        allowed = await session.scalar(select(DoctorPatientRelationship.id).where(
            DoctorPatientRelationship.doctor_id == user.id,
            DoctorPatientRelationship.patient_id == patient_id,
            DoctorPatientRelationship.active.is_(True)))
        if allowed:
            return patient_id
    if user.role in ADMIN_ROLES:
        return patient_id
    raise HTTPException(403, "You are not authorized for this patient context")
