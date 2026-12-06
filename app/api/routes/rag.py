from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from uuid import UUID
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import KnowledgeBaseCreate, RagRequest
from app.db.models import KnowledgeBase, User
from app.db.session import get_session
from app.modules.rag import query_rag
from app.modules.documents import upload_document
from app.modules.authorization import get_authorized_document
from app.providers.ai import provider

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/query")
async def rag_query(body: RagRequest, user: User = Depends(current_user),
                    session: AsyncSession = Depends(get_session)):
    try:
        hits = await query_rag(session, user, body.query, body.top_k, body.patient_id)
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    return {"success": True, "data": {"answer_context": hits, "sources": [
        {"document_id": hit["document_id"], "filename": hit["filename"], "score": hit["score"],
         "verified": hit["verified"], "source_status": hit["source_status"]}
            for hit in hits]}, "metadata": {"retrieval": "hybrid_semantic_reranked" if provider.can_embed else "keyword"}}


@router.post("/knowledge-bases", status_code=201)
async def create_knowledge_base(body: KnowledgeBaseCreate, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session)):
    is_doctor = user.role == "STAFF" and user.staff_category == "DOCTOR"
    if not is_doctor and user.role != "ADMIN":
        raise HTTPException(403, "Only doctors and admins can create knowledge bases")
    allowed = {"PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL"}
    if body.visibility not in allowed or (is_doctor and body.visibility not in {"DOCTOR_INTERNAL"}):
        raise HTTPException(400, "Invalid or unauthorized knowledge-base visibility")
    kb = KnowledgeBase(name=body.name.strip(), visibility=body.visibility,
                       owner_id=None if body.visibility in {"PUBLIC", "APPROVED", "HOSPITAL"} else user.id)
    session.add(kb)
    await session.commit()
    return {"success": True, "data": {"id": str(kb.id), "name": kb.name, "visibility": kb.visibility}, "metadata": {}}


@router.get("/knowledge-bases")
async def list_knowledge_bases(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    if user.role == "PATIENT":
        allowed = ["PUBLIC", "APPROVED"]
    elif user.role == "STAFF" and user.staff_category == "DOCTOR":
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL"]
    else:
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL"]
    stmt = select(KnowledgeBase).where(KnowledgeBase.visibility.in_(allowed))
    if user.role != "ADMIN":
        stmt = stmt.where((KnowledgeBase.owner_id.is_(None)) | (KnowledgeBase.owner_id == user.id))
    rows = (await session.scalars(stmt.order_by(KnowledgeBase.name))).all()
    return {"success": True, "data": [{"id": str(k.id), "name": k.name, "visibility": k.visibility} for k in rows], "metadata": {}}


@router.post("/knowledge-bases/{knowledge_base_id}/documents", status_code=202)
async def ingest_knowledge_document(knowledge_base_id: UUID, background_tasks: BackgroundTasks,
                                    file: UploadFile = File(...), user: User = Depends(current_user),
                                    session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or (user.role != "ADMIN" and kb.owner_id != user.id):
        raise HTTPException(404, "Knowledge base not found")
    return await upload_document(background_tasks, file, knowledge_base_id=kb.id,
                                 user=user, session=session)


@router.delete("/knowledge-bases/{knowledge_base_id}", status_code=204)
async def delete_knowledge_base(knowledge_base_id: UUID, user: User = Depends(current_user),
                               session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or (user.role != "ADMIN" and kb.owner_id != user.id):
        raise HTTPException(404, "Knowledge base not found")
    await session.delete(kb)
    await session.commit()


@router.post("/documents/{document_id}/reindex")
async def reindex_document(document_id: UUID, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    from app.modules.rag import index_document
    document = await get_authorized_document(session, user, document_id)
    if not document.extracted_text:
        raise HTTPException(409, "Document has no extracted text to index")
    count = await index_document(session, document)
    return {"success": True, "data": {"chunks_indexed": count}, "metadata": {}}
