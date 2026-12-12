from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from uuid import UUID
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import KnowledgeBaseBulkDelete, KnowledgeBaseCreate, RagRequest
from app.db.models import Document, KnowledgeBase, User
from app.db.session import get_session
from app.modules.rag import deduplicate_sources, query_rag
from app.modules.documents import upload_document
from app.modules.authorization import can_manage_knowledge_base, get_authorized_document
from app.providers.ai import provider
from app.infrastructure.storage import storage
from app.infrastructure.cache import invalidate, invalidate_rag_corpus
import asyncio

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/query")
async def rag_query(body: RagRequest, user: User = Depends(current_user),
                    session: AsyncSession = Depends(get_session)):
    try:
        hits = await query_rag(session, user, body.query, body.top_k, body.patient_id, body.corpus,
                               body.document_type, body.date_from, body.date_to)
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    return {"success": True, "data": {"answer_context": hits, "sources": deduplicate_sources(hits)},
            "metadata": {"retrieval": "hybrid_vector_fts_rrf_reranked" if provider.can_embed
                         else "fts_keyword_reranked"}}


@router.post("/knowledge-bases", status_code=201)
async def create_knowledge_base(body: KnowledgeBaseCreate, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session)):
    is_admin = user.role in {"ADMIN", "SUPER_ADMIN"}
    if user.is_doctor:
        allowed = {"DOCTOR_INTERNAL"}
    elif is_admin:
        allowed = {"PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL", "STAFF_INTERNAL"}
    elif user.role in {"STAFF", "MANAGER"}:
        allowed = {"STAFF_INTERNAL"}
    else:
        raise HTTPException(403, "Knowledge-base creation is not enabled for this role")
    if body.visibility not in allowed:
        raise HTTPException(400, "Invalid or unauthorized knowledge-base visibility")
    name = body.name.strip()
    owner_id = None if is_admin and body.visibility in {"PUBLIC", "APPROVED", "HOSPITAL"} else user.id
    duplicate = select(KnowledgeBase).where(
        func.lower(KnowledgeBase.name) == name.lower(), KnowledgeBase.visibility == body.visibility)
    duplicate = duplicate.where(KnowledgeBase.owner_id.is_(None) if owner_id is None
                                else KnowledgeBase.owner_id == owner_id)
    existing = await session.scalar(duplicate)
    if existing:
        return {"success": True, "data": {"id": str(existing.id), "name": existing.name,
                "visibility": existing.visibility, "can_manage": True, "already_exists": True}, "metadata": {}}
    kb = KnowledgeBase(name=name, visibility=body.visibility, owner_id=owner_id)
    session.add(kb)
    await session.commit()
    await invalidate_rag_corpus()
    return {"success": True, "data": {"id": str(kb.id), "name": kb.name,
            "visibility": kb.visibility, "can_manage": True}, "metadata": {}}


@router.get("/knowledge-bases")
async def list_knowledge_bases(page: int = Query(default=1, ge=1), limit: int = Query(default=10, ge=1, le=100),
                               user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    if user.role == "PATIENT":
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL"]
    elif user.is_doctor:
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL"]
    elif user.role in {"STAFF", "MANAGER"}:
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL", "STAFF_INTERNAL"]
    else:
        allowed = ["PUBLIC", "APPROVED", "HOSPITAL", "DOCTOR_INTERNAL", "STAFF_INTERNAL"]
    stmt = select(KnowledgeBase).where(KnowledgeBase.visibility.in_(allowed))
    count_stmt = select(func.count(KnowledgeBase.id)).where(KnowledgeBase.visibility.in_(allowed))
    stmt = stmt.where((KnowledgeBase.owner_id.is_(None)) | (KnowledgeBase.owner_id == user.id))
    count_stmt = count_stmt.where((KnowledgeBase.owner_id.is_(None)) | (KnowledgeBase.owner_id == user.id))
    total = await session.scalar(count_stmt) or 0
    rows = (await session.scalars(stmt.order_by(KnowledgeBase.name, KnowledgeBase.id)
                                  .offset((page - 1) * limit).limit(limit))).all()
    return {"success": True, "data": [{"id": str(k.id), "name": k.name, "visibility": k.visibility,
            "can_manage": can_manage_knowledge_base(user, k)} for k in rows],
            "metadata": {"pagination": {"page": page, "limit": limit, "total": total,
                         "totalPages": (total + limit - 1) // limit}}}


@router.get("/knowledge-bases/{knowledge_base_id}/documents")
async def list_knowledge_documents(knowledge_base_id: UUID, user: User = Depends(current_user),
                                  session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or (kb.owner_id is not None and kb.owner_id != user.id):
        raise HTTPException(404, "Knowledge base not found")
    if user.role == "PATIENT" and kb.visibility not in {"PUBLIC", "APPROVED", "HOSPITAL"}:
        raise HTTPException(404, "Knowledge base not found")
    if kb.visibility == "DOCTOR_INTERNAL" and not (
        kb.owner_id == user.id and (user.is_doctor or user.role in {"ADMIN", "SUPER_ADMIN"})
    ):
        raise HTTPException(404, "Knowledge base not found")
    if kb.visibility == "STAFF_INTERNAL" and kb.owner_id != user.id:
        raise HTTPException(404, "Knowledge base not found")
    rows = (await session.execute(select(Document.id, Document.filename, Document.status,
                                        Document.document_type, Document.created_at)
                                  .where(Document.knowledge_base_id == kb.id)
                                  .order_by(Document.created_at.desc()).limit(200))).all()
    return {"success": True, "data": [{"id": str(document_id), "filename": filename,
            "status": status, "type": document_type, "created_at": created_at.isoformat()}
            for document_id, filename, status, document_type, created_at in rows], "metadata": {}}


@router.post("/knowledge-bases/{knowledge_base_id}/documents", status_code=202)
async def ingest_knowledge_document(knowledge_base_id: UUID, background_tasks: BackgroundTasks,
                                    file: UploadFile = File(...), user: User = Depends(current_user),
                                    session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or not can_manage_knowledge_base(user, kb):
        raise HTTPException(404, "Knowledge base not found")
    return await upload_document(background_tasks, file, knowledge_base_id=kb.id,
                                 user=user, session=session)


@router.delete("/knowledge-bases/{knowledge_base_id}/documents/{document_id}", status_code=204)
async def delete_knowledge_document(knowledge_base_id: UUID, document_id: UUID,
                                    user: User = Depends(current_user),
                                    session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or not can_manage_knowledge_base(user, kb):
        raise HTTPException(404, "Knowledge base not found")
    document = await session.scalar(select(Document).where(
        Document.id == document_id, Document.knowledge_base_id == kb.id))
    if not document:
        raise HTTPException(404, "Document not found in this knowledge base")
    if document.status == "PROCESSING":
        raise HTTPException(409, "Wait for document processing to finish before deleting it")
    try:
        await asyncio.to_thread(storage.delete, document.storage_path)
    except Exception as exc:
        raise HTTPException(503, "Could not delete the stored document; database record was kept") from exc
    await session.delete(document)
    await session.commit()
    await invalidate(f"ai:ocr:document:{document.id}")
    await invalidate_rag_corpus()


@router.delete("/knowledge-bases/bulk-delete")
async def delete_knowledge_bases(body: KnowledgeBaseBulkDelete, user: User = Depends(current_user),
                                 session: AsyncSession = Depends(get_session)):
    ids = list(dict.fromkeys(body.ids))
    stmt = select(KnowledgeBase).where(KnowledgeBase.id.in_(ids))
    if user.role in {"ADMIN", "SUPER_ADMIN"}:
        stmt = stmt.where(or_(KnowledgeBase.owner_id == user.id,
                              and_(KnowledgeBase.owner_id.is_(None),
                                   KnowledgeBase.visibility.in_(["PUBLIC", "APPROVED", "HOSPITAL"]))))
    else:
        stmt = stmt.where(KnowledgeBase.owner_id == user.id)
    rows = list((await session.scalars(stmt)).all())
    if len(rows) != len(ids):
        raise HTTPException(404, "One or more knowledge bases were not found or cannot be deleted")
    for kb in rows:
        await session.delete(kb)
    await session.commit()
    await invalidate_rag_corpus()
    return {"success": True, "data": {"deleted_ids": [str(kb.id) for kb in rows]}, "metadata": {}}


@router.delete("/knowledge-bases/{knowledge_base_id}", status_code=204)
async def delete_knowledge_base(knowledge_base_id: UUID, user: User = Depends(current_user),
                               session: AsyncSession = Depends(get_session)):
    kb = await session.get(KnowledgeBase, knowledge_base_id)
    if not kb or not can_manage_knowledge_base(user, kb):
        raise HTTPException(404, "Knowledge base not found")
    await session.delete(kb)
    await session.commit()
    await invalidate_rag_corpus()


@router.post("/documents/{document_id}/reindex")
async def reindex_document(document_id: UUID, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    from app.modules.rag import index_document
    document = await get_authorized_document(session, user, document_id)
    if not document.extracted_text:
        raise HTTPException(409, "Document has no extracted text to index")
    count = await index_document(session, document)
    return {"success": True, "data": {"chunks_indexed": count}, "metadata": {}}
