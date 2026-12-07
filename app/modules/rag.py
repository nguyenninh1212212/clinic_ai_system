import re
import asyncio
import structlog
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (Document, DocumentChunk, DocumentShare, DoctorPatientRelationship,
                           KnowledgeBase, OCRResult, OCRReview, User)
from app.providers.ai import provider
from app.modules.authorization import authorize_patient_context
from app.providers.reranker import reranker

logger = structlog.get_logger(__name__)


def split_chunks(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    step = max(1, size - overlap)
    return [text[i:i + size] for i in range(0, len(text), step)]


async def annotate_verification(session: AsyncSession, hits: list[dict]) -> list[dict]:
    document_ids = list(dict.fromkeys(UUID(hit["document_id"]) for hit in hits))
    if not document_ids:
        return hits

    latest_result = select(
        OCRResult.document_id.label("document_id"),
        OCRResult.id.label("result_id"),
        func.row_number().over(
            partition_by=OCRResult.document_id, order_by=OCRResult.created_at.desc()
        ).label("row_num"),
    ).where(OCRResult.document_id.in_(document_ids)).subquery()
    latest_review = select(
        OCRReview.ocr_result_id.label("result_id"),
        OCRReview.verified.label("verified"),
        func.row_number().over(
            partition_by=OCRReview.ocr_result_id, order_by=OCRReview.created_at.desc()
        ).label("row_num"),
    ).where(OCRReview.ocr_result_id.in_(
        select(latest_result.c.result_id).where(latest_result.c.row_num == 1)
    )).subquery()
    stmt = select(latest_result.c.document_id, latest_review.c.verified).outerjoin(
        latest_review,
        and_(latest_review.c.result_id == latest_result.c.result_id, latest_review.c.row_num == 1),
    ).where(latest_result.c.row_num == 1)
    verification = {document_id: bool(verified) if verified is not None else None
                    for document_id, verified in (await session.execute(stmt)).all()}
    for hit in hits:
        verified = verification.get(UUID(hit["document_id"]))
        hit["verified"] = verified
        hit["source_status"] = "doctor_reviewed" if verified else "unverified_extraction"
    return hits


async def index_document(session: AsyncSession, document: Document) -> int:
    if not document.extracted_text:
        return 0
    existing = list((await session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document.id))).all())
    for row in existing:
        await session.delete(row)
    chunks = split_chunks(document.extracted_text)
    vectors = []
    if provider.can_embed:
        try:
            vectors = await provider.embed(chunks)
        except Exception as exc:
            logger.warning("rag_document_embedding_unavailable", error_type=type(exc).__name__)
    for idx, content in enumerate(chunks):
        session.add(DocumentChunk(document_id=document.id, chunk_index=idx, content=content,
                                  embedding=vectors[idx] if idx < len(vectors) else None))
    await session.commit()
    return len(chunks)


async def query_rag(session: AsyncSession, user: User, query: str, top_k: int = 5,
                    patient_id: UUID | None = None) -> list[dict]:
    patient_id = await authorize_patient_context(session, user, patient_id)
    access_conditions = []
    if user.role == "PATIENT":
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.extend([Document.owner_id == user.id, Document.id.in_(shared_ids),
                                  KnowledgeBase.visibility.in_(["PUBLIC", "APPROVED"])])
    elif user.is_doctor:
        relationship_ids = select(DoctorPatientRelationship.patient_id).where(
            DoctorPatientRelationship.doctor_id == user.id, DoctorPatientRelationship.active.is_(True))
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.extend([or_(and_(KnowledgeBase.visibility.in_(["PUBLIC", "APPROVED", "HOSPITAL"]),
                                           KnowledgeBase.owner_id.is_(None)),
                                      and_(KnowledgeBase.visibility == "DOCTOR_INTERNAL",
                                           KnowledgeBase.owner_id == user.id)),
                                  Document.id.in_(shared_ids)])
        if patient_id:
            access_conditions.append(Document.patient_id == patient_id)
        else:
            access_conditions.append(Document.patient_id.in_(relationship_ids))
    elif user.role in {"STAFF", "MANAGER"}:
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.append(or_(and_(KnowledgeBase.visibility.in_(
            ["PUBLIC", "APPROVED", "HOSPITAL"]), KnowledgeBase.owner_id.is_(None)),
            Document.id.in_(shared_ids)))
    elif user.role == "ADMIN":
        access_conditions.append(Document.id.is_not(None))
    else:
        raise HTTPException(403, "RAG access is not enabled for this role")

    base = select(DocumentChunk.content, Document.id, Document.filename).join(
        Document, Document.id == DocumentChunk.document_id).outerjoin(
        KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id).where(
        Document.status == "READY", or_(*access_conditions))
    results = []
    if provider.can_embed:
        try:
            embeddings = await provider.embed([query])
        except Exception as exc:
            logger.warning("rag_query_embedding_unavailable", error_type=type(exc).__name__)
            embeddings = []
        if embeddings:
            vector = embeddings[0]
            distance = DocumentChunk.embedding.cosine_distance(vector).label("distance")
            stmt = select(DocumentChunk.content, Document.id, Document.filename, distance).join(
                Document, Document.id == DocumentChunk.document_id).outerjoin(
                    KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id).where(
                        Document.status == "READY", or_(*access_conditions),
                        DocumentChunk.embedding.is_not(None)).order_by(distance).limit(top_k * 5)
            rows = (await session.execute(stmt)).all()
            candidates = []
            for content, document_id, filename, distance_value in rows:
                semantic = max(0.0, 1.0 - float(distance_value))
                candidates.append({"text": content, "document_id": str(document_id),
                                   "filename": filename, "semantic_score": semantic})
            results = await asyncio.to_thread(reranker.rerank, query, candidates, top_k)
    if not results:
        rows = (await session.execute(base.limit(100))).all()
        terms = set(re.findall(r"[\w-]{3,}", query.lower()))
        ranked = []
        for content, document_id, filename in rows:
            haystack = content.lower()
            score = sum(term in haystack for term in terms) / max(1, len(terms))
            if score:
                ranked.append((score, content, document_id, filename))
        for score, content, document_id, filename in sorted(ranked, key=lambda row: row[0], reverse=True)[:top_k]:
            results.append({"text": content, "document_id": str(document_id),
                            "filename": filename, "score": round(score, 4)})
    return await annotate_verification(session, results)
