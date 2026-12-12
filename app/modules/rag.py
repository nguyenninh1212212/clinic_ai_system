import re
import asyncio
import hashlib
import json
import time
import structlog
from datetime import datetime
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import and_, func, literal_column, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (Document, DocumentChunk, DocumentShare, DoctorPatientRelationship,
                           KnowledgeBase, OCRResult, OCRReview, User)
from app.providers.ai import provider
from app.modules.authorization import authorize_patient_context
from app.providers.reranker import reranker
from app.infrastructure.cache import get_json, invalidate_rag_corpus, rag_corpus_version, set_json

logger = structlog.get_logger(__name__)
RRF_K = 60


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
        logger.warning("rag_document_has_no_extracted_text", document_id=str(document.id))
        return 0
    existing = list((await session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document.id))).all())
    for row in existing:
        await session.delete(row)
    chunks = split_chunks(document.extracted_text)
    vectors = []
    embedding_started = time.monotonic()
    if provider.can_embed:
        try:
            vectors = await provider.embed(chunks)
        except Exception as exc:
            logger.warning("rag_document_embedding_unavailable", document_id=str(document.id),
                           chunk_count=len(chunks), error_type=type(exc).__name__)
    else:
        logger.warning("rag_document_embedding_not_configured", document_id=str(document.id),
                       chunk_count=len(chunks))
    embedded_count = min(len(vectors), len(chunks))
    logger.info("rag_document_embedding_finished", document_id=str(document.id),
                chunk_count=len(chunks), embedded_chunks=embedded_count,
                duration_ms=round((time.monotonic() - embedding_started) * 1000))
    for idx, content in enumerate(chunks):
        session.add(DocumentChunk(document_id=document.id, chunk_index=idx, content=content,
                                  embedding=vectors[idx] if idx < len(vectors) else None))
    await session.commit()
    await invalidate_rag_corpus()
    return len(chunks)


def reciprocal_rank_fusion(*ranked_lists: list[dict], top_k: int,
                           rrf_k: int = RRF_K) -> list[dict]:
    """Fuse ranked retrieval results while retaining their source metadata."""
    fused: dict[tuple[str, str], dict] = {}
    for results in ranked_lists:
        seen: set[tuple[str, str]] = set()
        for rank, hit in enumerate(results, start=1):
            key = (str(hit.get("document_id", "")), str(hit.get("text", "")))
            if key in seen:
                continue
            seen.add(key)
            item = fused.setdefault(key, {**hit, "rrf_score": 0.0})
            item["rrf_score"] += 1.0 / (rrf_k + rank)
            for field in ("semantic_score", "keyword_score"):
                if field in hit:
                    item[field] = hit[field]
    return sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)[:top_k]


async def query_rag(session: AsyncSession, user: User, query: str, top_k: int = 5,
                    patient_id: UUID | None = None, corpus: str = "all",
                    document_type: str | None = None, date_from: datetime | None = None,
                    date_to: datetime | None = None) -> list[dict]:
    if corpus not in {"all", "medical_knowledge", "patient_records"}:
        raise HTTPException(422, "Unsupported RAG corpus")
    if corpus == "patient_records" and patient_id is None:
        raise HTTPException(422, "patient_id is required for patient-record retrieval")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "date_from must be earlier than or equal to date_to")
    patient_id = await authorize_patient_context(session, user, patient_id)
    access_conditions = []
    if user.role == "PATIENT":
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.extend([Document.owner_id == user.id, Document.id.in_(shared_ids),
                                  and_(KnowledgeBase.visibility.in_(
                                      ["PUBLIC", "APPROVED", "HOSPITAL"]),
                                      KnowledgeBase.owner_id.is_(None))])
    elif user.is_doctor:
        relationship_ids = select(DoctorPatientRelationship.patient_id).where(
            DoctorPatientRelationship.doctor_id == user.id, DoctorPatientRelationship.active.is_(True))
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.extend([or_(and_(KnowledgeBase.visibility.in_(["PUBLIC", "APPROVED", "HOSPITAL"]),
                                           KnowledgeBase.owner_id.is_(None)),
                                      and_(KnowledgeBase.visibility == "DOCTOR_INTERNAL",
                                           KnowledgeBase.owner_id == user.id)),
                                  Document.id.in_(shared_ids),
                                  and_(Document.owner_id == user.id, Document.patient_id.is_(None))])
        if patient_id:
            access_conditions.append(Document.patient_id == patient_id)
        else:
            access_conditions.append(Document.patient_id.in_(relationship_ids))
    elif user.role in {"STAFF", "MANAGER", "ADMIN", "SUPER_ADMIN"}:
        shared_ids = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
        access_conditions.append(or_(
            and_(KnowledgeBase.visibility.in_(
                ["PUBLIC", "APPROVED", "HOSPITAL"]), KnowledgeBase.owner_id.is_(None)),
            and_(KnowledgeBase.visibility == "STAFF_INTERNAL", KnowledgeBase.owner_id == user.id),
            and_(KnowledgeBase.visibility == "DOCTOR_INTERNAL", KnowledgeBase.owner_id == user.id),
            and_(Document.owner_id == user.id, Document.patient_id.is_(None)),
            Document.id.in_(shared_ids),
            *([Document.patient_id == patient_id]
              if user.role in {"ADMIN", "SUPER_ADMIN"} and corpus == "patient_records" and patient_id
              else []),
        ))
    else:
        raise HTTPException(403, "RAG access is not enabled for this role")

    if corpus == "medical_knowledge":
        access_conditions.extend([Document.knowledge_base_id.is_not(None), Document.patient_id.is_(None)])
    elif corpus == "patient_records":
        access_conditions.append(Document.patient_id == patient_id)
    if document_type:
        access_conditions.append(func.lower(Document.document_type) == document_type.strip().lower())
    if date_from:
        access_conditions.append(Document.created_at >= date_from)
    if date_to:
        access_conditions.append(Document.created_at <= date_to)

    normalized_query = re.sub(r"\s+", " ", query).strip().casefold()
    query_hash = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
    version = await rag_corpus_version()
    cache_key = "ai:rag:query:" + hashlib.sha256(json.dumps([
        str(user.id), user.role, user.staff_category, str(patient_id) if patient_id else None,
        query_hash, top_k, corpus, document_type.strip().lower() if document_type else None,
        date_from.isoformat() if date_from else None, date_to.isoformat() if date_to else None, version,
    ], separators=(",", ":")).encode("utf-8")).hexdigest()
    cached_hits = await get_json(cache_key)
    if isinstance(cached_hits, list):
        cached_ids = list(dict.fromkeys(
            UUID(hit["document_id"]) for hit in cached_hits
            if isinstance(hit, dict) and isinstance(hit.get("document_id"), str)
        ))
        if not cached_ids:
            return []
        visible_ids = set((await session.scalars(
            select(Document.id).outerjoin(KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id)
            .where(Document.id.in_(cached_ids), Document.status == "READY", or_(*access_conditions))
        )).all())
        return [hit for hit in cached_hits if UUID(hit["document_id"]) in visible_ids]

    semantic_results = []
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
            semantic_results = candidates

    # PostgreSQL FTS handles exact medical terms independently of embedding availability.
    # The expression index is created by migration 0005.
    search_vector = func.to_tsvector(literal_column("'simple'"), DocumentChunk.content)
    search_query = func.plainto_tsquery(literal_column("'simple'"), query)
    keyword_rank = func.ts_rank_cd(search_vector, search_query).label("keyword_score")
    keyword_stmt = select(DocumentChunk.content, Document.id, Document.filename, keyword_rank).join(
        Document, Document.id == DocumentChunk.document_id).outerjoin(
        KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id).where(
            Document.status == "READY", or_(*access_conditions), search_vector.op("@@")(search_query)
        ).order_by(keyword_rank.desc()).limit(top_k * 5)
    keyword_rows = (await session.execute(keyword_stmt)).all()
    keyword_results = [{"text": content, "document_id": str(document_id), "filename": filename,
                        "keyword_score": float(score)}
                       for content, document_id, filename, score in keyword_rows]

    fused = reciprocal_rank_fusion(semantic_results, keyword_results, top_k=top_k * 5)
    results = await asyncio.to_thread(reranker.rerank, query, fused, top_k) if fused else []
    for hit in results:
        hit["source_corpus"] = corpus
    results = await annotate_verification(session, results)
    await set_json(cache_key, results, 30)
    return results


def deduplicate_sources(hits: list[dict]) -> list[dict]:
    """Collapse multiple retrieved chunks from the same source document."""
    sources: dict[str, dict] = {}
    for hit in hits:
        document_id = hit.get("document_id")
        filename = str(hit.get("filename") or "").strip()
        identity = f"document:{document_id}" if document_id else f"filename:{filename.casefold()}"
        if identity in sources:
            current = sources[identity]
            score = hit.get("score", hit.get("semantic_score"))
            current_score = current.get("score")
            if isinstance(score, (int, float)) and (not isinstance(current_score, (int, float)) or score > current_score):
                current["score"] = score
            if hit.get("source_status") == "unverified_extraction":
                current["verified"] = None
                current["source_status"] = "unverified_extraction"
            continue
        sources[identity] = {
            "document_id": document_id,
            "filename": filename,
            "score": hit.get("score", hit.get("semantic_score")),
            "verified": hit.get("verified"),
            "source_status": hit.get("source_status"),
        }
    return list(sources.values())
