import asyncio
import time
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from app.api.deps import current_user
from app.core.config import get_settings
from app.db.models import (Document, DocumentProcessingJob, DocumentShare, DoctorPatientRelationship,
                           OCRResult, OCRReview, User)
from app.db.session import SessionFactory, get_session
from app.infrastructure.storage import storage
from app.infrastructure.cache import get_json, invalidate, invalidate_rag_corpus, set_json
from app.modules.authorization import can_manage_knowledge_base, get_authorized_document
from app.modules.rag import index_document
from app.providers.ocr import ocr_provider
from app.modules.job_queue import enqueue_document

router = APIRouter(prefix="/documents", tags=["documents"])
logger = structlog.get_logger(__name__)
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".docx"}


validate_signature = ocr_provider.validate_signature
classify_document = ocr_provider.classify_document
extract_fields = ocr_provider.extract_structured_data


async def process_document(document_id) -> None:
    started = time.monotonic()
    logger.info("document_processing_started", document_id=str(document_id))
    async with SessionFactory() as session:
        document = await session.get(Document, document_id)
        if not document:
            logger.warning("document_processing_record_missing", document_id=str(document_id))
            return
        await invalidate(f"ai:ocr:document:{document.id}")
        job = await session.scalar(select(DocumentProcessingJob).where(
            DocumentProcessingJob.document_id == document.id).order_by(DocumentProcessingJob.created_at.desc()))
        if job:
            job.status = "PROCESSING"
            await session.commit()
        try:
            logger.info("document_storage_download_started", document_id=str(document.id))
            local_path, temporary = await asyncio.to_thread(storage.ensure_local, document.storage_path)
            try:
                text, confidence = await asyncio.to_thread(ocr_provider.extract_text, local_path,
                                                           Path(document.filename).suffix.lower())
            finally:
                if temporary:
                    Path(local_path).unlink(missing_ok=True)
            logger.info("document_ocr_finished", document_id=str(document.id),
                        extracted_characters=len(text), confidence=confidence)
            kind = classify_document(text)
            document.extracted_text = text
            document.document_type = kind
            session.add(OCRResult(document_id=document.id, extracted_text=text,
                                  structured_data=extract_fields(text), confidence=confidence,
                                  document_type=kind))
            await session.flush()
            chunk_count = await index_document(session, document)
            document.status = "READY"
            if job:
                job.status = "COMPLETED"
            await session.commit()
            await invalidate(f"ai:ocr:document:{document.id}")
            logger.info("document_processing_completed", document_id=str(document.id),
                        chunk_count=chunk_count, duration_ms=round((time.monotonic() - started) * 1000))
        except Exception as exc:
            await session.rollback()
            document = await session.get(Document, document_id)
            job = await session.scalar(select(DocumentProcessingJob).where(
                DocumentProcessingJob.document_id == document_id).order_by(
                    DocumentProcessingJob.created_at.desc()))
            if not document:
                logger.exception("document_processing_failed_record_missing", document_id=str(document_id),
                                 error_type=type(exc).__name__)
                return
            document.status = "FAILED"
            if job:
                job.status = "FAILED"
                job.error_code = type(exc).__name__
            session.add(OCRResult(document_id=document.id, extracted_text="",
                                  structured_data={"error": type(exc).__name__, "requires_human_review": True},
                                  confidence=0.0, document_type="UNKNOWN"))
            await session.commit()
            await invalidate(f"ai:ocr:document:{document.id}")
            logger.exception("document_processing_failed", document_id=str(document.id),
                             error_type=type(exc).__name__,
                             duration_ms=round((time.monotonic() - started) * 1000))


@router.post("/upload", status_code=202)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                          patient_id: UUID | None = None, knowledge_base_id: UUID | None = None,
                          user: User = Depends(current_user),
                          session: AsyncSession = Depends(get_session)):
    if user.role not in {"PATIENT", "STAFF", "MANAGER", "ADMIN", "SUPER_ADMIN"}:
        raise HTTPException(403, "Document uploads are not enabled for this role")
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, "Allowed files: PDF, PNG, JPEG, DOCX")
    contents = await file.read(settings.max_upload_bytes + 1)
    if not contents or len(contents) > settings.max_upload_bytes:
        raise HTTPException(413, "File is empty or exceeds the upload limit")
    if not validate_signature(contents, suffix):
        raise HTTPException(415, "File content does not match its extension")
    scoped_patient = None
    if patient_id:
        from app.modules.authorization import authorize_patient_context
        scoped_patient = await authorize_patient_context(session, user, patient_id)
    elif user.role == "PATIENT":
        scoped_patient = user.id
    kb_id = None
    if knowledge_base_id:
        from app.db.models import KnowledgeBase
        kb = await session.get(KnowledgeBase, knowledge_base_id)
        if not kb or not can_manage_knowledge_base(user, kb):
            raise HTTPException(403, "Only the knowledge-base owner can add documents")
        if user.role == "PATIENT" and kb.visibility not in {"PUBLIC", "APPROVED"}:
            raise HTTPException(403, "Patients can only add documents to approved bases")
        kb_id = kb.id
    document_id = uuid.uuid4()
    mime = file.content_type or "application/octet-stream"
    storage_path = await asyncio.to_thread(storage.save, f"{document_id}{suffix}", contents, mime)
    document = Document(id=document_id, owner_id=user.id, patient_id=scoped_patient, knowledge_base_id=kb_id,
                        filename=Path(file.filename or "upload").name[:255], content_type=mime,
                        storage_path=storage_path, status="PROCESSING")
    session.add(document)
    job = DocumentProcessingJob(document_id=document.id, status="QUEUED")
    session.add(job)
    await session.commit()
    await invalidate(f"ai:ocr:document:{document.id}")
    if get_settings().rabbitmq_url:
        try:
            await enqueue_document(document.id)
        except Exception as exc:
            job.status = "FAILED"
            job.error_code = "QUEUE_UNAVAILABLE"
            document.status = "FAILED"
            await session.commit()
            raise HTTPException(503, "Document processing queue is unavailable; upload again later") from exc
    else:
        background_tasks.add_task(process_document, document.id)
    return {"success": True, "data": {"id": str(document.id), "status": document.status}, "metadata": {}}


@router.get("")
async def list_documents(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    from sqlalchemy import or_
    shared = select(DocumentShare.document_id).where(DocumentShare.user_id == user.id)
    patient_ids = select(DoctorPatientRelationship.patient_id).where(
        DoctorPatientRelationship.doctor_id == user.id, DoctorPatientRelationship.active.is_(True))
    statement = select(Document).where(or_(Document.owner_id == user.id, Document.id.in_(shared),
                                           Document.patient_id.in_(patient_ids)))
    if user.role == "ADMIN":
        statement = select(Document)
    docs = (await session.scalars(statement.order_by(Document.created_at.desc()).limit(200))).all()
    return {"success": True, "data": [{"id": str(d.id), "filename": d.filename, "status": d.status,
             "type": d.document_type, "created_at": d.created_at.isoformat()} for d in docs], "metadata": {}}


@router.get("/{document_id}")
async def get_document(document_id: UUID, user: User = Depends(current_user),
                       session: AsyncSession = Depends(get_session)):
    doc = await get_authorized_document(session, user, document_id)
    return {"success": True, "data": {"id": str(doc.id), "filename": doc.filename, "status": doc.status,
            "type": doc.document_type, "text": doc.extracted_text}, "metadata": {}}


@router.get("/{document_id}/content")
async def document_content(document_id: UUID, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    from starlette.background import BackgroundTask
    doc = await get_authorized_document(session, user, document_id)
    local_path, temporary = await asyncio.to_thread(storage.ensure_local, doc.storage_path)
    background = BackgroundTask(Path(local_path).unlink, missing_ok=True) if temporary else None
    return FileResponse(local_path, media_type=doc.content_type, filename=doc.filename,
                        content_disposition_type="inline", background=background)


@router.get("/{document_id}/processing-status")
async def processing_status(document_id: UUID, user: User = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    doc = await get_authorized_document(session, user, document_id)
    job = await session.scalar(select(DocumentProcessingJob).where(DocumentProcessingJob.document_id == doc.id)
                               .order_by(DocumentProcessingJob.created_at.desc()))
    return {"success": True, "data": {"status": doc.status, "job_status": job.status if job else None,
            "error_code": job.error_code if job else None, "document_type": doc.document_type}, "metadata": {}}


@router.post("/{document_id}/retry", status_code=202)
async def retry_processing(document_id: UUID, background_tasks: BackgroundTasks,
                           user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    doc = await get_authorized_document(session, user, document_id)
    if doc.status != "FAILED":
        raise HTTPException(409, "Only failed documents can be retried")
    doc.status = "PROCESSING"
    job = DocumentProcessingJob(document_id=doc.id, status="QUEUED")
    session.add(job)
    await session.commit()
    await invalidate(f"ai:ocr:document:{doc.id}")
    if get_settings().rabbitmq_url:
        try:
            await enqueue_document(doc.id)
        except Exception as exc:
            doc.status = "FAILED"
            job.status = "FAILED"
            job.error_code = "QUEUE_UNAVAILABLE"
            await session.commit()
            raise HTTPException(503, "Document processing queue is unavailable") from exc
    else:
        background_tasks.add_task(process_document, doc.id)
    return {"success": True, "data": {"status": "PROCESSING"}, "metadata": {}}


async def fetch_ocr_result(document_id: UUID, user: User, session: AsyncSession) -> dict:
    doc = await get_authorized_document(session, user, document_id)
    cache_key = f"ai:ocr:document:{doc.id}"
    cached = await get_json(cache_key)
    if isinstance(cached, dict):
        return {"success": True, "data": cached, "metadata": {"cache": "hit"}}
    result = await session.scalar(select(OCRResult).where(OCRResult.document_id == doc.id).order_by(OCRResult.created_at.desc()))
    if not result:
        raise HTTPException(202, "OCR result is still processing")
    reviews = (await session.scalars(select(OCRReview).where(OCRReview.ocr_result_id == result.id)
                                     .order_by(OCRReview.created_at.desc()))).all()
    latest = reviews[0] if reviews else None
    response = {"text": result.extracted_text,
            "fields": latest.corrected_data if latest else result.structured_data,
            "confidence": result.confidence, "document_type": result.document_type,
            "verified": bool(latest and latest.verified), "review_required": not bool(latest and latest.verified)}
    await set_json(cache_key, response, 30)
    return {"success": True, "data": response, "metadata": {"cache": "miss"}}


@router.get("/{document_id}/ocr-result")
async def ocr_result(document_id: UUID, user: User = Depends(current_user),
                     session: AsyncSession = Depends(get_session)):
    return await fetch_ocr_result(document_id, user, session)


@router.post("/{document_id}/ocr-result/review")
async def review_ocr(document_id: UUID, body: dict, user: User = Depends(current_user),
                     session: AsyncSession = Depends(get_session)):
    if not user.is_doctor and user.role != "ADMIN":
        raise HTTPException(403, "Only a doctor or admin can verify OCR extraction")
    doc = await get_authorized_document(session, user, document_id)
    result = await session.scalar(select(OCRResult).where(OCRResult.document_id == doc.id)
                                  .order_by(OCRResult.created_at.desc()))
    if not result:
        raise HTTPException(404, "OCR result not found")
    corrected = body.get("fields", result.structured_data)
    verified = bool(body.get("verified", True))
    if not isinstance(corrected, dict):
        raise HTTPException(422, "fields must be an object")
    corrected_text = body.get("text")
    if corrected_text is not None:
        if not isinstance(corrected_text, str) or len(corrected_text) > 100_000:
            raise HTTPException(422, "text must be a string up to 100000 characters")
        result.extracted_text = corrected_text
        result.structured_data = extract_fields(corrected_text)
        doc.extracted_text = corrected_text
        from app.modules.rag import index_document
        await index_document(session, doc)
    session.add(OCRReview(ocr_result_id=result.id, reviewer_id=user.id,
                          corrected_data=corrected, verified=verified))
    await session.commit()
    await invalidate(f"ai:ocr:document:{doc.id}")
    await invalidate_rag_corpus()
    return {"success": True, "data": {"verified": verified, "reviewed_by": str(user.id)}, "metadata": {}}


@router.get("/{document_id}/download")
async def download_document(document_id: UUID, user: User = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    doc = await get_authorized_document(session, user, document_id)
    try:
        content = await asyncio.to_thread(storage.read, doc.storage_path)
    except Exception:
        raise HTTPException(404, "Stored file not found")
    safe_filename = Path(doc.filename).name.replace('"', "")
    return Response(content=content, media_type=doc.content_type,
                    headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{safe_filename}"'})


@router.post("/{document_id}/share/{target_user_id}")
async def share_document(document_id: UUID, target_user_id: UUID, user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    target = await session.get(User, target_user_id)
    if not doc or doc.owner_id != user.id or not target:
        raise HTTPException(404, "Document or target user not found")
    if user.role == "PATIENT" and not target.is_doctor:
        raise HTTPException(403, "Patients can share records with their care-team doctors")
    if user.is_doctor and (target.role != "PATIENT" or doc.patient_id != target.id):
        raise HTTPException(403, "Doctors may share a patient document only with that patient")
    if user.role == "PATIENT" or user.is_doctor:
        doctor_id = target.id if user.role == "PATIENT" else user.id
        patient_id = user.id if user.role == "PATIENT" else target.id
        allowed = await session.scalar(select(DoctorPatientRelationship.id).where(
            DoctorPatientRelationship.doctor_id == doctor_id, DoctorPatientRelationship.patient_id == patient_id,
            DoctorPatientRelationship.active.is_(True)))
        if not allowed:
            raise HTTPException(403, "Document sharing requires an active doctor-patient relationship")
    exists = await session.scalar(select(DocumentShare.id).where(DocumentShare.document_id == doc.id,
                                                                  DocumentShare.user_id == target.id))
    if not exists:
        session.add(DocumentShare(document_id=doc.id, user_id=target.id))
        await session.commit()
    return {"success": True, "data": {"shared": True}, "metadata": {}}


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID, user: User = Depends(current_user),
                          session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    if not doc or (doc.owner_id != user.id and user.role != "ADMIN"):
        raise HTTPException(404, "Document not found")
    await asyncio.to_thread(storage.delete, doc.storage_path)
    await session.delete(doc)
    await session.commit()
    await invalidate(f"ai:ocr:document:{doc.id}")
    await invalidate_rag_corpus()
