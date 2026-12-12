import json
import secrets
import httpx
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import ChatRequest, EmrDraftRequest
from app.core.config import get_settings
from app.db.models import Conversation, Message, User
from app.db.session import get_session
from app.modules.chat import format_retrieval_answer, is_clinic_information_request, is_simple_retrieval_request, prepare_chat, prevent_unverified_booking_claim, sources_for, verified_system_answer
from app.modules.triage import classify_patient_message
from app.providers.ai import provider
from app.agents.checkpoint import workflow_thread_id

router = APIRouter(tags=["chat"])
logger = structlog.get_logger(__name__)


@router.post("/audio/transcribe")
async def transcribe_audio(file: UploadFile = File(...), user: User = Depends(current_user)):
    if not user.can_process_audio:
        raise HTTPException(403, "Account is not allowed to process audio")
    if file.content_type not in {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}:
        raise HTTPException(415, "Audio must be WAV format")
    try:
        audio = await file.read(25 * 1024 * 1024 + 1)
        if not audio or len(audio) > 25 * 1024 * 1024:
            raise HTTPException(413, "Audio file must be 25 MB or smaller")
        text, model = await provider.transcribe(audio, file.filename or "recording.wav", "vi")
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(503, str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("audio_transcription_failed", error_type=type(exc).__name__)
        raise HTTPException(502, "Không thể phiên âm audio bằng model đã cấu hình")
    return {"success": True, "data": {"text": text, "model": model, "language": "vi"}, "metadata": {}}


@router.post("/audio/translate")
async def translate_audio(file: UploadFile = File(...), source_language: str = Form(default="vi"), target_language: str = Form(default="en"),
                         user: User = Depends(current_user)):
    if not user.can_process_clinical_audio:
        raise HTTPException(403, "Only doctors and clinic administrators can process clinical audio")
    if file.content_type not in {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}:
        raise HTTPException(415, "Audio must be WAV format")
    if source_language not in {"vi", "en"} or target_language not in {"vi", "en"} or source_language == target_language:
        raise HTTPException(422, "Audio translation requires source and target languages vi/en to be different")
    try:
        audio = await file.read(25 * 1024 * 1024 + 1)
        if not audio or len(audio) > 25 * 1024 * 1024:
            raise HTTPException(413, "Audio file must be 25 MB or smaller")
        text, model = await provider.translate_audio(audio, file.filename or "recording.wav", source_language, target_language)
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(503, str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("audio_translation_failed", error_type=type(exc).__name__)
        raise HTTPException(502, "Không thể dịch audio bằng model đã cấu hình")
    return {"success": True, "data": {"text": text, "model": model, "target_language": target_language}, "metadata": {}}


@router.post("/emr/draft")
async def draft_emr(body: EmrDraftRequest, user: User = Depends(current_user)):
    if not user.is_doctor:
        raise HTTPException(403, "Only clinic staff can create EMR drafts")
    system = ("Bạn là trợ lý nhập liệu bệnh án cho bác sĩ. Trả lời duy nhất JSON hợp lệ với các khóa: "
              "chief_complaint, history_of_present_illness, medical_history_summary, examination, "
              "assessment, plan, diagnosis, missing_information. Viết tiếng Việt. Chỉ tổ chức lại "
              "thông tin đã cung cấp; không bịa triệu chứng, dấu hiệu, chẩn đoán, thuốc hoặc kế hoạch. "
              "Thông tin thiếu để chuỗi rỗng hoặc mảng rỗng. Phân biệt tiền sử được ghi nhận với ghi chú "
              "buổi khám. Đây là bản nháp cần bác sĩ xác minh trước khi đưa vào hồ sơ chính thức.")
    user_content = f"GHI CHÚ KHÁM / LỜI ĐỌC:\n{body.notes}\n\nTIỀN SỬ BỆNH ĐÃ CUNG CẤP:\n{body.medical_history or 'Không cung cấp'}"
    try:
        content, model = await provider.generate([{"role": "system", "content": system}, {"role": "user", "content": user_content}])
        parsed = json.loads(content)
        required = {"chief_complaint", "history_of_present_illness", "medical_history_summary", "examination", "assessment", "plan", "diagnosis", "missing_information"}
        if not isinstance(parsed, dict) or not required.issubset(parsed):
            raise ValueError("Invalid EMR draft shape")
    except (PermissionError, RuntimeError) as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        logger.warning("emr_draft_failed", error_type=type(exc).__name__)
        raise HTTPException(502, "Không thể tạo bản nháp EMR hợp lệ")
    return {"success": True, "data": {"draft": parsed, "model": model,
            "review_required": True, "saved": False}}


def verify_authorized_context(body: ChatRequest, service_token: str | None) -> None:
    if not body.authorized_context:
        return
    configured = get_settings().user_sync_secret
    expected = configured.get_secret_value().strip() if configured else ""
    if not expected or not secrets.compare_digest(service_token or "", expected):
        raise HTTPException(403, "Verified record context must come from the clinic backend")


def workflow_progress_reporter(job_id: str | None, token: str | None):
    settings = get_settings()
    configured_secret = settings.user_sync_secret.get_secret_value().strip() if settings.user_sync_secret else ""
    callback_url = settings.workflow_progress_callback_url.strip()
    if not job_id or not callback_url or not configured_secret or not secrets.compare_digest(token or "", configured_secret):
        return None

    async def report(stage: str, label: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                await client.post(callback_url, headers={"X-Workflow-Progress-Token": configured_secret},
                                  json={"job_id": job_id, "stage": stage, "label": label})
        except Exception as exc:
            logger.debug("workflow_progress_callback_unavailable", error_type=type(exc).__name__)
    return report


async def chat_service(body: ChatRequest, user: User, session: AsyncSession,
                       service_token: str | None = None, progress_callback=None) -> dict:
    try:
        verify_authorized_context(body, service_token)
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag,
                                                              body.document_ids, body.authorized_context, progress_callback)
        system_answer = verified_system_answer(body.authorized_context) if user.role == "PATIENT" else None
        llm_used = not system_answer and (user.role == "PATIENT" or (body.use_llm and (not body.use_rag or bool(body.document_ids) or
                                     not is_simple_retrieval_request(body.message)))
        )
        agents = None
        if system_answer:
            answer, model, triage = system_answer, "clinic-backend", None
        elif llm_used:
            if progress_callback:
                await progress_callback("generation", "Đang soạn tin nhắn…")
            if user.role == "STAFF":
                from app.agents.staff_collaboration import run_staff_collaboration
                if progress_callback:
                    await progress_callback("agents", "Đang điều phối các tác tử chuyên môn")
                result = await run_staff_collaboration(
                    question=body.message,
                    messages=messages,
                    provider_name=body.provider,
                    thinking_mode=body.thinking_mode,
                    is_doctor=user.is_doctor,
                    progress_callback=progress_callback,
                )
                answer = result["final_answer"]
                model = f"{result['specialist_model']} + {result['reviewer_model']}"
                agents = result["agents"]
            else:
                answer, model = await provider.generate(messages, body.provider, body.thinking_mode)
            triage = await classify_patient_message(body.message, body.available_specialties, body.provider) if user.role == "PATIENT" and not is_clinic_information_request(body.message) else None
        else:
            answer, model, triage = format_retrieval_answer(hits), "retrieval-only", None
        if progress_callback:
            await progress_callback("saving", "Đang lưu câu trả lời và nguồn tham khảo")
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("chat_provider_failed", error_type=type(exc).__name__, provider=body.provider or get_settings().default_model_provider)
        detail = f"AI provider request failed ({type(exc).__name__}): {str(exc)[:500]}" if get_settings().environment == "development" else "AI provider request failed"
        raise HTTPException(502, detail)
    if user.role == "PATIENT":
        answer = prevent_unverified_booking_claim(answer)
    session.add(Message(conversation_id=conversation_id, role="assistant", content=answer,
                        metadata_json={"model": model, "sources": sources_for(hits), "triage": triage,
                                       "ai_generated": llm_used, "llm_used": llm_used,
                                       **({"agents": agents} if agents else {})}))
    await session.commit()
    return {"success": True, "data": {"conversation_id": str(conversation_id), "answer": answer,
            "disclaimer": "AI-generated information; not a diagnosis or substitute for professional care.",
            "triage": triage, "llm_used": llm_used},
            "metadata": {"model": model, "sources": sources_for(hits), "triage": triage, "llm_used": llm_used,
                         **({"agents": agents} if agents else {})}}


@router.post("/chat")
async def chat(body: ChatRequest, request: Request, user: User = Depends(current_user),
               session: AsyncSession = Depends(get_session),
               service_token: str | None = Header(default=None, alias="X-Service-Token"),
               workflow_job_id: str | None = Header(default=None, alias="X-Workflow-Job-Id"),
               workflow_progress_token: str | None = Header(default=None, alias="X-Workflow-Progress-Token")):
    from app.agents.workflow import execute_workflow

    return await execute_workflow(
        task="CHAT", message=body.message,
        conversation_id=str(body.conversation_id) if body.conversation_id else None,
        patient_id=str(body.patient_id) if body.patient_id else None,
        document_id=None, provider_name=body.provider, user=user, session=session,
        checkpointer=getattr(request.app.state, "workflow_checkpointer", None),
        chat_options={
            "use_rag": body.use_rag, "use_llm": body.use_llm,
            "thinking_mode": body.thinking_mode,
            "available_specialties": body.available_specialties,
            "document_ids": [str(item) for item in body.document_ids],
            "authorized_context": body.authorized_context,
        },
        service_token=service_token,
        progress_callback=workflow_progress_reporter(workflow_job_id, workflow_progress_token),
    )


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, user: User = Depends(current_user), session: AsyncSession = Depends(get_session),
                      service_token: str | None = Header(default=None, alias="X-Service-Token")):
    try:
        verify_authorized_context(body, service_token)
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag,
                                                              body.document_ids, body.authorized_context)
        system_answer = verified_system_answer(body.authorized_context) if user.role == "PATIENT" else None
        llm_used = not system_answer and (user.role == "PATIENT" or (body.use_llm and (not body.use_rag or bool(body.document_ids) or
                                     not is_simple_retrieval_request(body.message)))
        )
        triage = await classify_patient_message(body.message, body.available_specialties, body.provider) if llm_used and user.role == "PATIENT" and not is_clinic_information_request(body.message) else None
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    from app.agents.workflow import create_streaming_chat_workflow
    workflow = create_streaming_chat_workflow(
        user=user, messages=messages, conversation_id=conversation_id, body=body,
        hits=hits, system_answer=system_answer, llm_used=llm_used, triage=triage,
        checkpointer=getattr(request.app.state, "workflow_checkpointer", None),
    )

    async def event_stream():
        thread_id = workflow_thread_id(user.id, conversation_id)
        async for event in workflow.astream(
            {"task": "CHAT", "user_role": user.role},
            config={"recursion_limit": 4, "configurable": {"thread_id": thread_id}},
            stream_mode="custom", durability="exit",
        ):
            event_type = event.get("type")
            if event_type == "token":
                yield f"data: {json.dumps({'token': event['token']}, ensure_ascii=False)}\n\n"
            elif event_type == "error":
                yield f"event: error\ndata: {json.dumps({'code': event['code']})}\n\n"
            elif event_type == "done":
                details = {key: value for key, value in event.items() if key != "type"}
                yield f"event: done\ndata: {json.dumps(details, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/conversations")
async def conversations(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    rows = (await session.scalars(select(Conversation).where(Conversation.owner_id == user.id)
                                  .order_by(Conversation.updated_at.desc()).limit(100))).all()
    return {"success": True, "data": [{"id": str(c.id), "title": c.title,
            "created_at": c.created_at.isoformat()} for c in rows], "metadata": {}}


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: UUID, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    return {"success": True, "data": {"id": str(conversation.id), "title": conversation.title,
            "patient_context": str(conversation.patient_id) if (user.is_doctor or user.role == "ADMIN") and conversation.patient_id else None,
            "created_at": conversation.created_at.isoformat()}, "metadata": {}}


@router.get("/conversations/{conversation_id}/messages")
async def conversation_messages(conversation_id: UUID, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session),
                                limit: int = Query(default=20, ge=1, le=100),
                                before: UUID | None = None):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    statement = select(Message).where(Message.conversation_id == conversation.id)
    if before:
        cursor = await session.scalar(select(Message).where(
            Message.id == before, Message.conversation_id == conversation.id))
        if not cursor:
            raise HTTPException(400, "Message cursor does not belong to this conversation")
        statement = statement.where(tuple_(Message.created_at, Message.id) < tuple_(cursor.created_at, cursor.id))
    rows = (await session.scalars(statement.order_by(Message.created_at.desc(), Message.id.desc())
                                  .limit(limit + 1))).all()
    has_more = len(rows) > limit
    page = list(reversed(rows[:limit]))
    next_cursor = str(page[0].id) if has_more and page else None
    return {"success": True, "data": {"messages": [
            {"id": str(message.id), "role": message.role, "content": message.content,
             "created_at": message.created_at.isoformat(), "metadata": message.metadata_json}
            for message in page], "nextCursor": next_cursor, "hasMore": has_more}, "metadata": {}}


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID, request: Request, user: User = Depends(current_user),
                              session: AsyncSession = Depends(get_session)):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    checkpointer = getattr(request.app.state, "workflow_checkpointer", None)
    if checkpointer is not None:
        try:
            await checkpointer.adelete_thread(workflow_thread_id(user.id, conversation_id))
        except Exception as exc:
            logger.error("workflow_checkpoint_delete_failed", user_id=str(user.id),
                         conversation_id=str(conversation_id), error_type=type(exc).__name__)
            raise HTTPException(503, "Conversation workflow data could not be deleted") from exc
    await session.delete(conversation)
    await session.commit()
