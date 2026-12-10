import json
import secrets
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import ChatRequest
from app.core.config import get_settings
from app.db.models import Conversation, Message, User
from app.db.session import SessionFactory, get_session
from app.modules.chat import format_retrieval_answer, is_clinic_information_request, is_simple_retrieval_request, prepare_chat, sources_for, verified_system_answer
from app.modules.triage import classify_patient_message
from app.providers.ai import provider

router = APIRouter(tags=["chat"])
logger = structlog.get_logger(__name__)


def verify_authorized_context(body: ChatRequest, service_token: str | None) -> None:
    if not body.authorized_context:
        return
    configured = get_settings().user_sync_secret
    expected = configured.get_secret_value().strip() if configured else ""
    if not expected or not secrets.compare_digest(service_token or "", expected):
        raise HTTPException(403, "Verified record context must come from the clinic backend")


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session),
               service_token: str | None = Header(default=None, alias="X-Service-Token")):
    try:
        verify_authorized_context(body, service_token)
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag,
                                                              body.document_ids, body.authorized_context)
        system_answer = verified_system_answer(body.authorized_context) if user.role == "PATIENT" else None
        llm_used = not system_answer and (user.role == "PATIENT" or (body.use_llm and (bool(body.document_ids) or
                                     not is_simple_retrieval_request(body.message)))
        )
        if system_answer:
            answer, model, triage = system_answer, "clinic-backend", None
        elif llm_used:
            answer, model = await provider.generate(messages, body.provider)
            triage = await classify_patient_message(body.message, body.available_specialties, body.provider) if user.role == "PATIENT" and not is_clinic_information_request(body.message) else None
        else:
            answer, model, triage = format_retrieval_answer(hits), "retrieval-only", None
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
    session.add(Message(conversation_id=conversation_id, role="assistant", content=answer,
                        metadata_json={"model": model, "sources": sources_for(hits), "triage": triage,
                                       "ai_generated": llm_used, "llm_used": llm_used}))
    await session.commit()
    return {"success": True, "data": {"conversation_id": str(conversation_id), "answer": answer,
            "disclaimer": "AI-generated information; not a diagnosis or substitute for professional care.",
            "triage": triage, "llm_used": llm_used},
            "metadata": {"model": model, "sources": sources_for(hits), "triage": triage, "llm_used": llm_used}}


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session),
                      service_token: str | None = Header(default=None, alias="X-Service-Token")):
    try:
        verify_authorized_context(body, service_token)
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag,
                                                              body.document_ids, body.authorized_context)
        system_answer = verified_system_answer(body.authorized_context) if user.role == "PATIENT" else None
        llm_used = not system_answer and (user.role == "PATIENT" or (body.use_llm and (bool(body.document_ids) or
                                     not is_simple_retrieval_request(body.message)))
        )
        triage = await classify_patient_message(body.message, body.available_specialties, body.provider) if llm_used and user.role == "PATIENT" and not is_clinic_information_request(body.message) else None
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    owner_id = user.id

    async def event_stream():
        answer = []
        model = "unknown"
        try:
            if system_answer:
                model = "clinic-backend"
                answer.append(system_answer)
                yield f"data: {json.dumps({'token': system_answer}, ensure_ascii=False)}\n\n"
            elif llm_used:
                async for token, model in provider.stream(messages, body.provider):
                    answer.append(token)
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            else:
                model = "retrieval-only"
                answer_text = format_retrieval_answer(hits)
                answer.append(answer_text)
                yield f"data: {json.dumps({'token': answer_text}, ensure_ascii=False)}\n\n"
        except PermissionError:
            yield f"event: error\ndata: {json.dumps({'code': 'DATA_SHARING_DISABLED'})}\n\n"
            return
        except RuntimeError:
            yield f"event: error\ndata: {json.dumps({'code': 'MODEL_PROVIDER_UNAVAILABLE'})}\n\n"
            return
        except Exception as exc:
            logger.exception("chat_stream_failed", error_type=type(exc).__name__)
            detail = f"{type(exc).__name__}: {str(exc)[:500]}" if get_settings().environment == "development" else "AI provider request failed"
            yield f"event: error\ndata: {json.dumps({'code': 'AI_PROVIDER_ERROR', 'message': detail}, ensure_ascii=False)}\n\n"
            return
        async with SessionFactory() as db:
            db.add(Message(conversation_id=conversation_id, role="assistant", content="".join(answer),
                           metadata_json={"model": model, "sources": sources_for(hits), "triage": triage,
                                          "ai_generated": llm_used, "llm_used": llm_used}))
            await db.commit()
        yield f"event: done\ndata: {json.dumps({'conversation_id': str(conversation_id), 'sources': sources_for(hits), 'model': model, 'triage': triage, 'llm_used': llm_used}, ensure_ascii=False)}\n\n"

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
async def delete_conversation(conversation_id: UUID, user: User = Depends(current_user),
                              session: AsyncSession = Depends(get_session)):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    await session.delete(conversation)
    await session.commit()
