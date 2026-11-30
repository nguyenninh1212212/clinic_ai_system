import json
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import ChatRequest
from app.core.config import get_settings
from app.db.models import Conversation, Message, User
from app.db.session import SessionFactory, get_session
from app.modules.chat import prepare_chat, sources_for
from app.providers.ai import provider

router = APIRouter(tags=["chat"])
logger = structlog.get_logger(__name__)


@router.post("/chat")
async def chat(body: ChatRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    try:
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag)
        answer, model = await provider.generate(messages, body.provider)
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        logger.exception("chat_provider_failed", error_type=type(exc).__name__)
        raise HTTPException(502, "AI provider request failed")
    session.add(Message(conversation_id=conversation_id, role="assistant", content=answer,
                        metadata_json={"model": model, "sources": sources_for(hits), "ai_generated": True}))
    await session.commit()
    return {"success": True, "data": {"conversation_id": str(conversation_id), "answer": answer,
            "disclaimer": "AI-generated information; not a diagnosis or substitute for professional care."},
            "metadata": {"model": model, "sources": sources_for(hits)}}


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    try:
        conversation_id, messages, hits = await prepare_chat(session, user, body.message,
                                                              body.conversation_id, body.patient_id, body.use_rag)
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    owner_id = user.id

    async def event_stream():
        answer = []
        model = "unknown"
        try:
            async for token, model in provider.stream(messages, body.provider):
                answer.append(token)
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        except PermissionError:
            yield f"event: error\ndata: {json.dumps({'code': 'DATA_SHARING_DISABLED'})}\n\n"
            return
        except RuntimeError:
            yield f"event: error\ndata: {json.dumps({'code': 'MODEL_PROVIDER_UNAVAILABLE'})}\n\n"
            return
        except Exception as exc:
            logger.exception("chat_stream_failed", error_type=type(exc).__name__)
            yield f"event: error\ndata: {json.dumps({'code': 'AI_PROVIDER_ERROR'})}\n\n"
            return
        async with SessionFactory() as db:
            db.add(Message(conversation_id=conversation_id, role="assistant", content="".join(answer),
                           metadata_json={"model": model, "sources": sources_for(hits), "ai_generated": True}))
            await db.commit()
        yield f"event: done\ndata: {json.dumps({'conversation_id': str(conversation_id), 'sources': sources_for(hits), 'model': model})}\n\n"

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
            "patient_context": str(conversation.patient_id) if user.role in {"DOCTOR", "ADMIN"} and conversation.patient_id else None,
            "created_at": conversation.created_at.isoformat()}, "metadata": {}}


@router.get("/conversations/{conversation_id}/messages")
async def conversation_messages(conversation_id: UUID, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session)):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    messages = (await session.scalars(select(Message).where(Message.conversation_id == conversation.id)
                                      .order_by(Message.created_at))).all()
    return {"success": True, "data": [{"id": str(m.id), "role": m.role, "content": m.content,
            "created_at": m.created_at.isoformat()} for m in messages], "metadata": {}}


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID, user: User = Depends(current_user),
                              session: AsyncSession = Depends(get_session)):
    conversation = await session.get(Conversation, conversation_id)
    if not conversation or conversation.owner_id != user.id:
        raise HTTPException(404, "Conversation not found")
    await session.delete(conversation)
    await session.commit()
