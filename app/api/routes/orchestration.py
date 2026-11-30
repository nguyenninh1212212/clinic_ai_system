from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.routes.chat import chat
from app.api.routes.rag import rag_query
from app.api.routes.vision import analyze_image
from app.api.schemas import ChatRequest, ExecuteRequest, RagRequest
from app.db.models import User
from app.db.session import get_session
from app.modules.authorization import get_authorized_document
from app.providers.ai import provider

router = APIRouter(prefix="/ai", tags=["AI orchestration"])


@router.get("/providers")
async def list_model_providers(user: User = Depends(current_user)):
    settings = provider.settings
    return {"success": True, "data": {
        "default": settings.default_model_provider,
        "providers": {
            "cloud": {"configured": provider.cloud_client is not None,
                      "enabled": provider.cloud_client is not None and settings.allow_external_phi,
                      "requires_external_data_sharing": True,
                      "chat_model": settings.llm_model, "vision_model": settings.vision_model},
            "local": {"configured": provider.local_client is not None,
                      "enabled": provider.local_client is not None,
                      "requires_external_data_sharing": False,
                      "chat_model": settings.local_llm_model, "vision_model": settings.local_vision_model},
        },
        "embedding_provider": settings.embedding_provider,
        "embedding_model": (settings.local_embedding_model if settings.embedding_provider == "bge_m3" else
                            settings.local_endpoint_embedding_model if settings.embedding_provider == "local" else
                            settings.embedding_model),
        "embedding_dimensions": settings.embedding_dimensions,
    }, "metadata": {}}


@router.post("/execute")
async def execute(body: ExecuteRequest, user: User = Depends(current_user),
                  session: AsyncSession = Depends(get_session)):
    task = body.task.upper()
    if task == "CHAT":
        if not body.message:
            raise HTTPException(400, "message is required for CHAT")
        return await chat(ChatRequest(message=body.message, conversation_id=body.conversation_id,
                                      patient_id=body.patient_id, provider=body.provider), user, session)
    if task == "RAG":
        if not body.message:
            raise HTTPException(400, "message is required for RAG")
        return await rag_query(RagRequest(query=body.message, patient_id=body.patient_id), user, session)
    if task == "OCR_STATUS":
        if not body.document_id:
            raise HTTPException(400, "document_id is required for OCR_STATUS")
        document = await get_authorized_document(session, user, body.document_id)
        return {"success": True, "data": {"status": document.status, "document_type": document.document_type},
                "metadata": {}}
    if task == "VISION":
        if not body.document_id:
            raise HTTPException(400, "document_id is required for VISION")
        return await analyze_image(body.document_id, user, session, body.provider)
    raise HTTPException(400, "task must be CHAT, RAG, OCR_STATUS, or VISION")
