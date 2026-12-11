from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.agents.workflow import execute_workflow
from app.agents.clinical_analysis import ClinicalAnalysisResponse
from app.api.schemas import ClinicalAnalysisRequest, ExecuteRequest
from app.db.models import User
from app.db.session import get_session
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
async def execute(body: ExecuteRequest, request: Request, user: User = Depends(current_user),
                  session: AsyncSession = Depends(get_session)):
    return await execute_workflow(
        task=body.task, message=body.message,
        conversation_id=str(body.conversation_id) if body.conversation_id else None,
        patient_id=str(body.patient_id) if body.patient_id else None,
        document_id=str(body.document_id) if body.document_id else None,
        provider_name=body.provider, user=user, session=session,
        checkpointer=getattr(request.app.state, "workflow_checkpointer", None),
        corpus=body.corpus,
    )


@router.post("/clinical/analyze", response_model=ClinicalAnalysisResponse)
async def clinical_analyze(body: ClinicalAnalysisRequest, request: Request,
                           user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    return await execute_workflow(
        task="CLINICAL_ANALYSIS", message=body.question,
        conversation_id=None, patient_id=str(body.patient_id), document_id=None,
        provider_name=None, user=user, session=session,
        checkpointer=getattr(request.app.state, "workflow_checkpointer", None),
    )
