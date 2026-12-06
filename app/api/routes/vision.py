import asyncio
import json
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.db.models import User, VisionResult
from app.db.session import get_session
from app.modules.authorization import get_authorized_document
from app.providers.ai import provider
from app.providers.yolo import YoloDetector
from app.infrastructure.storage import storage

router = APIRouter(prefix="/vision", tags=["Vision"])
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
_detector = None


@router.post("/analyze/{document_id}")
async def analyze_image(document_id: UUID, user: User = Depends(current_user),
                        session: AsyncSession = Depends(get_session),
                        model_provider: Literal["cloud", "local"] | None = Query(default=None, alias="provider")):
    if user.role not in {"PATIENT", "ADMIN"} and not user.is_doctor:
        raise HTTPException(403, "Vision access is not enabled for this role")
    document = await get_authorized_document(session, user, document_id)
    if Path(document.filename).suffix.lower() not in IMAGE_TYPES:
        raise HTTPException(415, "Vision analysis supports PNG and JPEG images")
    selected = model_provider or provider.settings.default_model_provider
    if not provider.client_for(selected):
        raise HTTPException(503, f"The {selected} model endpoint is not configured")
    audience = ("Provide a plain-language description for a patient. Do not diagnose or recommend treatment. "
                if user.role == "PATIENT" else
                "Provide a concise preliminary description for clinician review. Do not make a final diagnosis.")
    prompt = (audience + " State uncertainty and limitations. Return JSON with description, observations, and "
              "limitations. Label the output as AI-generated preliminary information requiring professional review.")
    try:
        local_path, temporary = await asyncio.to_thread(storage.ensure_local, document.storage_path)
        try:
            analysis, model = await provider.analyze_image(local_path, prompt, selected)
        finally:
            if temporary:
                Path(local_path).unlink(missing_ok=True)
    except PermissionError as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Vision provider failed ({type(exc).__name__})")
    try:
        structured = json.loads(analysis)
        if not isinstance(structured, dict):
            raise ValueError("JSON result must be an object")
    except (json.JSONDecodeError, ValueError):
        structured = {"description": analysis, "observations": [],
                      "limitations": "Provider output was not valid structured JSON; human review required."}
    result = VisionResult(document_id=document.id, requester_id=user.id,
                          result_json={**structured, "preliminary": True,
                                       "professional_review_required": True}, model_name=model)
    session.add(result)
    await session.commit()
    return {"success": True, "data": {"id": str(result.id), "result": result.result_json,
            "model": model, "disclaimer": "Preliminary AI output; not a confirmed diagnosis."}, "metadata": {}}


@router.get("/results/{result_id}")
async def get_vision_result(result_id: UUID, user: User = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    result = await session.get(VisionResult, result_id)
    if not result:
        raise HTTPException(404, "Result not found")
    await get_authorized_document(session, user, result.document_id)
    if result.requester_id != user.id and not user.is_doctor and user.role != "ADMIN":
        raise HTTPException(403, "Result access denied")
    return {"success": True, "data": {"result": result.result_json, "model": result.model_name,
            "status": result.status, "professional_review_required": True}, "metadata": {}}


@router.post("/detect/{document_id}")
async def detect_objects(document_id: UUID, user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
    global _detector
    document = await get_authorized_document(session, user, document_id)
    if Path(document.filename).suffix.lower() not in IMAGE_TYPES:
        raise HTTPException(415, "Object detection supports PNG and JPEG images")
    try:
        if _detector is None:
            _detector = YoloDetector()
        local_path, temporary = await asyncio.to_thread(storage.ensure_local, document.storage_path)
        try:
            objects = await asyncio.to_thread(_detector.detect, local_path)
        finally:
            if temporary:
                Path(local_path).unlink(missing_ok=True)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    result = VisionResult(document_id=document.id, requester_id=user.id,
                          result_json={"objects": objects, "preliminary": True,
                                       "professional_review_required": True}, model_name="configured-yolo")
    session.add(result)
    await session.commit()
    return {"success": True, "data": {"id": str(result.id), "result": result.result_json,
            "disclaimer": "Object detection output may be inaccurate and requires review."}, "metadata": {}}
