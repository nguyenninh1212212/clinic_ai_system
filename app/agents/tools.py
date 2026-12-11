import asyncio
from typing import Any, Literal
from uuid import UUID
from datetime import datetime

import structlog
from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User
from app.modules.authorization import get_authorized_document
from app.modules.documents import fetch_ocr_result
from app.modules.rag import deduplicate_sources, query_rag

logger = structlog.get_logger(__name__)
TOOL_TIMEOUT_SECONDS = 30


class MedicalSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    patient_id: UUID | None = None
    corpus: Literal["all", "medical_knowledge", "patient_records"] = "all"
    document_type: str | None = Field(default=None, min_length=1, max_length=50)
    date_from: datetime | None = None
    date_to: datetime | None = None


class MedicalSearchOutput(BaseModel):
    answer_context: list[dict[str, Any]]
    sources: list[dict[str, Any]]


class DocumentInput(BaseModel):
    document_id: UUID


class DocumentStatusOutput(BaseModel):
    status: str
    document_type: str | None = None


class OCRResultOutput(BaseModel):
    text: str = Field(max_length=100_000)
    fields: dict[str, Any]
    confidence: float | None = Field(default=None, ge=0, le=1)
    document_type: str
    verified: bool
    review_required: bool


async def _run_with_timeout(tool_name: str, user: User, operation):
    try:
        async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
            return await operation
    except TimeoutError as exc:
        logger.warning("agent_tool_timeout", tool=tool_name, user_id=str(user.id))
        raise HTTPException(504, f"{tool_name} timed out") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("agent_tool_failed", tool=tool_name, user_id=str(user.id),
                         error_type=type(exc).__name__)
        raise HTTPException(502, f"{tool_name} failed") from exc


async def search_medical_knowledge(raw_input: dict, user: User, session: AsyncSession) -> dict:
    try:
        body = MedicalSearchInput.model_validate(raw_input)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid medical search tool input") from exc
    hits = await _run_with_timeout(
        "medical_search", user,
        query_rag(session, user, body.query, body.top_k, body.patient_id, body.corpus,
                  body.document_type, body.date_from, body.date_to),
    )
    try:
        return MedicalSearchOutput(
            answer_context=hits, sources=deduplicate_sources(hits),
        ).model_dump()
    except ValidationError as exc:
        raise HTTPException(502, "Medical search returned an invalid result") from exc


async def get_document_status(raw_input: dict, user: User, session: AsyncSession) -> dict:
    try:
        body = DocumentInput.model_validate(raw_input)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid document tool input") from exc
    document = await _run_with_timeout(
        "document_status", user,
        get_authorized_document(session, user, body.document_id),
    )
    return DocumentStatusOutput(
        status=document.status, document_type=document.document_type,
    ).model_dump()


async def get_document_ocr_result(raw_input: dict, user: User, session: AsyncSession) -> dict:
    try:
        body = DocumentInput.model_validate(raw_input)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid document tool input") from exc
    response = await _run_with_timeout(
        "document_ocr_result", user,
        fetch_ocr_result(body.document_id, user, session),
    )
    try:
        return OCRResultOutput.model_validate(response["data"]).model_dump()
    except (KeyError, ValidationError) as exc:
        raise HTTPException(502, "OCR service returned an invalid result") from exc
