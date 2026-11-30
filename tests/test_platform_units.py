from app.core.security import create_access_token, hash_password, verify_password, decode_access_token
from app.db.models import User
from app.modules.chat import doctor_context_builder, patient_context_builder
from app.modules.documents import classify_document, extract_fields, validate_signature
from app.modules.rag import split_chunks
from app.providers.reranker import HybridReranker
from app.providers.ai import AIProvider
from app.modules.authorization import can_access_document, authorize_patient_context
from app.db.base import Base
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql
from fastapi import HTTPException
from uuid import uuid4
import asyncio
import pytest


class NoGrantSession:
    async def scalar(self, _statement):
        return None


def test_password_hash_and_access_token_round_trip():
    password = "a-long-test-password-123"
    hashed = hash_password(password)
    assert verify_password(password, hashed)
    assert not verify_password("wrong-password", hashed)
    user_id = uuid4()
    payload = decode_access_token(create_access_token(user_id, "PATIENT"))
    assert payload["sub"] == str(user_id)
    assert payload["role"] == "PATIENT"


def test_role_context_builders_share_service_but_have_distinct_policies():
    user = User(id=uuid4(), full_name="Example", email="example@example.test", role="PATIENT", password_hash="")
    question = "What does this result mean?"
    sources = [{"filename": "lab.pdf", "text": "Glucose 5.4", "verified": False,
                "source_status": "unverified_extraction"}]
    patient = patient_context_builder(user, question, sources)
    doctor = doctor_context_builder(user, question, sources)
    assert patient[0]["content"] != doctor[0]["content"]
    assert "not diagnosis" in patient[0]["content"].lower()
    assert "professional review" in doctor[0]["content"].lower()
    assert "unverified" in patient[0]["content"].lower()


def test_chunking_has_bounded_overlapping_chunks():
    text = "0123456789" * 120
    chunks = split_chunks(text, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert chunks[0][-20:] == chunks[1][:20]


def test_ocr_classification_fields_and_upload_signatures():
    sample = "Laboratory result\nGlucose: 5.4 mmol/L\nDate: 2026-11-30"
    assert classify_document(sample) == "LAB_RESULT"
    fields = extract_fields(sample)
    assert fields["dates"] == ["2026-11-30"]
    assert fields["requires_human_review"] is True
    assert validate_signature(b"%PDF-1.7", ".pdf")
    assert validate_signature(b"\x89PNG\r\n\x1a\nimage", ".png")
    assert not validate_signature(b"not a pdf", ".pdf")


def test_patient_cannot_access_another_patients_document():
    owner = uuid4()
    patient = User(id=uuid4(), email="patient@example.test", full_name="Patient", role="PATIENT", password_hash="")
    from app.db.models import Document
    document = Document(id=uuid4(), owner_id=owner, filename="lab.pdf", content_type="application/pdf",
                        storage_path="/tmp/file", status="READY")
    assert asyncio.run(can_access_document(NoGrantSession(), patient, document)) is False


def test_doctor_needs_an_active_patient_relationship():
    doctor = User(id=uuid4(), email="doctor@example.test", full_name="Doctor", role="DOCTOR", password_hash="")
    patient_id = uuid4()
    with pytest.raises(HTTPException) as error:
        asyncio.run(authorize_patient_context(NoGrantSession(), doctor, patient_id))
    assert error.value.status_code == 403


def test_postgresql_schema_contains_vector_and_platform_tables():
    from app.db import models  # noqa: F401 -- register model metadata
    tables = Base.metadata.tables
    assert {"users", "documents", "document_chunks", "appointments", "audit_events"}.issubset(tables)
    ddl = str(CreateTable(tables["document_chunks"]).compile(dialect=postgresql.dialect()))
    assert "VECTOR(1024)" in ddl


def test_reranker_orders_relevant_text_first():
    candidates = [
        {"text": "A note about appointment scheduling", "semantic_score": 0.9},
        {"text": "Glucose laboratory result and reference range", "semantic_score": 0.7},
    ]
    ranked = HybridReranker().rerank("glucose laboratory", candidates, 1)
    assert ranked[0]["text"].startswith("Glucose")


def test_hosted_model_calls_are_blocked_without_data_sharing_policy(monkeypatch):
    import asyncio

    ai = AIProvider()
    monkeypatch.setattr(ai, "cloud_client", object())
    monkeypatch.setattr(ai.settings, "allow_external_phi", False)
    with pytest.raises(PermissionError):
        asyncio.run(ai.generate([{"role": "user", "content": "hello"}], "cloud"))


def test_local_and_cloud_models_have_independent_selectors(monkeypatch):
    ai = AIProvider()
    cloud, local = object(), object()
    monkeypatch.setattr(ai, "cloud_client", cloud)
    monkeypatch.setattr(ai, "local_client", local)
    assert ai.client_for("cloud") is cloud
    assert ai.client_for("local") is local
    assert ai.model_for("llm", "cloud") == ai.settings.llm_model
    assert ai.model_for("llm", "local") == ai.settings.local_llm_model
    with pytest.raises(ValueError):
        ai.client_for("unapproved")
