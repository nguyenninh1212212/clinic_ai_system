from app.core.security import create_access_token, hash_password, verify_password, decode_access_token
from app.db.models import User
from app.modules.chat import doctor_context_builder, patient_context_builder
from app.modules.documents import classify_document, extract_fields, validate_signature
from app.modules.triage import _emergency_signal, classify_patient_message
from app.modules.rag import reciprocal_rank_fusion, split_chunks
from app.agents.router import resolve_agent
from app.agents.checkpoint import workflow_thread_id
from app.agents.tools import search_medical_knowledge
from app.agents.clinical_analysis import analyze_patient_context
from app.agents.workflow import create_streaming_chat_workflow
from app.api.schemas import ChatRequest
from app.providers.reranker import HybridReranker
from app.providers.ai import AIProvider
from app.modules.authorization import can_access_document, authorize_patient_context
from app.db.base import Base
from app.db.connection import to_psycopg_conninfo
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql
from fastapi import HTTPException
from uuid import UUID, uuid4
import asyncio
import json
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


def test_psycopg_checkpoint_url_converts_asyncpg_ssl_query():
    url = to_psycopg_conninfo(
        "postgresql+asyncpg://user:secret@db.example:5432/clinic?ssl=require&application_name=clinic-ai"
    )
    assert url == "postgresql://user:secret@db.example:5432/clinic?application_name=clinic-ai&sslmode=require"


def test_psycopg_checkpoint_url_preserves_explicit_sslmode():
    url = to_psycopg_conninfo("postgresql+asyncpg://user:secret@db/clinic?ssl=require&sslmode=verify-full")
    assert "sslmode=verify-full" in url
    assert "ssl=require" not in url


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


def test_reciprocal_rank_fusion_rewards_documents_in_both_retrievers():
    vector = [
        {"document_id": "a", "text": "shared result", "semantic_score": 0.9},
        {"document_id": "b", "text": "vector result", "semantic_score": 0.8},
    ]
    keyword = [
        {"document_id": "b", "text": "vector result", "keyword_score": 0.7},
        {"document_id": "c", "text": "keyword result", "keyword_score": 0.6},
    ]

    fused = reciprocal_rank_fusion(vector, keyword, top_k=3)

    assert fused[0]["document_id"] == "b"
    assert len(fused) == 3
    assert fused[0]["semantic_score"] == 0.8
    assert fused[0]["keyword_score"] == 0.7


def test_reciprocal_rank_fusion_deduplicates_repeated_chunks_per_retriever():
    duplicate = {"document_id": "a", "text": "same chunk"}
    fused = reciprocal_rank_fusion([duplicate, duplicate], top_k=5)

    assert len(fused) == 1
    assert fused[0]["rrf_score"] == pytest.approx(1 / 61)


def test_task_router_is_rule_based_and_selects_chat_agent_by_role():
    assert resolve_agent(" chat ", "PATIENT") == ("CHAT", "patient_agent")
    assert resolve_agent("CHAT", "STAFF") == ("CHAT", "doctor_agent")
    assert resolve_agent("RAG", "PATIENT") == ("RAG", "medical_rag_agent")
    assert resolve_agent("OCR_RESULT", "PATIENT") == ("OCR_RESULT", "document_agent")
    with pytest.raises(HTTPException) as error:
        resolve_agent("UNKNOWN", "PATIENT")
    assert error.value.status_code == 400


def test_checkpoint_thread_id_is_stable_and_scoped_to_user():
    user_id, conversation_id = uuid4(), uuid4()
    assert workflow_thread_id(user_id, conversation_id) == workflow_thread_id(user_id, conversation_id)
    assert workflow_thread_id(user_id, conversation_id) != workflow_thread_id(uuid4(), conversation_id)


def test_medical_search_tool_validates_input_and_returns_cited_sources(monkeypatch):
    calls = []
    user = User(id=uuid4(), email="doctor@example.test", full_name="Doctor",
                role="STAFF", staff_category="DOCTOR", password_hash="")
    hits = [{"document_id": str(uuid4()), "filename": "guideline.pdf",
             "text": "Clinical guidance", "score": 0.8}]

    async def fake_query(session, actor, query, top_k, patient_id, corpus,
                         document_type=None, date_from=None, date_to=None):
        calls.append((actor.id, query, top_k, patient_id, corpus,
                      document_type, date_from, date_to))
        return hits

    monkeypatch.setattr("app.agents.tools.query_rag", fake_query)
    result = asyncio.run(search_medical_knowledge({"query": "guideline", "top_k": 1}, user, object()))

    assert calls == [(user.id, "guideline", 1, None, "all", None, None, None)]
    assert result["answer_context"] == hits
    assert result["sources"][0]["filename"] == "guideline.pdf"

    with pytest.raises(HTTPException) as error:
        asyncio.run(search_medical_knowledge({"query": "x", "top_k": 21}, user, object()))
    assert error.value.status_code == 422


def test_streaming_chat_runs_through_langgraph_and_persists_final_message(monkeypatch):
    saved = []

    class FakeSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        def add(self, value): saved.append(value)
        async def commit(self): pass

    monkeypatch.setattr("app.agents.workflow.SessionFactory", FakeSession)
    user = User(id=uuid4(), email="patient@example.test", full_name="Patient",
                role="PATIENT", password_hash="")
    conversation_id = uuid4()
    graph = create_streaming_chat_workflow(
        user=user, messages=[], conversation_id=conversation_id,
        body=ChatRequest(message="hello"), hits=[], system_answer="Safe answer",
        llm_used=False, triage=None,
    )

    async def collect():
        return [event async for event in graph.astream(
            {"task": "CHAT", "user_role": "PATIENT"}, stream_mode="custom",
        )]

    events = asyncio.run(collect())
    assert events[0] == {"type": "token", "token": "Safe answer"}
    assert events[-1]["type"] == "done"
    assert events[-1]["conversation_id"] == str(conversation_id)
    assert len(saved) == 1
    assert saved[0].content == "Safe answer"


def test_clinical_analysis_keeps_record_knowledge_and_ai_claims_separate(monkeypatch):
    user = User(id=uuid4(), email="doctor@example.test", full_name="Doctor",
                role="STAFF", staff_category="DOCTOR", password_hash="")
    patient_id = str(uuid4())
    calls = []

    async def fake_search(raw_input, _user, _session):
        calls.append(raw_input["corpus"])
        if raw_input["corpus"] == "patient_records":
            return {"answer_context": [{"document_id": str(uuid4()), "text": "Hemoglobin 130 g/L", "filename": "lab.pdf",
                                         "verified": True, "source_status": "doctor_reviewed"}],
                    "sources": [{"filename": "lab.pdf", "verified": True}]}
        return {"answer_context": [{"document_id": str(uuid4()), "text": "Reference interval 120–160 g/L", "filename": "guide.pdf"}],
                "sources": [{"filename": "guide.pdf"}]}

    async def fake_generate(_messages, _provider_name=None):
        return (json.dumps({"verified_record_facts": [{"text": "Hemoglobin 130 g/L", "record_references": ["R1"]}],
                            "unverified_record_notes": [],
                            "medical_knowledge_summary": [{"text": "Reference interval 120–160 g/L", "knowledge_references": ["K1"]}],
                            "ai_observations": [{"text": "The recorded value is within the supplied interval.",
                                                 "record_references": ["R1"], "knowledge_references": ["K1"]}],
                            "limitations": ["This summary is not a diagnosis."]}), "local:gemma4:e4b")

    monkeypatch.setattr("app.agents.clinical_analysis.search_medical_knowledge", fake_search)
    monkeypatch.setattr("app.agents.clinical_analysis.provider.generate", fake_generate)
    result = asyncio.run(analyze_patient_context("Review hemoglobin", patient_id, user, object()))

    assert calls == ["patient_records", "medical_knowledge"]
    assert result["data"]["verified_record_facts"][0]["text"] == "Hemoglobin 130 g/L"
    assert result["data"]["verified_record_facts"][0]["record_references"] == ["R1"]
    assert result["data"]["medical_knowledge_summary"][0]["text"].startswith("Reference interval")
    assert result["data"]["record_sources"][0]["filename"] == "lab.pdf"
    assert result["data"]["citation_map"][1]["reference"] == "K1"
    assert result["data"]["requires_clinician_review"] is True
    assert result["data"]["diagnosis_provided"] is False


def test_clinical_analysis_denies_non_clinical_staff(monkeypatch):
    user = User(id=uuid4(), email="staff@example.test", full_name="Staff",
                role="STAFF", staff_category="MEDICAL_STAFF", password_hash="")

    with pytest.raises(HTTPException) as error:
        asyncio.run(analyze_patient_context("Review record", str(uuid4()), user, object()))

    assert error.value.status_code == 403


def test_langgraph_chat_route_calls_role_agent_without_llm_routing(monkeypatch):
    pytest.importorskip("langgraph")
    from app.agents.workflow import create_workflow

    calls = []

    async def fake_chat(_body, user, _session, _service_token=None):
        calls.append(user.role)
        return {"success": True, "data": {"answer": "ok"}, "metadata": {}}

    monkeypatch.setattr("app.agents.workflow.chat_service", fake_chat)
    user = User(id=uuid4(), email="patient@example.test", full_name="Patient",
                role="PATIENT", password_hash="")
    initial = {
        "task": "CHAT", "user_id": str(user.id), "user_role": user.role,
        "current_message": "Xin chào", "conversation_history": [],
        "tool_results": [], "retrieved_documents": [], "execution_status": "accepted",
    }

    result = asyncio.run(create_workflow(user, object()).ainvoke(initial, config={"recursion_limit": 4}))

    assert calls == ["PATIENT"]
    assert result["selected_agent"] == "patient_agent"
    assert result["execution_status"] == "completed"
    assert result["final_response"]["data"]["answer"] == "ok"


def test_langgraph_document_agent_uses_authorized_ocr_service(monkeypatch):
    pytest.importorskip("langgraph")
    from app.agents.workflow import create_workflow

    document_id = uuid4()
    calls = []

    async def fake_ocr_result(raw_input, user, _session):
        calls.append((UUID(str(raw_input["document_id"])), user.id))
        return {"verified": False}

    monkeypatch.setattr("app.agents.workflow.get_document_ocr_result", fake_ocr_result)
    user = User(id=uuid4(), email="patient@example.test", full_name="Patient",
                role="PATIENT", password_hash="")
    initial = {
        "task": "OCR_RESULT", "user_id": str(user.id), "user_role": user.role,
        "document_id": str(document_id), "conversation_history": [],
        "tool_results": [], "retrieved_documents": [], "execution_status": "accepted",
    }

    result = asyncio.run(create_workflow(user, object()).ainvoke(initial, config={"recursion_limit": 4}))

    assert calls == [(document_id, user.id)]
    assert result["selected_agent"] == "document_agent"
    assert result["final_response"]["data"]["verified"] is False


def test_chat_api_preserves_request_options_when_dispatching_to_graph(monkeypatch):
    from starlette.requests import Request
    from app.api.routes.chat import chat as chat_endpoint
    from app.api.schemas import ChatRequest
    from app.main import app

    calls = []
    expected_response = {"success": True, "data": {"answer": "ok"}, "metadata": {}}

    async def fake_execute(**kwargs):
        calls.append(kwargs)
        return expected_response

    monkeypatch.setattr("app.agents.workflow.execute_workflow", fake_execute)
    user = User(id=uuid4(), email="doctor@example.test", full_name="Doctor",
                role="STAFF", staff_category="DOCTOR", password_hash="")
    conversation_id = uuid4()
    body = ChatRequest(message="Tóm tắt giúp tôi", conversation_id=conversation_id,
                       use_rag=False, use_llm=True, thinking_mode=True,
                       authorized_context="authorized excerpt")
    request = Request({
        "type": "http", "app": app, "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/api/v1/chat",
        "raw_path": b"/api/v1/chat", "query_string": b"", "headers": [],
        "client": ("test", 1234), "server": ("test", 80),
    })

    result = asyncio.run(chat_endpoint(body, request, user, object(), "service-secret"))

    assert result == expected_response
    assert calls[0]["task"] == "CHAT"
    assert calls[0]["conversation_id"] == str(conversation_id)
    assert calls[0]["chat_options"]["use_rag"] is False
    assert calls[0]["chat_options"]["thinking_mode"] is True
    assert calls[0]["chat_options"]["authorized_context"] == "authorized excerpt"
    assert calls[0]["service_token"] == "service-secret"


def test_triage_emergency_rules_match_vietnamese_and_respect_negation():
    assert _emergency_signal("Tôi đang khó thở nặng") == "Khó thở nặng"
    assert _emergency_signal("Tôi không bị khó thở nặng") is None
    assert _emergency_signal("Tôi không thở được") == "Không thở được"
    assert _emergency_signal("Dấu hiệu đột quỵ là gì?") is None


def test_triage_structured_output_is_validated_and_specialty_is_allowlisted(monkeypatch):
    async def fake_generate(_messages, _provider_name):
        return ('```json\n{"intent":"symptoms","urgency":"routine",'
                '"symptoms":["  đau đầu  ","đau đầu"],"reason":" ổn ",'
                '"recommended_action":"theo dõi","suggested_department":"Tim mạch"}\n```',
                "local:test")

    monkeypatch.setattr("app.modules.triage.provider.generate", fake_generate)
    result = asyncio.run(classify_patient_message("Tôi đau đầu nhẹ", ["Nội tổng quát"]))

    assert result["symptoms"] == ["đau đầu"]
    assert result["reason"] == "ổn"
    assert result["suggested_department"] is None
    assert result["triage_source"] == "model_assisted"


def test_triage_invalid_model_output_returns_safe_fallback(monkeypatch):
    async def fake_generate(_messages, _provider_name):
        return ("not json", "local:test")

    monkeypatch.setattr("app.modules.triage.provider.generate", fake_generate)
    result = asyncio.run(classify_patient_message("Tôi thấy không khỏe", []))

    assert result["urgency"] == "unknown"
    assert result["triage_source"] == "fallback"
    assert result["suggested_department"] is None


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
    from app.core.config import Settings
    defaults = Settings(_env_file=None)
    assert defaults.local_llm_model == "gemma4:e4b"
    assert defaults.local_vision_model == "gemma4:e4b"
    with pytest.raises(ValueError):
        ai.client_for("unapproved")
