from typing import Any
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from app.agents.router import resolve_agent
from app.agents.state import WorkflowState
from app.agents.checkpoint import workflow_thread_id
from app.agents.tools import get_document_ocr_result, get_document_status, search_medical_knowledge
from app.agents.clinical_analysis import analyze_patient_context
from app.api.routes.chat import chat_service
from app.api.routes.vision import analyze_image
from app.api.schemas import ChatRequest
from app.db.models import Message, User
from app.providers.ai import provider
from app.modules.chat import (format_retrieval_answer, prevent_unverified_booking_claim,
                              sources_for)
from app.db.session import SessionFactory

logger = structlog.get_logger(__name__)


def create_streaming_chat_workflow(*, user: User, messages: list[dict[str, str]],
                                   conversation_id: UUID, body: ChatRequest,
                                   hits: list[dict], system_answer: str | None,
                                   llm_used: bool, triage: dict | None, checkpointer=None):
    """Stream chat through a short-lived LangGraph route and role-specific node."""
    try:
        from langgraph.config import get_stream_writer
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError("LangGraph is required for AI task orchestration") from exc

    async def route(state: WorkflowState) -> dict[str, Any]:
        task, selected = resolve_agent(state["task"], state["user_role"], user.is_doctor)
        return {"task": task, "selected_agent": selected, "execution_status": "running"}

    def next_node(state: WorkflowState) -> str:
        return "stream_chat" if state["selected_agent"] in {"patient_agent", "doctor_agent"} else "unsupported"

    async def stream_chat(state: WorkflowState) -> dict[str, Any]:
        writer = get_stream_writer()
        answer: list[str] = []
        model = "unknown"
        agents = None
        try:
            if system_answer:
                model = "clinic-backend"
                answer.append(system_answer)
                writer({"type": "token", "token": system_answer})
            elif llm_used:
                if user.role == "STAFF":
                    from app.agents.staff_collaboration import run_staff_collaboration

                    async def emit_review_token(token: str) -> None:
                        writer({"type": "token", "token": token})

                    result = await run_staff_collaboration(
                        question=body.message,
                        messages=messages,
                        provider_name=body.provider,
                        thinking_mode=body.thinking_mode,
                        is_doctor=user.is_doctor,
                        stream_token=emit_review_token,
                    )
                    answer = [result["final_answer"]]
                    model = f"{result['specialist_model']} + {result['reviewer_model']}"
                    agents = result["agents"]
                else:
                    async for token, model in provider.stream(messages, body.provider):
                        answer.append(token)
                        if user.role != "PATIENT":
                            writer({"type": "token", "token": token})
                if user.role == "PATIENT":
                    safe_answer = prevent_unverified_booking_claim("".join(answer))
                    answer = [safe_answer]
                    writer({"type": "token", "token": safe_answer})
            else:
                model = "retrieval-only"
                answer_text = format_retrieval_answer(hits)
                answer.append(answer_text)
                writer({"type": "token", "token": answer_text})
        except PermissionError:
            writer({"type": "error", "code": "DATA_SHARING_DISABLED"})
            return {"execution_status": "failed"}
        except RuntimeError:
            writer({"type": "error", "code": "MODEL_PROVIDER_UNAVAILABLE"})
            return {"execution_status": "failed"}
        except Exception as exc:
            logger.warning("chat_stream_failed", error_type=type(exc).__name__)
            writer({"type": "error", "code": "AI_PROVIDER_ERROR"})
            return {"execution_status": "failed"}

        final_text = "".join(answer)
        async with SessionFactory() as db:
            db.add(Message(conversation_id=conversation_id, role="assistant", content=final_text,
                           metadata_json={"model": model, "sources": sources_for(hits), "triage": triage,
                                          "ai_generated": llm_used, "llm_used": llm_used,
                                          **({"agents": agents} if agents else {})}))
            await db.commit()
        writer({"type": "done", "conversation_id": str(conversation_id), "sources": sources_for(hits),
                "model": model, "triage": triage, "llm_used": llm_used, "agents": agents})
        return {"execution_status": "completed"}

    async def unsupported(state: WorkflowState) -> dict[str, Any]:
        raise HTTPException(400, "Unsupported streaming AI task")

    graph = StateGraph(WorkflowState)
    graph.add_node("orchestrator", route)
    graph.add_node("stream_chat", stream_chat)
    graph.add_node("unsupported", unsupported)
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", next_node,
                                {"stream_chat": "stream_chat", "unsupported": "unsupported"})
    graph.add_edge("stream_chat", END)
    graph.add_edge("unsupported", END)
    return graph.compile(checkpointer=checkpointer)


def create_workflow(user: User, session: AsyncSession, checkpointer=None, service_token: str | None = None,
                    progress_callback=None):
    """Build a request-scoped graph; user/session stay outside serializable graph state."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError("LangGraph is required for AI task orchestration") from exc

    async def route(state: WorkflowState) -> dict[str, Any]:
        task, agent = resolve_agent(state["task"], state["user_role"], user.is_doctor)
        return {"task": task, "detected_intent": task.lower(), "selected_agent": agent,
                "execution_status": "running"}

    def next_agent(state: WorkflowState) -> str:
        return state["selected_agent"]

    async def patient_agent(state: WorkflowState) -> dict[str, Any]:
        response = await chat_service(ChatRequest(
            message=state["current_message"] or "", conversation_id=state.get("conversation_id"),
            patient_id=state.get("patient_id"), provider=state.get("provider"),
            use_rag=state.get("use_rag", True), use_llm=state.get("use_llm", True),
            thinking_mode=state.get("thinking_mode", False),
            available_specialties=state.get("available_specialties", []),
            document_ids=state.get("document_ids", []),
            authorized_context=state.get("authorized_context"),
        ), user, session, service_token, progress_callback)
        return {"final_response": response, "execution_status": "completed"}

    async def doctor_agent(state: WorkflowState) -> dict[str, Any]:
        response = await chat_service(ChatRequest(
            message=state["current_message"] or "", conversation_id=state.get("conversation_id"),
            patient_id=state.get("patient_id"), provider=state.get("provider"),
            use_rag=state.get("use_rag", True), use_llm=state.get("use_llm", True),
            thinking_mode=state.get("thinking_mode", False),
            available_specialties=state.get("available_specialties", []),
            document_ids=state.get("document_ids", []),
            authorized_context=state.get("authorized_context"),
        ), user, session, service_token, progress_callback)
        return {"final_response": response, "execution_status": "completed"}

    async def medical_rag_agent(state: WorkflowState) -> dict[str, Any]:
        result = await search_medical_knowledge({
            "query": state["current_message"] or "", "patient_id": state.get("patient_id"),
            "corpus": state.get("corpus", "all"),
        }, user, session)
        response = {"success": True, "data": result,
                    "metadata": {"retrieval": "hybrid_vector_fts_rrf_reranked" if provider.can_embed
                                 else "fts_keyword_reranked"}}
        return {"final_response": response, "retrieved_documents": result["answer_context"],
                "execution_status": "completed"}

    async def clinical_analysis_agent(state: WorkflowState) -> dict[str, Any]:
        patient_id = state.get("patient_id")
        if not patient_id:
            raise HTTPException(400, "patient_id is required for CLINICAL_ANALYSIS")
        response = await analyze_patient_context(
            state["current_message"] or "", patient_id, user, session)
        return {"final_response": response, "execution_status": "completed"}

    async def document_agent(state: WorkflowState) -> dict[str, Any]:
        task = state["task"]
        document_id = state.get("document_id")
        if not document_id:
            raise HTTPException(400, f"document_id is required for {task}")
        if task == "OCR_STATUS":
            result = await get_document_status({"document_id": document_id}, user, session)
            response = {"success": True, "data": result, "metadata": {}}
        elif task == "OCR_RESULT":
            result = await get_document_ocr_result({"document_id": document_id}, user, session)
            response = {"success": True, "data": result, "metadata": {}}
        else:
            response = await analyze_image(UUID(document_id), user, session, state.get("provider"))
        return {"final_response": response, "execution_status": "completed"}

    graph = StateGraph(WorkflowState)
    graph.add_node("orchestrator", route)
    graph.add_node("patient_agent", patient_agent)
    graph.add_node("doctor_agent", doctor_agent)
    graph.add_node("medical_rag_agent", medical_rag_agent)
    graph.add_node("clinical_analysis_agent", clinical_analysis_agent)
    graph.add_node("document_agent", document_agent)
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", next_agent, {
        "patient_agent": "patient_agent",
        "doctor_agent": "doctor_agent",
        "medical_rag_agent": "medical_rag_agent",
        "document_agent": "document_agent",
        "clinical_analysis_agent": "clinical_analysis_agent",
    })
    for node in ("patient_agent", "doctor_agent", "medical_rag_agent", "document_agent",
                 "clinical_analysis_agent"):
        graph.add_edge(node, END)
    return graph.compile(checkpointer=checkpointer)


async def execute_workflow(*, task: str, message: str | None, conversation_id: str | None,
                           patient_id: str | None, document_id: str | None, provider_name: str | None,
                           user: User, session: AsyncSession, checkpointer=None,
                           chat_options: dict[str, Any] | None = None,
                           service_token: str | None = None,
                           progress_callback=None,
                           corpus: str = "all") -> dict[str, Any]:
    normalized_task, _ = resolve_agent(task, user.role, user.is_doctor)
    if normalized_task in {"CHAT", "RAG", "CLINICAL_ANALYSIS"} and not message:
        raise HTTPException(400, f"message is required for {normalized_task}")
    if normalized_task == "CLINICAL_ANALYSIS" and patient_id is None:
        raise HTTPException(400, "patient_id is required for CLINICAL_ANALYSIS")
    workflow = create_workflow(user, session, checkpointer, service_token, progress_callback)
    options = chat_options or {}
    initial_state: WorkflowState = {
        "task": normalized_task,
        "user_id": str(user.id),
        "user_role": user.role,
        "conversation_id": conversation_id,
        "current_message": message,
        "conversation_history": [],
        "patient_id": patient_id,
        "document_id": document_id,
        "provider": provider_name,
        "use_rag": options.get("use_rag", True),
        "use_llm": options.get("use_llm", True),
        "thinking_mode": options.get("thinking_mode", False),
        "available_specialties": options.get("available_specialties", []),
        "document_ids": options.get("document_ids", []),
        "authorized_context": options.get("authorized_context"),
        "corpus": corpus,
        "tool_results": [],
        "retrieved_documents": [],
        "execution_status": "accepted",
        "error": None,
    }
    persistent_conversation = normalized_task == "CHAT" and conversation_id is not None and checkpointer is not None
    thread_id = workflow_thread_id(user.id, conversation_id) if persistent_conversation else str(uuid4())
    config = {"recursion_limit": 4, "configurable": {"thread_id": thread_id}}
    try:
        result = await workflow.ainvoke(initial_state, config=config, durability="exit")
        return result["final_response"]
    finally:
        if checkpointer is not None and not persistent_conversation:
            try:
                await checkpointer.adelete_thread(thread_id)
            except Exception as exc:
                # Checkpoint cleanup must not hide the task result or original failure.
                logger.warning("temporary_workflow_checkpoint_delete_failed",
                               error_type=type(exc).__name__)
