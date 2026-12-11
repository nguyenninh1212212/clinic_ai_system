from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    conversation_id: str | None
    user_id: str
    user_role: str
    current_message: str | None
    conversation_history: list[dict[str, str]]
    detected_intent: str
    selected_agent: str
    tool_results: list[dict[str, Any]]
    retrieved_documents: list[dict[str, Any]]
    execution_status: str
    final_response: dict[str, Any]
    error: str | None
    task: str
    patient_id: str | None
    document_id: str | None
    provider: str | None
    use_rag: bool
    use_llm: bool
    thinking_mode: bool
    available_specialties: list[str]
    document_ids: list[str]
    authorized_context: str | None
    corpus: str
