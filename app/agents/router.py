from fastapi import HTTPException


TASK_AGENTS = {
    "CHAT": "patient_agent",
    "RAG": "medical_rag_agent",
    "OCR_STATUS": "document_agent",
    "OCR_RESULT": "document_agent",
    "VISION": "document_agent",
    "CLINICAL_ANALYSIS": "clinical_analysis_agent",
}


def resolve_agent(task: str, user_role: str, is_doctor: bool = False) -> tuple[str, str]:
    """Route only from the validated task and authenticated role; no LLM call."""
    normalized_task = task.strip().upper()
    try:
        agent = TASK_AGENTS[normalized_task]
    except KeyError as exc:
        raise HTTPException(400, "Unsupported AI task") from exc

    if normalized_task == "CLINICAL_ANALYSIS" and not (is_doctor or user_role in {"ADMIN", "SUPER_ADMIN"}):
        raise HTTPException(403, "Clinical analysis is available only to doctors and admins")

    if normalized_task == "CHAT":
        agent = "patient_agent" if user_role == "PATIENT" else "doctor_agent"
    return normalized_task, agent
