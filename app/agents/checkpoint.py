from uuid import UUID, uuid5


WORKFLOW_NAMESPACE = UUID("52e8a672-d647-4a4a-9c76-e041a59240a2")


def workflow_thread_id(user_id: UUID | str, conversation_id: UUID | str) -> str:
    """Create a stable, user-scoped checkpoint thread for one conversation."""
    return str(uuid5(WORKFLOW_NAMESPACE, f"{user_id}:{conversation_id}"))
