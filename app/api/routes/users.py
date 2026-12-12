from fastapi import APIRouter, Depends

from app.api.deps import current_user
from app.db.models import User

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me")
async def me(user: User = Depends(current_user)):
    return {"id": str(user.id), "email": user.email, "full_name": user.full_name, "role": user.role,
            "staff_category": user.staff_category}


@router.get("/me/permissions")
async def permissions(user: User = Depends(current_user)):
    role_permissions = {
        "PATIENT": ["chat", "rag_public", "documents_own", "vision_own", "appointments_own"],
        "STAFF_DOCTOR": ["chat", "rag_clinical", "documents_authorized", "vision_authorized", "appointments_manage"],
        "STAFF": ["chat", "rag_shared", "rag_private", "documents_own", "appointments_assigned"],
        "MANAGER": ["chat", "rag_shared", "rag_private", "documents_own", "appointments_assigned"],
        "ADMIN": ["chat", "rag_shared", "rag_private", "documents_own", "platform_admin"],
        "SUPER_ADMIN": ["chat", "rag_shared", "rag_private", "documents_own", "platform_admin"],
    }
    permission_key = "STAFF_DOCTOR" if user.is_doctor else user.role
    return {"success": True, "data": {"role": user.role, "staff_category": user.staff_category,
            "permissions": role_permissions.get(permission_key, [])}, "metadata": {}}
