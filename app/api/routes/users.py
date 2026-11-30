from fastapi import APIRouter, Depends

from app.api.deps import current_user
from app.db.models import User

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me")
async def me(user: User = Depends(current_user)):
    return {"id": str(user.id), "email": user.email, "full_name": user.full_name, "role": user.role}


@router.get("/me/permissions")
async def permissions(user: User = Depends(current_user)):
    role_permissions = {
        "PATIENT": ["chat", "rag_public", "documents_own", "vision_own", "appointments_own"],
        "DOCTOR": ["chat", "rag_clinical", "documents_authorized", "vision_authorized", "appointments_manage"],
        "STAFF": ["appointments_assigned"],
        "ADMIN": ["platform_admin"],
    }
    return {"success": True, "data": {"role": user.role,
            "permissions": role_permissions.get(user.role, [])}, "metadata": {}}
