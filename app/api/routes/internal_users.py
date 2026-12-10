import secrets
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import AliasChoices, BaseModel, EmailStr, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.models import DoctorProfile, PatientProfile, User
from app.db.session import get_session

router = APIRouter(prefix="/internal/users", tags=["internal user sync"])


class UserSyncRequest(BaseModel):
    email: EmailStr | None = None
    full_name: str = Field(min_length=1, max_length=200,
                           validation_alias=AliasChoices("full_name", "fullName"))
    role: Literal["PATIENT", "DOCTOR", "STAFF", "ADMIN", "USER", "MANAGER", "SUPER_ADMIN"]
    staff_category: Literal["DOCTOR", "MEDICAL_STAFF"] = Field(
        default="MEDICAL_STAFF", validation_alias=AliasChoices("staff_category", "staffCategory"))
    account_type: Literal["PATIENT", "DOCTOR", "STAFF", "USER"] | None = Field(
        default=None, validation_alias=AliasChoices("account_type", "accountType"))
    active: bool = Field(default=True, validation_alias=AliasChoices("active", "isActive"))
    token_version: int = Field(default=0, ge=0,
                               validation_alias=AliasChoices("token_version", "authVersion", "auth_version"))
    doctor_verification_status: Literal["PENDING", "VERIFIED", "REJECTED"] = "VERIFIED"
    specialty: str | None = Field(default=None, max_length=200)
    license_number: str | None = Field(default=None, max_length=100)


@router.put("/{user_id}")
async def sync_user(user_id: UUID, body: UserSyncRequest,
                    x_service_token: str | None = Header(default=None),
                    session: AsyncSession = Depends(get_session)) -> dict[str, str | bool]:
    configured = get_settings().user_sync_secret
    service_secret = configured.get_secret_value().strip() if configured else ""
    if not service_secret:
        raise HTTPException(404, "User sync is disabled")
    if not secrets.compare_digest(x_service_token or "", service_secret):
        raise HTTPException(401, "Invalid service credentials")

    source_role = body.role.upper()
    account_type = (body.account_type or "").upper()
    staff_category = body.staff_category
    if account_type == "PATIENT" or source_role == "USER":
        role = "PATIENT"
    elif account_type == "DOCTOR" or source_role == "DOCTOR":
        role = "STAFF"
        staff_category = "DOCTOR"
    elif source_role in {"STAFF", "MANAGER"} and body.staff_category == "DOCTOR":
        role = "STAFF"
        staff_category = "DOCTOR"
    elif source_role in {"ADMIN", "SUPER_ADMIN"}:
        role = source_role
        staff_category = "MEDICAL_STAFF"
    else:
        role = "STAFF"
        staff_category = body.staff_category

    user = await session.get(User, user_id)
    email = str(body.email).strip().lower() if body.email else f"account-{user_id}@synced.invalid"
    email_owner = await session.scalar(select(User).where(User.email == email))
    if email_owner and email_owner.id != user_id:
        raise HTTPException(409, "Email is already linked to another user")

    if user is None:
        user = User(id=user_id, email=email, full_name=body.full_name.strip(),
                    password_hash=hash_password(secrets.token_urlsafe(48)), role=role,
                    staff_category=staff_category,
                    active=body.active, token_version=body.token_version)
        session.add(user)
    else:
        user.email = email
        user.full_name = body.full_name.strip()
        user.role = role
        user.staff_category = staff_category
        user.active = body.active
        user.token_version = body.token_version

    if role == "PATIENT" and await session.get(PatientProfile, user_id) is None:
        session.add(PatientProfile(user_id=user_id))
    if role == "STAFF" and staff_category == "DOCTOR":
        profile = await session.get(DoctorProfile, user_id)
        if profile is None:
            profile = DoctorProfile(user_id=user_id)
            session.add(profile)
        profile.verification_status = body.doctor_verification_status
        profile.specialty = body.specialty
        profile.license_number = body.license_number

    await session.commit()
    return {"success": True, "user_id": str(user_id), "active": body.active}
