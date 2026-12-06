import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import LoginRequest, RefreshRequest, TokenResponse, UserCreate, UserPublic
from app.core.config import get_settings
from app.core.security import create_access_token, hash_password, verify_password
from app.core.rate_limit import auth_rate_limit
from app.db.models import DoctorProfile, PatientProfile, RefreshSession, User
from app.db.session import get_session

router = APIRouter(prefix="/auth", tags=["authentication"])


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def issue_tokens(user: User, session: AsyncSession) -> TokenResponse:
    settings = get_settings()
    refresh = secrets.token_urlsafe(48)
    session.add(RefreshSession(user_id=user.id, token_hash=token_hash(refresh),
                               expires_at=datetime.now(timezone.utc) + timedelta(days=14),
                               token_version=user.token_version))
    await session.commit()
    return TokenResponse(access_token=create_access_token(user.id, user.role, user.token_version),
                         expires_in=settings.jwt_expiry_minutes * 60, refresh_token=refresh, user=user)


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(auth_rate_limit)])
async def register(body: UserCreate, session: AsyncSession = Depends(get_session)):
    role = body.role.upper()
    if role not in {"PATIENT", "DOCTOR"}:
        raise HTTPException(400, "Self-registration is limited to patient accounts")
    if role == "DOCTOR":
        invite = get_settings().doctor_invite_code
        if not invite or not body.invite_code or not hmac.compare_digest(
            invite.get_secret_value(), body.invite_code
        ):
            raise HTTPException(403, "A valid doctor invitation is required")
    existing = await session.scalar(select(User.id).where(User.email == body.email.lower()))
    if existing:
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=body.email.lower(), full_name=body.full_name.strip(),
                password_hash=hash_password(body.password), role="STAFF" if role == "DOCTOR" else role,
                staff_category="DOCTOR" if role == "DOCTOR" else "MEDICAL_STAFF")
    session.add(user)
    await session.flush()
    if role == "PATIENT":
        session.add(PatientProfile(user_id=user.id))
    else:
        session.add(DoctorProfile(user_id=user.id, verification_status="PENDING"))
    return await issue_tokens(user, session)


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(auth_rate_limit)])
async def login(body: LoginRequest, session: AsyncSession = Depends(get_session)):
    user = await session.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not user.active or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    return await issue_tokens(user, session)


@router.post("/refresh", response_model=TokenResponse, dependencies=[Depends(auth_rate_limit)])
async def refresh(body: RefreshRequest, session: AsyncSession = Depends(get_session)):
    token = body.refresh_token
    digest = token_hash(token)
    record = await session.scalar(select(RefreshSession).where(RefreshSession.token_hash == digest,
                                                               RefreshSession.revoked.is_(False)))
    now = datetime.now(timezone.utc)
    if not record or record.expires_at <= now:
        raise HTTPException(401, "Invalid or expired refresh token")
    user = await session.get(User, record.user_id)
    if not user or not user.active:
        raise HTTPException(401, "Account is inactive")
    if record.token_version != user.token_version:
        raise HTTPException(401, "Refresh token has been revoked")
    record.revoked = True
    await session.flush()
    return await issue_tokens(user, session)


@router.post("/logout", dependencies=[Depends(auth_rate_limit)])
async def logout(body: RefreshRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    token = body.refresh_token
    record = await session.scalar(select(RefreshSession).where(
        RefreshSession.user_id == user.id, RefreshSession.token_hash == token_hash(token)))
    if record:
        record.revoked = True
    user.token_version += 1
    await session.commit()
    return {"success": True, "data": {"logged_out": True}, "metadata": {}}


@router.get("/me", response_model=UserPublic)
async def me(user: User = Depends(current_user)):
    return user
