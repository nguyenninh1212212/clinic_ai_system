from uuid import UUID

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.db.models import DoctorProfile, User
from app.db.session import get_session

bearer = HTTPBearer(auto_error=False)


async def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                       session: AsyncSession = Depends(get_session)) -> User:
    if not credentials:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = decode_access_token(credentials.credentials)
        subject = payload.get("sub")
        if payload.get("id") is not None and payload["id"] != subject:
            raise ValueError("JWT subject mismatch")
        if payload.get("tokenUse") not in (None, "ACCESS"):
            raise ValueError("Not an access token")
        user_id = UUID(subject)
        token_version = payload.get("ver", payload.get("authVersion", 0))
        if not isinstance(token_version, int) or token_version < 0:
            raise ValueError("Invalid token version")
    except (jwt.PyJWTError, ValueError, KeyError):
        raise HTTPException(401, "Invalid or expired access token", headers={"WWW-Authenticate": "Bearer"})
    user = await session.get(User, user_id)
    if not user or not user.active:
        raise HTTPException(401, "Account is inactive or missing")
    if token_version != user.token_version:
        raise HTTPException(401, "Access token has been revoked")
    if user.role == "STAFF" and user.staff_category == "DOCTOR":
        profile = await session.get(DoctorProfile, user.id)
        if not profile or profile.verification_status != "VERIFIED":
            raise HTTPException(403, "Doctor account is pending administrator verification")
    return user


def require_role(*roles: str):
    async def role_guard(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(403, "Insufficient permissions")
        return user
    return role_guard
