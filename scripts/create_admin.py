import asyncio
import os

from sqlalchemy import select

from app.core.security import hash_password
from app.db.models import User
from app.db.session import SessionFactory, engine


async def main() -> None:
    email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    password = os.environ.get("ADMIN_PASSWORD", "")
    name = os.environ.get("ADMIN_NAME", "Platform Administrator")
    if not email or len(password) < 12:
        raise SystemExit("Set ADMIN_EMAIL and an ADMIN_PASSWORD of at least 12 characters.")
    async with SessionFactory() as session:
        user = await session.scalar(select(User).where(User.email == email))
        if user and user.role != "ADMIN":
            raise SystemExit("That email belongs to a non-admin account; refusing role escalation.")
        if not user:
            user = User(email=email, full_name=name, password_hash=hash_password(password), role="ADMIN")
            session.add(user)
        else:
            user.password_hash = hash_password(password)
            user.active = True
        await session.commit()
    await engine.dispose()
    print(f"Administrator account provisioned: {email}")


if __name__ == "__main__":
    asyncio.run(main())
