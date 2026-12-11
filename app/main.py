from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from sqlalchemy import text
from uuid import UUID, uuid4
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import engine
from app.db.connection import to_psycopg_conninfo
from app.api.routes import admin, appointments, auth, chat, internal_users, orchestration, rag, vision, users
from app.modules import documents
from app.db.models import AuditEvent
from app.db.session import SessionFactory
from app.core.security import decode_access_token
from app.infrastructure.cache import close_cache

settings = get_settings()
configure_logging(settings.log_level)
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    secret = settings.jwt_secret.get_secret_value()
    if settings.environment.lower() == "production" and (len(secret) < 32 or "replace" in secret.lower() or "development" in secret.lower()):
        raise RuntimeError("Set a strong random JWT_SECRET before production startup")
    checkpoint_pool = None
    try:
        if settings.workflow_checkpoint_enabled:
            database_url = to_psycopg_conninfo(settings.database_url.get_secret_value())
            checkpoint_pool = AsyncConnectionPool(
                conninfo=database_url,
                min_size=1,
                max_size=settings.workflow_checkpoint_pool_size,
                open=False,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
            await checkpoint_pool.open()
            checkpointer = AsyncPostgresSaver(
                checkpoint_pool, serde=JsonPlusSerializer(allowed_msgpack_modules=[]))
            await checkpointer.setup()
            application.state.workflow_checkpointer = checkpointer
        else:
            application.state.workflow_checkpointer = None
        logger.info("application_started", environment=settings.environment)
        yield
    finally:
        if checkpoint_pool is not None:
            await checkpoint_pool.close()
        await close_cache()
        await engine.dispose()
        logger.info("application_stopped")


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware,
                   allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
                   allow_credentials=False, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["Authorization", "Content-Type", "X-Request-ID"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid4()))[:100]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    if request.url.path == "/api/v1/health":
        return response
    actor_id = None
    authorization = request.headers.get("Authorization", "")
    if authorization.lower().startswith("bearer "):
        try:
            actor_claim = decode_access_token(authorization[7:]).get("sub")
            actor_id = UUID(actor_claim) if actor_claim else None
        except Exception:
            pass
    try:
        async with SessionFactory() as session:
            session.add(AuditEvent(actor_id=actor_id, action=f"{request.method} {request.url.path}"[:200],
                                   resource_id=request.url.path.rstrip("/").split("/")[-1][:100] or None,
                                   status_code=response.status_code, request_id=request_id,
                                   client_ip=request.client.host if request.client else None))
            await session.commit()
    except Exception as exc:
        logger.warning("audit_write_failed", error_type=type(exc).__name__, request_id=request_id)
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
    return JSONResponse(status_code=exc.status_code, headers=exc.headers,
                        content={"success": False, "error": {"code": f"HTTP_{exc.status_code}",
                        "message": detail, "request_id": getattr(request.state, "request_id", None)}})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"success": False, "error": {
        "code": "VALIDATION_ERROR", "message": "Request validation failed.",
        "request_id": getattr(request.state, "request_id", None)}})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_request_error", path=request.url.path, error_type=type(exc).__name__)
    return JSONResponse(status_code=500, content={"success": False, "error": {
        "code": "INTERNAL_ERROR", "message": "An unexpected error occurred.",
        "request_id": getattr(request.state, "request_id", None)}})


@app.get("/api/v1/health", tags=["system"])
async def health() -> dict[str, object]:
    """Readiness probe: confirms that the application can reach PostgreSQL."""
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
    return {"success": True, "data": {"status": "ok"}, "metadata": {}}


for router in (auth.router, users.router, chat.router, rag.router, documents.router,
               vision.router, appointments.router, orchestration.router, admin.router, internal_users.router):
    app.include_router(router, prefix=settings.api_v1_prefix)
