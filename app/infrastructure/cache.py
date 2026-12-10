import json
import logging
from typing import Any

from redis.asyncio import Redis

from app.core.config import get_settings

logger = logging.getLogger(__name__)
_client: Redis | None = None


def _redis() -> Redis | None:
    global _client
    url = get_settings().redis_url.strip()
    if not url:
        return None
    if _client is None:
        _client = Redis.from_url(url, decode_responses=True, socket_connect_timeout=1, socket_timeout=1)
    return _client


async def get_json(key: str) -> Any | None:
    client = _redis()
    if client is None:
        return None
    try:
        value = await client.get(key)
        return json.loads(value) if value else None
    except Exception as exc:
        logger.warning("redis_cache_read_failed", extra={"key": key, "error_type": type(exc).__name__})
        return None


async def set_json(key: str, value: Any, ttl_seconds: int) -> None:
    client = _redis()
    if client is None:
        return
    try:
        await client.set(key, json.dumps(value, ensure_ascii=False, separators=(",", ":")), ex=ttl_seconds)
    except Exception as exc:
        logger.warning("redis_cache_write_failed", extra={"key": key, "error_type": type(exc).__name__})


async def invalidate(key: str) -> None:
    client = _redis()
    if client is None:
        return
    try:
        await client.delete(key)
    except Exception as exc:
        logger.warning("redis_cache_invalidation_failed", extra={"key": key, "error_type": type(exc).__name__})


async def rag_corpus_version() -> int:
    client = _redis()
    if client is None:
        return 0
    try:
        value = await client.get("ai:rag:corpus-version")
        return int(value or 0)
    except Exception as exc:
        logger.warning("redis_rag_version_read_failed", extra={"error_type": type(exc).__name__})
        return 0


async def invalidate_rag_corpus() -> None:
    client = _redis()
    if client is None:
        return
    try:
        await client.incr("ai:rag:corpus-version")
        await client.expire("ai:rag:corpus-version", 86400)
    except Exception as exc:
        logger.warning("redis_rag_version_update_failed", extra={"error_type": type(exc).__name__})


async def close_cache() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
