from collections import defaultdict, deque
from time import monotonic

from fastapi import HTTPException, Request

_attempts: dict[str, deque[float]] = defaultdict(deque)
WINDOW_SECONDS = 60
MAX_AUTH_REQUESTS = 12


async def auth_rate_limit(request: Request) -> None:
    """Small single-process guard; production deployments must also rate-limit at the gateway."""
    ip = request.client.host if request.client else "unknown"
    key = f"{ip}:{request.url.path}"
    now = monotonic()
    events = _attempts[key]
    while events and events[0] < now - WINDOW_SECONDS:
        events.popleft()
    if len(events) >= MAX_AUTH_REQUESTS:
        raise HTTPException(429, "Too many authentication requests; try again later")
    events.append(now)
