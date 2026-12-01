"""Request guards for paid endpoints: API-key auth and per-client rate limits.

Both are FastAPI dependencies, attached per route:

    @router.post("", dependencies=[Depends(require_api_key),
                                   Depends(query_rate_limit)])
"""

import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Optional

from fastapi import Header, HTTPException, Request, status

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def auth_enabled() -> bool:
    key = get_settings().API_KEY
    return key is not None and bool(key.get_secret_value())


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")
) -> None:
    """Reject requests without the configured X-API-Key (if one is set)."""
    configured = get_settings().API_KEY
    if configured is None or not configured.get_secret_value():
        return  # auth disabled (local development)

    # Constant-time comparison so response timing does not leak the key.
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode(), configured.get_secret_value().encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "API-Key"},
        )


class RateLimiter:
    """Sliding-window limiter: at most N requests per client per 60 s.

    In-memory and per process. Clients are identified by IP address, so
    clients behind one proxy/NAT share a budget; with several app
    processes, each enforces its own limit.
    """

    WINDOW_SECONDS = 60.0
    MAX_TRACKED_CLIENTS = 10_000

    def __init__(self, name: str, limit: Callable[[], int]):
        self.name = name
        self._limit = limit
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def __call__(self, request: Request) -> None:
        limit = self._limit()
        if limit == 0:
            return  # disabled

        client = request.client.host if request.client else "unknown"
        now = time.monotonic()

        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] >= self.WINDOW_SECONDS:
                hits.popleft()

            if len(hits) >= limit:
                retry_after = int(self.WINDOW_SECONDS - (now - hits[0])) + 1
                logger.warning(
                    "rate_limited limiter=%s limit=%d", self.name, limit
                )
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Try again later.",
                    headers={"Retry-After": str(retry_after)},
                )

            hits.append(now)

            # Bound memory: forget clients idle for a full window.
            if len(self._hits) > self.MAX_TRACKED_CLIENTS:
                idle = [c for c, h in self._hits.items()
                        if now - h[-1] >= self.WINDOW_SECONDS]
                for c in idle:
                    del self._hits[c]


query_rate_limit = RateLimiter(
    "query", lambda: get_settings().RATE_LIMIT_QUERY_PER_MINUTE
)

upload_rate_limit = RateLimiter(
    "upload", lambda: get_settings().RATE_LIMIT_UPLOAD_PER_MINUTE
)
