"""Bearer token authentication and IP rate limiting for Thrax API."""

from __future__ import annotations

import hmac
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_config

_bearer = HTTPBearer(auto_error=False)
_RATE_LOCK = threading.Lock()
_REQUEST_LOG: dict[str, deque[float]] = {}
_WINDOW_SECONDS = 60.0
_MAX_TRACKED_IPS = 4096


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters (intended for tests)."""
    with _RATE_LOCK:
        _REQUEST_LOG.clear()


def _client_ip(request: Request, *, trust_proxy: bool) -> str:
    if trust_proxy:
        fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if fwd:
            return fwd
    return request.client.host if request.client else "unknown"


def enforce_rate_limit(request: Request, *, rpm: int, trust_proxy: bool) -> None:
    """Apply a sliding 60-second per-IP request limit when `rpm > 0`."""
    if rpm <= 0:
        return
    ip = _client_ip(request, trust_proxy=trust_proxy)
    now = time.monotonic()
    cutoff = now - _WINDOW_SECONDS

    with _RATE_LOCK:
        bucket = _REQUEST_LOG.get(ip)
        if bucket is None:
            if len(_REQUEST_LOG) >= _MAX_TRACKED_IPS:
                stale = [k for k, dq in _REQUEST_LOG.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del _REQUEST_LOG[k]
                if len(_REQUEST_LOG) >= _MAX_TRACKED_IPS:
                    _REQUEST_LOG.pop(next(iter(_REQUEST_LOG)))
            bucket = deque()
            _REQUEST_LOG[ip] = bucket

        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= rpm:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Try again shortly.",
                headers={"Retry-After": "60"},
            )
        bucket.append(now)


def require_token(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    """Enforce rate limit and validate Bearer token using constant-time comparison."""
    cfg = get_config()
    enforce_rate_limit(request, rpm=cfg["rate_limit_rpm"], trust_proxy=cfg["trust_proxy_headers"])

    expected = cfg["api_token"]
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server misconfigured: API_TOKEN is not set in .env.",
        )
    if creds is None or creds.scheme.lower() != "bearer" or not hmac.compare_digest(creds.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
