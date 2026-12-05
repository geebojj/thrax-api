"""Environment configuration and singleton cache factory for Thrax API."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.cache import ChunkCache

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@lru_cache(maxsize=8)
def _cached_chunk_cache(db_path: str, ttl_seconds: float | None, max_entries: int | None) -> ChunkCache:
    return ChunkCache(db_path, ttl_seconds=ttl_seconds, max_entries=max_entries)


def get_config() -> dict[str, Any]:
    """Read runtime limits, credentials, security, and cache options from environment variables."""
    max_file_mb = _env_int("MAX_FILE_MB", 10, minimum=1)
    max_chunk_chars = _env_int("MAX_CHUNK_CHARS", 12000, minimum=500)
    max_text_chars = max(max_chunk_chars, _env_int("MAX_TEXT_CHARS", 300000, minimum=500))
    default_cache = str(Path(__file__).resolve().parent.parent / ".thrax_cache.sqlite3")
    cors_raw = os.getenv("CORS_ORIGINS", "")
    cors_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()]
    return {
        "api_token": os.getenv("API_TOKEN", "").strip(),
        "gemini_api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
        "gemini_fallback_model": os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or None,
        "max_file_bytes": max_file_mb * 1024 * 1024,
        "max_docx_uncompressed_bytes": _env_int("MAX_DOCX_UNCOMPRESSED_MB", 32, minimum=1) * 1024 * 1024,
        "max_chunk_chars": max_chunk_chars,
        "max_text_chars": max_text_chars,
        "cache_enabled": _env_bool("CACHE_ENABLED", True),
        "cache_path": os.getenv("CACHE_PATH", "").strip() or default_cache,
        "cache_ttl_hours": _env_float("CACHE_TTL_HOURS", 168.0, minimum=0.0),
        "cache_max_entries": _env_int("CACHE_MAX_ENTRIES", 5000, minimum=0),
        "rate_limit_rpm": _env_int("RATE_LIMIT_RPM", 60, minimum=0),
        "max_concurrent_proofreads": _env_int("MAX_CONCURRENT_PROOFREADS", 4, minimum=1),
        "allow_client_gemini_key": _env_bool("ALLOW_CLIENT_GEMINI_KEY", True),
        "trust_proxy_headers": _env_bool("TRUST_PROXY_HEADERS", False),
        "cors_origins": cors_origins,
    }


def get_cache(cfg: dict[str, Any]) -> ChunkCache | None:
    """Return a cached ChunkCache instance, or None when caching is disabled."""
    if not cfg["cache_enabled"]:
        return None
    ttl_s = cfg["cache_ttl_hours"] * 3600.0 if cfg["cache_ttl_hours"] > 0 else None
    max_entries = cfg["cache_max_entries"] if cfg["cache_max_entries"] > 0 else None
    db_path = str(Path(cfg["cache_path"]).resolve())
    return _cached_chunk_cache(db_path, ttl_s, max_entries)
