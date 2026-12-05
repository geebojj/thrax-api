"""Environment configuration and cache factory for Thrax API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.cache import ChunkCache

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def get_config() -> dict[str, Any]:
    """Read runtime limits, credentials, and cache options from environment variables."""
    max_file_mb = max(1, int(os.getenv("MAX_FILE_MB", "10")))
    max_chunk_chars = max(500, int(os.getenv("MAX_CHUNK_CHARS", "12000")))
    max_text_chars = max(max_chunk_chars, int(os.getenv("MAX_TEXT_CHARS", "300000")))
    default_cache = str(Path(__file__).resolve().parent.parent / ".thrax_cache.sqlite3")
    cache_enabled = os.getenv("CACHE_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
    cache_ttl_hours = max(0.0, float(os.getenv("CACHE_TTL_HOURS", "168")))
    return {
        "api_token": os.getenv("API_TOKEN", "").strip(),
        "gemini_api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        "gemini_fallback_model": os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or None,
        "max_file_bytes": max_file_mb * 1024 * 1024,
        "max_chunk_chars": max_chunk_chars,
        "max_text_chars": max_text_chars,
        "cache_enabled": cache_enabled,
        "cache_path": os.getenv("CACHE_PATH", "").strip() or default_cache,
        "cache_ttl_hours": cache_ttl_hours,
    }


def get_cache(cfg: dict[str, Any]) -> ChunkCache | None:
    """Return a configured ChunkCache instance, or None when caching is disabled."""
    if not cfg["cache_enabled"]:
        return None
    ttl_s = cfg["cache_ttl_hours"] * 3600.0 if cfg["cache_ttl_hours"] > 0 else None
    return ChunkCache(cfg["cache_path"], ttl_seconds=ttl_s)
