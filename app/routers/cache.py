"""Chunk cache status & purge routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.auth import require_token
from app.config import get_cache, get_config
from app.schemas import CacheClearResponse, CacheStatusResponse

router = APIRouter(prefix="/v1", tags=["Cache Management"], dependencies=[Depends(require_token)])


@router.get("/cache", response_model=CacheStatusResponse, summary="Inspect local chunk cache")
def get_cache_status() -> dict[str, object]:
    """Return local chunk cache status and stored entry count."""
    cfg = get_config()
    cache = get_cache(cfg)
    return {
        "enabled": cfg["cache_enabled"],
        "entries": cache.count() if cache is not None else 0,
    }


@router.delete("/cache", response_model=CacheClearResponse, summary="Purge all cached chunks")
def clear_cache() -> dict[str, int]:
    """Clear all locally cached chunk results."""
    cfg = get_config()
    cache = get_cache(cfg)
    cleared = cache.clear() if cache is not None else 0
    return {"cleared": cleared}
