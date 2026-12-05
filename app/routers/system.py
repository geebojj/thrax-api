"""System, health, and Web UI routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.config import get_config
from app.schemas import HealthResponse

router = APIRouter(tags=["System & UI"])

_UI_FILE = Path(__file__).resolve().parent.parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    """Serve the interactive Thrax Studio Web UI."""
    return FileResponse(_UI_FILE)


@router.get("/health", response_model=HealthResponse, summary="Server health & active model config")
def health() -> dict[str, object]:
    """Return server status, configured Gemini models, and cache status."""
    cfg = get_config()
    return {
        "status": "ok",
        "model": cfg["gemini_model"],
        "fallback_model": cfg["gemini_fallback_model"],
        "cache_enabled": cfg["cache_enabled"],
    }
