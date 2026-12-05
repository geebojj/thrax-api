"""System, health, favicon, and Web UI routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, Response

from app.config import get_config
from app.schemas import HealthResponse

router = APIRouter(tags=["System & UI"])

_UI_FILE = Path(__file__).resolve().parent.parent / "static" / "index.html"
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="4" fill="#171513"/>'
    '<text x="16" y="22" text-anchor="middle" font-family="Georgia,serif" '
    'font-size="19" font-weight="bold" fill="#F5F1E8">Θ</text>'
    "</svg>"
)


@router.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    """Serve the interactive Thrax Studio Web UI."""
    return FileResponse(_UI_FILE)


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Serve inline Θ favicon to avoid browser 404 log noise."""
    return Response(
        content=_FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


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
