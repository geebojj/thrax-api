"""Private paper-proofreading FastAPI service powered by Gemini."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_config
from app.gemini_client import iter_proofread_chunks, proofread_chunks
from app.routers import apply, cache, extract, proofread, system

_OPENAPI_TAGS = [
    {
        "name": "Proofreading",
        "description": "Batch and SSE-streaming paper proofreading with Gemini retries, model fallback, and cross-chunk consistency.",
    },
    {
        "name": "Patch & Export",
        "description": "Apply accepted edits to raw text or uploaded .docx, .tex, .md, .txt, and .pdf files.",
    },
    {
        "name": "Document Extraction",
        "description": "Zero-LLM local text extraction and paragraph-aware chunk inspection.",
    },
    {
        "name": "Cache Management",
        "description": "Inspect or clear the local SQLite chunk cache.",
    },
    {
        "name": "System & UI",
        "description": "Server health checks and the Thrax Studio Web UI.",
    },
]

app = FastAPI(
    title="Thrax API",
    version="2.0.0",
    description="Personal localhost/private paper-proofreading API for .docx, .pdf, .tex, .md, and .txt files.",
    openapi_tags=_OPENAPI_TAGS,
)

_cors_origins = get_config()["cors_origins"]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Gemini-Key"],
        expose_headers=["Content-Disposition", "X-Applied-Count", "X-Skipped-Count"],
    )


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


app.include_router(proofread.router)
app.include_router(apply.router)
app.include_router(extract.router)
app.include_router(cache.router)
app.include_router(system.router)

__all__ = ["app", "iter_proofread_chunks", "proofread_chunks"]
