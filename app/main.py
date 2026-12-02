"""Private paper-proofreading FastAPI service powered by Gemini."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.extractors import chunk_text, extract_text
from app.gemini_client import GeminiError, proofread_chunks

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI(
    title="Thrax API",
    version="1.0.0",
    description="Personal localhost/private paper-proofreading API for .docx, .pdf, .tex, .md, and .txt files.",
)

_bearer = HTTPBearer(auto_error=False)
Dialect = Literal["en-US", "en-GB"]
Focus = Literal["academic", "standard", "concise", "grammar_only"]
TextFormat = Literal["plain", "txt", "md", "tex"]


def _config() -> dict[str, Any]:
    max_file_mb = max(1, int(os.getenv("MAX_FILE_MB", "10")))
    max_chunk_chars = max(500, int(os.getenv("MAX_CHUNK_CHARS", "12000")))
    max_text_chars = max(max_chunk_chars, int(os.getenv("MAX_TEXT_CHARS", "300000")))
    return {
        "api_token": os.getenv("API_TOKEN", "").strip(),
        "gemini_api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        "gemini_fallback_model": os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or None,
        "max_file_bytes": max_file_mb * 1024 * 1024,
        "max_chunk_chars": max_chunk_chars,
        "max_text_chars": max_text_chars,
    }


def require_token(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    expected = _config()["api_token"]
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


class ProofreadRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Paper text to proofread.")
    format: TextFormat = Field("plain", description="Source text format.")
    dialect: Dialect = Field("en-US", description="Target English dialect.")
    focus: Focus = Field("academic", description="Proofreading style focus.")
    style_rules: str | None = Field(None, max_length=4000, description="Optional custom style rules.")
    ignore_terms: list[str] = Field(default_factory=list, max_length=200, description="Protected terms not to flag.")
    include_chunks: bool = Field(False, description="Include chunked text in response for inline highlighting.")


def _normalize_ignore_terms(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    items = raw.replace("\n", ",").split(",") if isinstance(raw, str) else raw
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        term = item.strip()
        key = term.lower()
        if term and key not in seen:
            seen.add(key)
            cleaned.append(term)
        if len(cleaned) >= 200:
            break
    return cleaned


async def _read_and_extract_upload(file: UploadFile, cfg: dict[str, Any]) -> tuple[str, str]:
    """Validate upload byte size, extract readable text, and enforce max text limit."""
    max_bytes = cfg["max_file_bytes"]
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {max_bytes // (1024 * 1024)} MB limit.",
        )

    try:
        fmt, text = extract_text(file.filename or "", raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if len(text) > cfg["max_text_chars"]:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Extracted text exceeds limit of {cfg['max_text_chars']} characters.",
        )
    return fmt, text


async def _run_proofread(
    text: str,
    fmt: str,
    dialect: str,
    focus: str,
    *,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    include_chunks: bool = False,
) -> dict[str, Any]:
    cfg = _config()
    if not cfg["gemini_api_key"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server misconfigured: GEMINI_API_KEY is not set in .env.",
        )
    if len(text) > cfg["max_text_chars"]:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Extracted text exceeds limit of {cfg['max_text_chars']} characters.",
        )

    chunks = chunk_text(text, max_chars=cfg["max_chunk_chars"])
    try:
        result = await proofread_chunks(
            chunks,
            api_key=cfg["gemini_api_key"],
            model=cfg["gemini_model"],
            fallback_model=cfg["gemini_fallback_model"],
            fmt=fmt,
            dialect=dialect,
            focus=focus,
            style_rules=style_rules,
            ignore_terms=ignore_terms,
        )
    except GeminiError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    payload: dict[str, Any] = {
        "format": fmt,
        "dialect": dialect,
        "focus": focus,
        "char_count": len(text),
        "word_count": len(text.split()),
        **result,
    }
    if include_chunks:
        payload["chunks"] = chunks
    return payload


_UI_FILE = Path(__file__).with_name("static") / "index.html"


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(_UI_FILE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": _config()["gemini_model"]}


@app.post("/v1/extract", dependencies=[Depends(require_token)])
async def extract_file_preview(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract and chunk file text locally for preview without calling Gemini."""
    cfg = _config()
    fmt, text = await _read_and_extract_upload(file, cfg)
    chunks = chunk_text(text, max_chars=cfg["max_chunk_chars"])
    return {
        "filename": file.filename,
        "format": fmt,
        "char_count": len(text),
        "word_count": len(text.split()),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }


@app.post("/v1/proofread", dependencies=[Depends(require_token)])
async def proofread_text(body: ProofreadRequest) -> dict[str, Any]:
    cleaned = body.text.strip()
    if not cleaned:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Text must not be empty.")
    return await _run_proofread(
        cleaned,
        body.format,
        body.dialect,
        body.focus,
        style_rules=body.style_rules,
        ignore_terms=_normalize_ignore_terms(body.ignore_terms),
        include_chunks=body.include_chunks,
    )


@app.post("/v1/proofread/file", dependencies=[Depends(require_token)])
async def proofread_file(
    file: UploadFile = File(...),
    dialect: Dialect = Form("en-US"),
    focus: Focus = Form("academic"),
    style_rules: str | None = Form(None),
    ignore_terms: str = Form(""),
    include_chunks: bool = Form(False),
) -> dict[str, Any]:
    if style_rules is not None and len(style_rules) > 4000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="style_rules exceeds 4000 characters.")

    fmt, text = await _read_and_extract_upload(file, _config())
    result = await _run_proofread(
        text,
        fmt,
        dialect,
        focus,
        style_rules=style_rules,
        ignore_terms=_normalize_ignore_terms(ignore_terms),
        include_chunks=include_chunks,
    )
    result["filename"] = file.filename
    return result
