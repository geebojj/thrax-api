"""Private paper-proofreading FastAPI service powered by Gemini."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.cache import ChunkCache
from app.consistency import finalize_results
from app.extractors import (
    SUPPORTED_EXTENSIONS,
    chunk_text,
    decode_text,
    extract_pdf_text,
    extract_text,
)
from app.gemini_client import GeminiError, iter_proofread_chunks, proofread_chunks
from app.patcher import apply_edits_to_docx, apply_edits_to_text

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


def _get_cache(cfg: dict[str, Any]) -> ChunkCache | None:
    if not cfg["cache_enabled"]:
        return None
    ttl_s = cfg["cache_ttl_hours"] * 3600.0 if cfg["cache_ttl_hours"] > 0 else None
    return ChunkCache(cfg["cache_path"], ttl_seconds=ttl_s)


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
    use_cache: bool = Field(True, description="Reuse cached chunk results when unchanged.")


class EditItem(BaseModel):
    original: str = Field(..., min_length=1, description="Exact original text snippet to replace.")
    suggestion: str = Field(..., description="Replacement text.")
    chunk: int | None = Field(None, ge=1, description="Optional 1-based chunk index hint.")


class ApplyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Source text to patch.")
    edits: list[EditItem] = Field(default_factory=list, max_length=1000, description="Accepted edits to apply.")


_EDITS_ADAPTER = TypeAdapter(list[EditItem])
_DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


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


async def _read_upload_bytes(file: UploadFile, cfg: dict[str, Any]) -> bytes:
    """Read an uploaded file enforcing the configured byte limit."""
    max_bytes = cfg["max_file_bytes"]
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {max_bytes // (1024 * 1024)} MB limit.",
        )
    return raw


async def _read_and_extract_upload(file: UploadFile, cfg: dict[str, Any]) -> tuple[str, str]:
    """Validate upload byte size, extract readable text, and enforce max text limit."""
    raw = await _read_upload_bytes(file, cfg)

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


def _content_disposition_for(filename: str | None, ext: str) -> str:
    """Build a safe Content-Disposition attachment header for revised downloads."""
    raw_stem = Path(filename or "paper").stem
    clean_stem = re.sub(r'[\x00-\x1f"\\/;]+', "", raw_stem).strip() or "paper"
    out_ext = ".txt" if ext == ".pdf" else ext
    revised = f"{clean_stem}-revised{out_ext}"
    ascii_name = revised.encode("ascii", "ignore").decode("ascii").strip() or f"paper-revised{out_ext}"
    if ascii_name == revised:
        return f'attachment; filename="{ascii_name}"'
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(revised)}"


def _prepare_proofread(text: str, *, use_cache: bool) -> tuple[dict[str, Any], list[str], ChunkCache | None]:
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
    cache = _get_cache(cfg) if use_cache else None
    return cfg, chunks, cache


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _run_proofread(
    text: str,
    fmt: str,
    dialect: str,
    focus: str,
    *,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    include_chunks: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    cfg, chunks, cache = _prepare_proofread(text, use_cache=use_cache)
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
            cache=cache,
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


def _stream_proofread(
    text: str,
    fmt: str,
    dialect: str,
    focus: str,
    *,
    filename: str | None = None,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    include_chunks: bool = False,
    use_cache: bool = True,
) -> StreamingResponse:
    cfg, chunks, cache = _prepare_proofread(text, use_cache=use_cache)
    base_meta: dict[str, Any] = {
        "format": fmt,
        "dialect": dialect,
        "focus": focus,
        "char_count": len(text),
        "word_count": len(text.split()),
    }
    if filename is not None:
        base_meta["filename"] = filename

    async def event_stream():
        start_payload: dict[str, Any] = {
            **base_meta,
            "chunk_count": len(chunks),
            "model": cfg["gemini_model"],
        }
        if include_chunks:
            start_payload["chunks"] = chunks
        yield _sse_event("start", start_payload)

        all_issues: list[dict[str, Any]] = []
        summaries: list[str] = []
        active_model = cfg["gemini_model"]
        cache_hits = 0

        try:
            async for event in iter_proofread_chunks(
                chunks,
                api_key=cfg["gemini_api_key"],
                model=cfg["gemini_model"],
                fallback_model=cfg["gemini_fallback_model"],
                fmt=fmt,
                dialect=dialect,
                focus=focus,
                style_rules=style_rules,
                ignore_terms=ignore_terms,
                cache=cache,
            ):
                active_model = event["model_used"]
                if event["cached"]:
                    cache_hits += 1
                if event["summary"]:
                    summaries.append(event["summary"])
                all_issues.extend(event["issues"])
                yield _sse_event("chunk", event)
        except asyncio.CancelledError:
            return
        except GeminiError as exc:
            yield _sse_event("error", {"detail": str(exc)})
            return

        final_issues, consistency_issues, final_summary = finalize_results(
            chunks,
            summaries,
            all_issues,
            dialect=dialect,
            ignore_terms=ignore_terms,
        )
        if consistency_issues:
            yield _sse_event("consistency", {"issues": consistency_issues})

        done_payload: dict[str, Any] = {
            **base_meta,
            "model_used": active_model,
            "chunks_processed": len(chunks),
            "cache_hits": cache_hits,
            "issue_count": len(final_issues),
            "summary": final_summary,
            "issues": final_issues,
        }
        if include_chunks:
            done_payload["chunks"] = chunks
        yield _sse_event("done", done_payload)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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


@app.get("/v1/cache", dependencies=[Depends(require_token)])
def get_cache_status() -> dict[str, Any]:
    """Return local chunk cache status and stored entry count."""
    cfg = _config()
    cache = _get_cache(cfg)
    return {
        "enabled": cfg["cache_enabled"],
        "entries": cache.count() if cache is not None else 0,
    }


@app.delete("/v1/cache", dependencies=[Depends(require_token)])
def clear_cache() -> dict[str, Any]:
    """Clear all locally cached chunk results."""
    cfg = _config()
    cache = _get_cache(cfg)
    cleared = cache.clear() if cache is not None else 0
    return {"cleared": cleared}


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
        use_cache=body.use_cache,
    )


@app.post("/v1/proofread/stream", dependencies=[Depends(require_token)])
async def proofread_text_stream(body: ProofreadRequest) -> StreamingResponse:
    """Stream chunk-by-chunk proofreading progress and issues via SSE."""
    cleaned = body.text.strip()
    if not cleaned:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Text must not be empty.")
    return _stream_proofread(
        cleaned,
        body.format,
        body.dialect,
        body.focus,
        style_rules=body.style_rules,
        ignore_terms=_normalize_ignore_terms(body.ignore_terms),
        include_chunks=body.include_chunks,
        use_cache=body.use_cache,
    )


async def _extract_proofread_file(file: UploadFile, style_rules: str | None) -> tuple[str, str]:
    if style_rules is not None and len(style_rules) > 4000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="style_rules exceeds 4000 characters.")
    return await _read_and_extract_upload(file, _config())


@app.post("/v1/proofread/file", dependencies=[Depends(require_token)])
async def proofread_file(
    file: UploadFile = File(...),
    dialect: Dialect = Form("en-US"),
    focus: Focus = Form("academic"),
    style_rules: str | None = Form(None),
    ignore_terms: str = Form(""),
    include_chunks: bool = Form(False),
    use_cache: bool = Form(True),
) -> dict[str, Any]:
    fmt, text = await _extract_proofread_file(file, style_rules)
    result = await _run_proofread(
        text,
        fmt,
        dialect,
        focus,
        style_rules=style_rules,
        ignore_terms=_normalize_ignore_terms(ignore_terms),
        include_chunks=include_chunks,
        use_cache=use_cache,
    )
    result["filename"] = file.filename
    return result


@app.post("/v1/proofread/file/stream", dependencies=[Depends(require_token)])
async def proofread_file_stream(
    file: UploadFile = File(...),
    dialect: Dialect = Form("en-US"),
    focus: Focus = Form("academic"),
    style_rules: str | None = Form(None),
    ignore_terms: str = Form(""),
    include_chunks: bool = Form(False),
    use_cache: bool = Form(True),
) -> StreamingResponse:
    """Stream chunk-by-chunk file proofreading progress and issues via SSE."""
    fmt, text = await _extract_proofread_file(file, style_rules)
    return _stream_proofread(
        text,
        fmt,
        dialect,
        focus,
        filename=file.filename,
        style_rules=style_rules,
        ignore_terms=_normalize_ignore_terms(ignore_terms),
        include_chunks=include_chunks,
        use_cache=use_cache,
    )


@app.post("/v1/apply", dependencies=[Depends(require_token)])
async def apply_edits_text(body: ApplyRequest) -> dict[str, Any]:
    """Apply accepted proofreading edits to raw text without calling Gemini."""
    cfg = _config()
    if len(body.text) > cfg["max_text_chars"]:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Text exceeds limit of {cfg['max_text_chars']} characters.",
        )
    res = apply_edits_to_text(
        body.text,
        [edit.model_dump() for edit in body.edits],
        max_chunk_chars=cfg["max_chunk_chars"],
    )
    return {
        "text": res.text,
        "applied_count": res.applied_count,
        "skipped_count": res.skipped_count,
        "skipped": res.skipped,
    }


@app.post("/v1/apply/file", dependencies=[Depends(require_token)])
async def apply_edits_file(
    file: UploadFile = File(...),
    edits_json: str = Form("[]"),
) -> Response:
    """Apply accepted proofreading edits to an uploaded paper and return the revised file."""
    if len(edits_json) > 500_000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="edits_json exceeds size limit.")
    try:
        parsed_edits = _EDITS_ADAPTER.validate_json(edits_json)
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid edits_json payload.") from exc
    if len(parsed_edits) > 1000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At most 1000 edits are allowed.")

    cfg = _config()
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}",
        )

    raw = await _read_upload_bytes(file, cfg)
    edit_dicts = [edit.model_dump() for edit in parsed_edits]

    try:
        if ext == ".docx":
            patched = apply_edits_to_docx(raw, edit_dicts, max_chunk_chars=cfg["max_chunk_chars"])
            out_bytes = patched.content
            applied, skipped = patched.applied_count, patched.skipped_count
            media_type = _DOCX_MEDIA_TYPE
        else:
            source_text = extract_pdf_text(raw) if ext == ".pdf" else decode_text(raw)
            if not source_text.strip():
                raise ValueError("Document contains no readable text.")
            if len(source_text) > cfg["max_text_chars"]:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Extracted text exceeds limit of {cfg['max_text_chars']} characters.",
                )
            patched_text = apply_edits_to_text(source_text, edit_dicts, max_chunk_chars=cfg["max_chunk_chars"])
            out_bytes = patched_text.text.encode("utf-8")
            applied, skipped = patched_text.applied_count, patched_text.skipped_count
            media_type = "text/markdown; charset=utf-8" if ext == ".md" else "text/plain; charset=utf-8"
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return Response(
        content=out_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": _content_disposition_for(file.filename, ext),
            "X-Applied-Count": str(applied),
            "X-Skipped-Count": str(skipped),
        },
    )
