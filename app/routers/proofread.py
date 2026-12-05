"""Proofreading and SSE chunk-streaming routes."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from app.auth import require_token
from app.cache import ChunkCache
from app.config import get_cache, get_config
from app.consistency import finalize_results
from app.extractors import chunk_text
from app.gemini_client import GeminiError
from app.routers.uploads import read_and_extract_upload
from app.schemas import Dialect, Focus, ProofreadRequest, ProofreadResponse

router = APIRouter(prefix="/v1", tags=["Proofreading"], dependencies=[Depends(require_token)])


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


def _prepare_proofread(text: str, *, use_cache: bool) -> tuple[dict[str, Any], list[str], ChunkCache | None]:
    cfg = get_config()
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
    cache = get_cache(cfg) if use_cache else None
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
    from app import main as app_main

    cfg, chunks, cache = _prepare_proofread(text, use_cache=use_cache)
    try:
        result = await app_main.proofread_chunks(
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
    from app import main as app_main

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
            async for event in app_main.iter_proofread_chunks(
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


async def _extract_proofread_file(file: UploadFile, style_rules: str | None) -> tuple[str, str]:
    if style_rules is not None and len(style_rules) > 4000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="style_rules exceeds 4000 characters.")
    return await read_and_extract_upload(file, get_config())


@router.post("/proofread", response_model=ProofreadResponse, summary="Proofread raw text")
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


@router.post("/proofread/stream", summary="Stream chunk-by-chunk text proofreading (SSE)")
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


@router.post("/proofread/file", response_model=ProofreadResponse, summary="Proofread an uploaded paper")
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


@router.post("/proofread/file/stream", summary="Stream chunk-by-chunk file proofreading (SSE)")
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
