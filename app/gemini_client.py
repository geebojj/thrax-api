"""Async Gemini REST client for structured paper proofreading."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import httpx

from app.cache import ChunkCache, make_cache_key
from app.consistency import deduplicate_issues, finalize_results

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_RETRY_AFTER_S = 60.0

_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "issues": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "original": {"type": "STRING"},
                    "suggestion": {"type": "STRING"},
                    "category": {
                        "type": "STRING",
                        "enum": ["grammar", "spelling", "punctuation", "clarity", "academic_tone", "consistency"],
                    },
                    "severity": {"type": "STRING", "enum": ["error", "warning", "suggestion"]},
                    "reason": {"type": "STRING"},
                },
                "required": ["original", "suggestion", "category", "severity", "reason"],
            },
        },
    },
    "required": ["summary", "issues"],
}


class GeminiError(RuntimeError):
    """Raised when the Gemini API returns an error or invalid payload."""


class GeminiTransientError(GeminiError):
    """Raised on transient rate-limit, overload, or transport errors eligible for fallback."""


def _build_prompt(
    chunk: str,
    fmt: str,
    dialect: str,
    focus: str,
    idx: int,
    total: int,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
) -> str:
    latex_note = (
        "Ignore LaTeX commands, macros, \\cite{...}, \\ref{...}, and math ($...$) syntax; "
        "only proofread the surrounding prose."
        if fmt == "tex"
        else "Preserve markdown/formatting syntax if present; focus only on prose."
    )
    extra_sections: list[str] = []
    if style_rules and style_rules.strip():
        extra_sections.append(f"Custom style rules:\n{style_rules.strip()}")
    cleaned_terms = [t.strip() for t in (ignore_terms or []) if t.strip()]
    if cleaned_terms:
        extra_sections.append(f"Do not flag or alter these protected terms: {', '.join(cleaned_terms)}")
    extras = ("\n" + "\n".join(extra_sections) + "\n") if extra_sections else "\n"
    return (
        f"You are an expert academic paper proofreader.\n"
        f"Format: {fmt} | Dialect: {dialect} | Focus: {focus} | Chunk: {idx}/{total}\n"
        f"{latex_note}"
        f"{extras}"
        f"Return only genuine issues with exact verbatim 'original' snippets from the text "
        f"(include 3-8 surrounding words if a short word appears multiple times), "
        f"concise 'suggestion' replacements, and brief 'reason' explanations. "
        f"Do not invent issues if a passage is already correct.\n\n"
        f"TEXT:\n{chunk}"
    )


def _retry_delay_s(resp: httpx.Response | None, attempt: int, base_delay_s: float) -> float:
    """Compute retry wait seconds, honoring numeric Retry-After headers."""
    if resp is not None:
        raw = resp.headers.get("Retry-After")
        if raw is not None:
            try:
                return max(0.0, min(float(raw.strip()), _MAX_RETRY_AFTER_S))
            except ValueError:
                pass
    return base_delay_s * (2**attempt)


def _sanitize_error_detail(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


async def proofread_chunk(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    model: str,
    chunk: str,
    fmt: str,
    dialect: str,
    focus: str,
    idx: int,
    total: int,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    max_retries: int = 3,
    retry_base_delay_s: float = 1.0,
) -> dict[str, Any]:
    """Send one text chunk to Gemini with retry on 429/5xx and return parsed JSON issues."""
    url = f"{GEMINI_BASE_URL}/{model}:generateContent"
    prompt = _build_prompt(
        chunk, fmt, dialect, focus, idx, total, style_rules=style_rules, ignore_terms=ignore_terms
    )
    headers = {"x-goog-api-key": api_key}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": _RESPONSE_SCHEMA,
        },
    }
    resp: httpx.Response | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=60.0)
        except httpx.RequestError as exc:
            if attempt >= max_retries:
                detail = _sanitize_error_detail(str(exc) or type(exc).__name__, api_key)
                raise GeminiTransientError(f"Gemini request failed ({type(exc).__name__}): {detail}") from exc
            await asyncio.sleep(_retry_delay_s(None, attempt, retry_base_delay_s))
            continue

        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            await asyncio.sleep(_retry_delay_s(resp, attempt, retry_base_delay_s))
            continue
        break

    assert resp is not None
    if resp.status_code >= 400:
        detail = _sanitize_error_detail(resp.text[:400], api_key)
        err_cls = GeminiTransientError if resp.status_code in _RETRYABLE_STATUS_CODES else GeminiError
        raise err_cls(f"Gemini API error ({resp.status_code}): {detail}")

    data = resp.json()
    try:
        raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_json)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise GeminiError("Unexpected response format from Gemini API.") from exc

    return {
        "summary": str(parsed.get("summary", "")).strip(),
        "issues": parsed.get("issues", []),
    }


async def iter_proofread_chunks(
    chunks: list[str],
    *,
    api_key: str,
    model: str,
    fmt: str,
    dialect: str,
    focus: str,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    fallback_model: str | None = None,
    cache: ChunkCache | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    chunk_delay_s: float = 0.4,
    max_retries: int = 3,
    retry_base_delay_s: float = 1.0,
) -> AsyncIterator[dict[str, Any]]:
    """Yield per-chunk proofread events sequentially with cache, retry, and fallback support."""
    total = len(chunks)
    ignored_set = {t.strip().lower() for t in (ignore_terms or []) if t.strip()}
    active_model = model
    fallback = (fallback_model or "").strip() or None
    live_calls = 0

    def _cache_key(target_model: str, chunk_body: str) -> str:
        return make_cache_key(
            chunk=chunk_body,
            model=target_model,
            fmt=fmt,
            dialect=dialect,
            focus=focus,
            style_rules=style_rules,
            ignore_terms=ignore_terms,
        )

    async with httpx.AsyncClient(transport=transport) as client:
        for idx, chunk in enumerate(chunks, start=1):
            key = _cache_key(active_model, chunk)
            cached = await asyncio.to_thread(cache.get, key) if cache is not None else None
            chunk_cached = False
            fallback_triggered = False

            if cached is not None:
                result = cached
                chunk_cached = True
            else:
                if live_calls > 0 and chunk_delay_s > 0:
                    await asyncio.sleep(chunk_delay_s)
                call_kwargs = dict(
                    api_key=api_key,
                    chunk=chunk,
                    fmt=fmt,
                    dialect=dialect,
                    focus=focus,
                    idx=idx,
                    total=total,
                    style_rules=style_rules,
                    ignore_terms=ignore_terms,
                    max_retries=max_retries,
                    retry_base_delay_s=retry_base_delay_s,
                )
                from_fallback_cache = False
                try:
                    live_calls += 1
                    result = await proofread_chunk(client, model=active_model, **call_kwargs)
                except GeminiTransientError:
                    if not fallback or active_model == fallback:
                        raise
                    active_model = fallback
                    fallback_triggered = True
                    fb_key = _cache_key(active_model, chunk)
                    fb_cached = await asyncio.to_thread(cache.get, fb_key) if cache is not None else None
                    if fb_cached is not None:
                        result = fb_cached
                        chunk_cached = True
                        from_fallback_cache = True
                    else:
                        live_calls += 1
                        result = await proofread_chunk(client, model=active_model, **call_kwargs)
                if cache is not None and not from_fallback_cache:
                    await asyncio.to_thread(cache.set, _cache_key(active_model, chunk), result["summary"], result["issues"])

            chunk_issues: list[dict[str, Any]] = []
            for issue in result["issues"]:
                if str(issue.get("original", "")).strip().lower() in ignored_set:
                    continue
                item = dict(issue)
                item["chunk"] = idx
                chunk_issues.append(item)

            chunk_issues = deduplicate_issues(chunk_issues)

            yield {
                "chunk": idx,
                "total": total,
                "model_used": active_model,
                "fallback_triggered": fallback_triggered,
                "cached": chunk_cached,
                "summary": result["summary"],
                "issues": chunk_issues,
            }


async def proofread_chunks(
    chunks: list[str],
    *,
    api_key: str,
    model: str,
    fmt: str,
    dialect: str,
    focus: str,
    style_rules: str | None = None,
    ignore_terms: list[str] | None = None,
    fallback_model: str | None = None,
    cache: ChunkCache | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    chunk_delay_s: float = 0.4,
    max_retries: int = 3,
    retry_base_delay_s: float = 1.0,
) -> dict[str, Any]:
    """Proofread all chunks sequentially (gentle on free-tier RPM) and merge results."""
    all_issues: list[dict[str, Any]] = []
    summaries: list[str] = []
    active_model = model
    cache_hits = 0

    async for event in iter_proofread_chunks(
        chunks,
        api_key=api_key,
        model=model,
        fmt=fmt,
        dialect=dialect,
        focus=focus,
        style_rules=style_rules,
        ignore_terms=ignore_terms,
        fallback_model=fallback_model,
        cache=cache,
        transport=transport,
        chunk_delay_s=chunk_delay_s,
        max_retries=max_retries,
        retry_base_delay_s=retry_base_delay_s,
    ):
        active_model = event["model_used"]
        if event["cached"]:
            cache_hits += 1
        if event["summary"]:
            summaries.append(event["summary"])
        all_issues.extend(event["issues"])

    final_issues, _, final_summary = finalize_results(
        chunks,
        summaries,
        all_issues,
        dialect=dialect,
        ignore_terms=ignore_terms,
    )

    return {
        "model_used": active_model,
        "chunks_processed": len(chunks),
        "cache_hits": cache_hits,
        "issue_count": len(final_issues),
        "summary": final_summary,
        "issues": final_issues,
    }
