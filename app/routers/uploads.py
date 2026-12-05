"""Shared upload validation and extraction helpers for API routers."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, UploadFile, status

from app.extractors import extract_text


async def read_upload_bytes(file: UploadFile, cfg: dict[str, Any]) -> bytes:
    """Read an uploaded file enforcing the configured byte limit."""
    max_bytes = cfg["max_file_bytes"]
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {max_bytes // (1024 * 1024)} MB limit.",
        )
    return raw


async def read_and_extract_upload(file: UploadFile, cfg: dict[str, Any]) -> tuple[str, str]:
    """Validate upload byte size, extract readable text, and enforce max text limit."""
    raw = await read_upload_bytes(file, cfg)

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
