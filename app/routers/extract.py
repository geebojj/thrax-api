"""Local extraction & chunk inspection routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, UploadFile

from app.auth import require_token
from app.config import get_config
from app.extractors import chunk_text
from app.routers.uploads import read_and_extract_upload
from app.schemas import ExtractResponse

router = APIRouter(prefix="/v1", tags=["Document Extraction"], dependencies=[Depends(require_token)])


@router.post("/extract", response_model=ExtractResponse, summary="Extract & chunk file locally (0 LLM calls)")
async def extract_file_preview(file: UploadFile = File(...)) -> dict[str, object]:
    """Extract and chunk file text locally for inspection without calling Gemini."""
    cfg = get_config()
    fmt, text = await read_and_extract_upload(file, cfg)
    chunks = await asyncio.to_thread(chunk_text, text, max_chars=cfg["max_chunk_chars"])
    return {
        "filename": file.filename,
        "format": fmt,
        "char_count": len(text),
        "word_count": len(text.split()),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
