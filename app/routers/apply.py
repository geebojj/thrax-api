"""Document patching and revised file export routes."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from pydantic import TypeAdapter, ValidationError

from app.auth import require_token
from app.config import get_config
from app.extractors import SUPPORTED_EXTENSIONS, decode_text, extract_pdf_text
from app.patcher import apply_edits_to_docx, apply_edits_to_text
from app.routers.uploads import read_upload_bytes
from app.schemas import ApplyRequest, ApplyTextResponse, EditItem

router = APIRouter(prefix="/v1", tags=["Patch & Export"], dependencies=[Depends(require_token)])

_EDITS_ADAPTER = TypeAdapter(list[EditItem])
_DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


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


@router.post("/apply", response_model=ApplyTextResponse, summary="Apply accepted edits to raw text")
async def apply_edits_text(body: ApplyRequest) -> dict[str, object]:
    """Apply accepted proofreading edits to raw text without calling Gemini."""
    cfg = get_config()
    if len(body.text) > cfg["max_text_chars"]:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Text exceeds limit of {cfg['max_text_chars']} characters.",
        )
    res = await asyncio.to_thread(
        apply_edits_to_text,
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


@router.post("/apply/file", summary="Patch & download a revised document (.docx, .tex, .md, .txt, .pdf)")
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

    cfg = get_config()
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}",
        )

    raw = await read_upload_bytes(file, cfg)
    edit_dicts = [edit.model_dump() for edit in parsed_edits]

    try:
        if ext == ".docx":
            patched = await asyncio.to_thread(
                apply_edits_to_docx,
                raw,
                edit_dicts,
                max_chunk_chars=cfg["max_chunk_chars"],
                max_uncompressed_bytes=cfg["max_docx_uncompressed_bytes"],
            )
            out_bytes = patched.content
            applied, skipped = patched.applied_count, patched.skipped_count
            media_type = _DOCX_MEDIA_TYPE
        else:
            source_text = await asyncio.to_thread(extract_pdf_text if ext == ".pdf" else decode_text, raw)
            if not source_text.strip():
                raise ValueError("Document contains no readable text.")
            if len(source_text) > cfg["max_text_chars"]:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Extracted text exceeds limit of {cfg['max_text_chars']} characters.",
                )
            patched_text = await asyncio.to_thread(
                apply_edits_to_text,
                source_text,
                edit_dicts,
                max_chunk_chars=cfg["max_chunk_chars"],
            )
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
