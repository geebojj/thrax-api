"""Text extraction and paragraph-aware chunking for paper formats."""

from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".txt", ".md", ".tex", ".docx", ".pdf"}
_WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a .docx archive without external deps."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("Invalid .docx file: missing word/document.xml") from exc

    if _UNSAFE_XML_DECL_RE.search(xml_bytes):
        raise ValueError("Unsupported XML declaration in .docx file.")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.findall(".//w:body/w:p", _WORD_NS):
        runs = [node.text for node in para.findall(".//w:t", _WORD_NS) if node.text]
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract readable page text from a .pdf file."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, ValueError) as exc:
        raise ValueError("Invalid .pdf file.") from exc

    if reader.is_encrypted:
        raise ValueError("Encrypted .pdf files are not supported.")

    pages: list[str] = []
    for page in reader.pages:
        try:
            page_text = (page.extract_text() or "").strip()
        except PdfReadError as exc:
            raise ValueError("Could not extract text from .pdf file.") from exc
        if page_text:
            pages.append(page_text)
    return "\n\n".join(pages)


def decode_text(raw_bytes: bytes) -> str:
    """Decode text bytes as UTF-8 with Latin-1 fallback."""
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def _strip_latex_comments(text: str) -> str:
    """Remove unescaped % LaTeX comments while keeping escaped \\%."""
    return re.sub(r"(?<!\\)%[^\n]*", "", text)


def extract_text(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Return (detected_format, extracted_text) for supported paper files."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}")

    if ext == ".docx":
        text = extract_docx_text(raw_bytes)
    elif ext == ".pdf":
        text = extract_pdf_text(raw_bytes)
    else:
        text = decode_text(raw_bytes)
        if ext == ".tex":
            text = _strip_latex_comments(text)

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Document contains no readable text.")
    return ext.lstrip("."), cleaned


def chunk_text(text: str, max_chars: int = 12000) -> list[str]:
    """Split text into chunks along paragraph boundaries when possible."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        # Hard-split single giant paragraphs (e.g. unformatted OCR/text)
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current, current_len = [], 0
            for i in range(0, len(para), max_chars):
                chunks.append(para[i : i + max_chars])
            continue

        sep_len = 2 if current else 0
        if current_len + sep_len + len(para) > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += sep_len + len(para)

    if current:
        chunks.append("\n\n".join(current))
    return chunks
