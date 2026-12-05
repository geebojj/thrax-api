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
_WORD_NS_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_WORD_NS = {"w": _WORD_NS_URI}
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_SKIP_NOTE_TYPES = {"separator", "continuationSeparator"}
DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES = 32 * 1024 * 1024


def validate_xml_bytes(xml_bytes: bytes) -> None:
    """Reject XML containing DOCTYPE or ENTITY declarations."""
    if _UNSAFE_XML_DECL_RE.search(xml_bytes):
        raise ValueError("Unsupported XML declaration in .docx file.")


def read_docx_entries(
    raw_bytes: bytes,
    *,
    only_parts: set[str] | None = None,
    max_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
) -> list[tuple[zipfile.ZipInfo, bytes]]:
    """Read `.docx` ZIP entries while guarding against decompressed ZIP bombs."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            infos = zf.infolist()
            if "word/document.xml" not in {info.filename for info in infos}:
                raise ValueError("Invalid .docx file: missing word/document.xml")

            selected = [info for info in infos if only_parts is None or info.filename in only_parts]
            if sum(max(0, info.file_size) for info in selected) > max_uncompressed_bytes:
                raise ValueError("Uncompressed .docx contents exceed safety size limit.")

            entries: list[tuple[zipfile.ZipInfo, bytes]] = []
            total_read = 0
            for info in selected:
                remaining = max_uncompressed_bytes - total_read
                with zf.open(info, "r") as zfh:
                    data = zfh.read(remaining + 1)
                if len(data) > remaining:
                    raise ValueError("Uncompressed .docx contents exceed safety size limit.")
                total_read += len(data)
                entries.append((info, data))
            return entries
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid .docx file: missing word/document.xml") from exc


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extract_paragraph_text(para: ET.Element) -> str:
    """Extract text from a <w:p> element including <w:t>, tabs, and line breaks."""
    parts: list[str] = []
    for elem in para.iter():
        name = _local_name(elem.tag)
        if name == "t" and elem.text:
            parts.append(elem.text)
        elif name == "tab":
            parts.append("\t")
        elif name in ("br", "cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _collect_non_nested_paragraphs(container: ET.Element) -> list[str]:
    """Collect paragraph strings under `container` (including table cells) without double-counting."""
    paragraphs: list[str] = []

    def _walk(node: ET.Element) -> None:
        for child in node:
            if _local_name(child.tag) == "p":
                line = _extract_paragraph_text(child)
                if line:
                    paragraphs.append(line)
            else:
                _walk(child)

    _walk(container)
    return paragraphs


def extract_docx_text(
    raw_bytes: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
) -> str:
    """Extract body, table, footnote, and endnote text from a .docx archive."""
    entries = read_docx_entries(
        raw_bytes,
        only_parts={"word/document.xml", "word/footnotes.xml", "word/endnotes.xml"},
        max_uncompressed_bytes=max_uncompressed_bytes,
    )
    entry_map = {info.filename: data for info, data in entries}
    doc_bytes = entry_map["word/document.xml"]
    notes_bytes = [
        (part, entry_map[part])
        for part in ("word/footnotes.xml", "word/endnotes.xml")
        if part in entry_map
    ]

    validate_xml_bytes(doc_bytes)
    doc_root = ET.fromstring(doc_bytes)
    paragraphs: list[str] = []
    body = doc_root.find(".//w:body", _WORD_NS)
    if body is not None:
        paragraphs.extend(_collect_non_nested_paragraphs(body))

    for _, raw_note in notes_bytes:
        validate_xml_bytes(raw_note)
        note_root = ET.fromstring(raw_note)
        for note in note_root:
            if _local_name(note.tag) not in ("footnote", "endnote"):
                continue
            note_type = note.attrib.get(f"{{{_WORD_NS_URI}}}type") or note.attrib.get("type")
            if note_type in _SKIP_NOTE_TYPES:
                continue
            paragraphs.extend(_collect_non_nested_paragraphs(note))

    return "\n\n".join(paragraphs)


def _normalize_header_footer_key(line: str) -> str:
    return re.sub(r"\d+", "#", line).strip().lower()


def _strip_repeated_pdf_headers_footers(pages: list[str]) -> list[str]:
    """Remove repeated running headers/footers and edge page numbers across multi-page PDFs."""
    page_lines = [p.splitlines() for p in pages]

    # Strip bare page numbers on top/bottom edges when seen on >=2 pages
    if len(page_lines) >= 2:
        edge_num_pages = sum(
            1
            for lines in page_lines
            if lines and (re.fullmatch(r"\s*\d{1,4}\s*", lines[0]) or re.fullmatch(r"\s*\d{1,4}\s*", lines[-1]))
        )
        if edge_num_pages >= 2:
            cleaned_edges: list[list[str]] = []
            for lines in page_lines:
                cur = list(lines)
                if cur and re.fullmatch(r"\s*\d{1,4}\s*", cur[0]):
                    cur.pop(0)
                if cur and re.fullmatch(r"\s*\d{1,4}\s*", cur[-1]):
                    cur.pop()
                cleaned_edges.append(cur)
            page_lines = cleaned_edges

    if len(page_lines) >= 3:
        threshold = max(2, len(page_lines) // 2)
        first_counts: dict[str, int] = {}
        last_counts: dict[str, int] = {}
        for lines in page_lines:
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if not non_empty:
                continue
            if len(non_empty[0]) <= 120:
                fk = _normalize_header_footer_key(non_empty[0])
                if fk:
                    first_counts[fk] = first_counts.get(fk, 0) + 1
            if len(non_empty[-1]) <= 120:
                lk = _normalize_header_footer_key(non_empty[-1])
                if lk:
                    last_counts[lk] = last_counts.get(lk, 0) + 1

        repeated_first = {k for k, c in first_counts.items() if c >= threshold}
        repeated_last = {k for k, c in last_counts.items() if c >= threshold}

        out_pages: list[str] = []
        for lines in page_lines:
            cur = list(lines)
            while cur and not cur[0].strip():
                cur.pop(0)
            while cur and not cur[-1].strip():
                cur.pop()
            if cur and len(cur[0].strip()) <= 120 and _normalize_header_footer_key(cur[0]) in repeated_first:
                cur.pop(0)
            if cur and len(cur[-1].strip()) <= 120 and _normalize_header_footer_key(cur[-1]) in repeated_last:
                cur.pop()
            joined = "\n".join(cur).strip()
            if joined:
                out_pages.append(joined)
        return out_pages

    return ["\n".join(lines).strip() for lines in page_lines if "\n".join(lines).strip()]


def _clean_pdf_text(text: str) -> str:
    """De-hyphenate line wraps and unwrap mid-sentence PDF line breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"([A-Za-z]{2,})-[ \t]*\n[ \t]*([a-z]{2,})", r"\1\2", cleaned)
    cleaned = re.sub(r"(?<=[^\n.!?:;])[ \t]*\n[ \t]*(?=[a-z])", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract readable page text from a .pdf file with hyphenation & header cleanup."""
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

    if not pages:
        return ""
    cleaned_pages = [_clean_pdf_text(p) for p in _strip_repeated_pdf_headers_footers(pages)]
    return "\n\n".join(p for p in cleaned_pages if p)


def decode_text(raw_bytes: bytes) -> str:
    """Decode text bytes as UTF-8 with Latin-1 fallback."""
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def _strip_latex_comments(text: str) -> str:
    """Remove unescaped % LaTeX comments while keeping escaped \\%."""
    return re.sub(r"(?<!\\)%[^\n]*", "", text)


def extract_text(
    filename: str,
    raw_bytes: bytes,
    *,
    max_docx_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
) -> tuple[str, str]:
    """Return (detected_format, extracted_text) for supported paper files."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}")

    if ext == ".docx":
        text = extract_docx_text(raw_bytes, max_uncompressed_bytes=max_docx_uncompressed_bytes)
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
