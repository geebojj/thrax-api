"""Document patching utilities for applying accepted proofreading edits."""

from __future__ import annotations

import io
import re
import xml.dom.minidom as minidom
import zipfile
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.extractors import chunk_text

_WORD_NS_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass
class TextPatchResult:
    """Result of applying edits to plain text."""

    text: str
    applied_count: int
    skipped_count: int
    skipped: list[dict[str, Any]]


@dataclass
class DocxPatchResult:
    """Result of applying edits to a .docx archive."""

    content: bytes
    applied_count: int
    skipped_count: int
    skipped: list[dict[str, Any]]


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < t_end and end > t_start for t_start, t_end in taken)


def _find_span_in_range(
    text: str,
    original: str,
    start_bound: int,
    end_bound: int,
    taken: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Locate a non-overlapping span for `original` within text[start_bound:end_bound]."""
    if not original:
        return None

    # 1. Exact verbatim match (preserves intentional leading/trailing spacing)
    candidates = [original]
    stripped = original.strip()
    if not stripped:
        return None
    if stripped != original:
        candidates.append(stripped)

    for needle in candidates:
        pos = start_bound
        while pos <= end_bound:
            idx = text.find(needle, pos, end_bound)
            if idx == -1:
                break
            end = idx + len(needle)
            if not _overlaps(idx, end, taken):
                return idx, end
            pos = idx + 1

    # 2. Whitespace-normalized regex fallback (exact case, then case-insensitive)
    words = [re.escape(w) for w in stripped.split()]
    if not words:
        return None
    pattern = r"\s+".join(words)
    window = text[start_bound:end_bound]
    for flags in (0, re.IGNORECASE):
        for match in re.finditer(pattern, window, flags):
            s = start_bound + match.start()
            e = start_bound + match.end()
            if not _overlaps(s, e, taken):
                return s, e
    return None


def _compute_chunk_bounds(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """Map chunk strings back onto approximate [start, end) ranges in `text`."""
    if len(chunks) <= 1:
        return [(0, len(text))]

    bounds: list[tuple[int, int]] = []
    cursor = 0
    for idx, chunk in enumerate(chunks):
        head = chunk[:80].strip()
        start = text.find(head, cursor) if head else -1
        if start == -1:
            start = cursor

        tail = chunk[-80:].strip()
        if idx == len(chunks) - 1:
            end = len(text)
        elif tail:
            tail_pos = text.find(tail, start)
            end = tail_pos + len(tail) if tail_pos != -1 else min(len(text), start + len(chunk) + 256)
        else:
            end = min(len(text), start + len(chunk))
        bounds.append((start, max(start, end)))
        cursor = end
    return bounds


def _skipped_entry(edit: Mapping[str, Any], reason: str) -> dict[str, Any]:
    return {
        "original": str(edit.get("original", "")),
        "suggestion": str(edit.get("suggestion", "")),
        "chunk": edit.get("chunk"),
        "reason": reason,
    }


def apply_edits_to_text(
    text: str,
    edits: Sequence[Mapping[str, Any]],
    *,
    max_chunk_chars: int = 12000,
) -> TextPatchResult:
    """Apply non-overlapping edits to `text`, preferring each edit's chunk window."""
    if not edits:
        return TextPatchResult(text=text, applied_count=0, skipped_count=0, skipped=[])

    chunks = chunk_text(text, max_chars=max_chunk_chars) if len(text) > max_chunk_chars else [text]
    bounds = _compute_chunk_bounds(text, chunks)

    taken: list[tuple[int, int]] = []
    planned: list[tuple[int, int, str]] = []
    skipped: list[dict[str, Any]] = []

    for edit in edits:
        original = str(edit.get("original", ""))
        suggestion = str(edit.get("suggestion", ""))
        if not original.strip() or original == suggestion:
            skipped.append(_skipped_entry(edit, "Empty or no-op edit."))
            continue

        span: tuple[int, int] | None = None
        chunk_no = edit.get("chunk")
        if isinstance(chunk_no, int) and 1 <= chunk_no <= len(bounds):
            c_start, c_end = bounds[chunk_no - 1]
            span = _find_span_in_range(text, original, c_start, c_end, taken)
        if span is None:
            span = _find_span_in_range(text, original, 0, len(text), taken)

        if span is None:
            skipped.append(_skipped_entry(edit, "Original snippet not found in text."))
            continue

        taken.append(span)
        planned.append((span[0], span[1], suggestion))

    if not planned:
        return TextPatchResult(text=text, applied_count=0, skipped_count=len(skipped), skipped=skipped)

    planned.sort(key=lambda item: item[0])
    out: list[str] = []
    cursor = 0
    for start, end, replacement in planned:
        out.append(text[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(text[cursor:])

    return TextPatchResult(
        text="".join(out),
        applied_count=len(planned),
        skipped_count=len(skipped),
        skipped=skipped,
    )


def _iter_descendant_t_nodes(node: minidom.Node) -> list[minidom.Element]:
    """Collect `<w:t>` elements under a paragraph in document order."""
    out: list[minidom.Element] = []
    for child in node.childNodes:
        if child.nodeType == child.ELEMENT_NODE:
            if child.localName == "t" and child.namespaceURI in (_WORD_NS_URI, None):
                out.append(child)
            else:
                out.extend(_iter_descendant_t_nodes(child))
    return out


def _get_t_text(t_elem: minidom.Element) -> str:
    return "".join(
        n.data for n in t_elem.childNodes if n.nodeType in (n.TEXT_NODE, n.CDATA_SECTION_NODE)
    )


def _set_t_text(doc: minidom.Document, t_elem: minidom.Element, text: str) -> None:
    for child in list(t_elem.childNodes):
        if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
            t_elem.removeChild(child)
    if text:
        t_elem.appendChild(doc.createTextNode(text))
        if text != text.strip():
            t_elem.setAttribute("xml:space", "preserve")
    elif t_elem.hasAttribute("xml:space"):
        t_elem.removeAttribute("xml:space")


def _find_body_paragraphs(root: minidom.Element) -> list[minidom.Element]:
    """Return `<w:p>` direct children of `<w:body>`, matching extract_docx_text."""
    bodies = root.getElementsByTagNameNS(_WORD_NS_URI, "body")
    if not bodies:
        bodies = [el for el in root.getElementsByTagName("w:body")]
    paragraphs: list[minidom.Element] = []
    for body in bodies:
        for child in body.childNodes:
            if child.nodeType == child.ELEMENT_NODE and child.localName == "p":
                if child.namespaceURI in (_WORD_NS_URI, None):
                    paragraphs.append(child)
    return paragraphs


def _build_t_records(t_nodes: list[minidom.Element]) -> tuple[str, list[tuple[minidom.Element, str, int, int]]]:
    records: list[tuple[minidom.Element, str, int, int]] = []
    parts: list[str] = []
    pos = 0
    for elem in t_nodes:
        txt = _get_t_text(elem)
        records.append((elem, txt, pos, pos + len(txt)))
        parts.append(txt)
        pos += len(txt)
    return "".join(parts), records


def _apply_span_to_t_nodes(
    doc: minidom.Document,
    t_nodes: list[minidom.Element],
    start: int,
    end: int,
    replacement: str,
) -> None:
    _, records = _build_t_records(t_nodes)
    overlapping = [i for i, (_, _, s, e) in enumerate(records) if e > start and s < end]
    if not overlapping:
        return

    first_i, last_i = overlapping[0], overlapping[-1]
    first_elem, first_txt, first_s, _ = records[first_i]
    last_elem, last_txt, last_s, _ = records[last_i]
    prefix = first_txt[: max(0, start - first_s)]
    suffix = last_txt[max(0, end - last_s) :]

    if first_i == last_i:
        _set_t_text(doc, first_elem, prefix + replacement + suffix)
    else:
        _set_t_text(doc, first_elem, prefix + replacement)
        for mid_i in overlapping[1:-1]:
            _set_t_text(doc, records[mid_i][0], "")
        _set_t_text(doc, last_elem, suffix)


def apply_edits_to_docx(
    raw_bytes: bytes,
    edits: Sequence[Mapping[str, Any]],
    *,
    max_chunk_chars: int = 12000,
) -> DocxPatchResult:
    """Apply non-overlapping edits inside `word/document.xml` while preserving styling."""
    try:
        src_buf = io.BytesIO(raw_bytes)
        with zipfile.ZipFile(src_buf, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
            entries = [(info, zf.read(info.filename)) for info in zf.infolist()]
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("Invalid .docx file: missing word/document.xml") from exc

    if _UNSAFE_XML_DECL_RE.search(xml_bytes):
        raise ValueError("Unsupported XML declaration in .docx file.")

    if not edits:
        return DocxPatchResult(content=raw_bytes, applied_count=0, skipped_count=0, skipped=[])

    doc = minidom.parseString(xml_bytes)
    para_nodes = _find_body_paragraphs(doc.documentElement)

    # Collect non-empty paragraphs and assign approximate chunk numbers matching chunk_text()
    para_states: list[dict[str, Any]] = []
    chunk_no = 1
    current_len = 0
    for p_node in para_nodes:
        t_nodes = _iter_descendant_t_nodes(p_node)
        full_text, _ = _build_t_records(t_nodes)
        stripped = full_text.strip()
        if not stripped:
            continue

        if len(stripped) > max_chunk_chars:
            if current_len > 0:
                chunk_no += 1
            p_chunk = chunk_no
            chunk_no += max(1, (len(stripped) - 1) // max_chunk_chars)
            current_len = 0
        else:
            sep = 2 if current_len > 0 else 0
            if current_len + sep + len(stripped) > max_chunk_chars:
                chunk_no += 1
                current_len = len(stripped)
            else:
                current_len += sep + len(stripped)
            p_chunk = chunk_no

        para_states.append(
            {
                "t_nodes": t_nodes,
                "text": full_text,
                "chunk": p_chunk,
                "taken": [],
                "planned": [],
            }
        )

    applied_count = 0
    skipped: list[dict[str, Any]] = []

    for edit in edits:
        original = str(edit.get("original", ""))
        suggestion = str(edit.get("suggestion", ""))
        if not original.strip() or original == suggestion:
            skipped.append(_skipped_entry(edit, "Empty or no-op edit."))
            continue

        target_chunk = edit.get("chunk")
        if isinstance(target_chunk, int):
            ordered = [s for s in para_states if s["chunk"] == target_chunk] + [
                s for s in para_states if s["chunk"] != target_chunk
            ]
        else:
            ordered = para_states

        matched_state = None
        matched_span = None
        for state in ordered:
            span = _find_span_in_range(state["text"], original, 0, len(state["text"]), state["taken"])
            if span is not None:
                matched_state = state
                matched_span = span
                break

        if matched_state is None or matched_span is None:
            skipped.append(_skipped_entry(edit, "Original snippet not found in .docx paragraphs."))
            continue

        matched_state["taken"].append(matched_span)
        matched_state["planned"].append((matched_span[0], matched_span[1], suggestion))
        applied_count += 1

    if applied_count == 0:
        return DocxPatchResult(
            content=raw_bytes,
            applied_count=0,
            skipped_count=len(skipped),
            skipped=skipped,
        )

    for state in para_states:
        if not state["planned"]:
            continue
        # Apply right-to-left so earlier character offsets in the paragraph stay valid.
        for start, end, replacement in sorted(state["planned"], key=lambda item: item[0], reverse=True):
            _apply_span_to_t_nodes(doc, state["t_nodes"], start, end, replacement)

    updated_xml = doc.toxml(encoding="utf-8")
    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w") as zf_out:
        for info, data in entries:
            payload = updated_xml if info.filename == "word/document.xml" else data
            zf_out.writestr(info.filename, payload, compress_type=info.compress_type)

    return DocxPatchResult(
        content=out_buf.getvalue(),
        applied_count=applied_count,
        skipped_count=len(skipped),
        skipped=skipped,
    )
