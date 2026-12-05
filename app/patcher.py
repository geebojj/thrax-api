"""Document patching utilities for applying accepted proofreading edits."""

from __future__ import annotations

import io
import re
import xml.dom.minidom as minidom
import zipfile
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.extractors import chunk_text, validate_xml_bytes

_WORD_NS_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_SKIP_NOTE_TYPES = {"separator", "continuationSeparator"}
_DOCX_NOTE_PARTS = ("word/footnotes.xml", "word/endnotes.xml")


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


def _is_word_elem(node: minidom.Node, local_name: str) -> bool:
    return (
        node.nodeType == node.ELEMENT_NODE
        and node.localName == local_name
        and node.namespaceURI in (_WORD_NS_URI, None)
    )


def _iter_paragraph_pieces(node: minidom.Node) -> list[tuple[minidom.Element, str]]:
    """Collect `<w:t>`, `<w:tab>`, and `<w:br>`/`<w:cr>` nodes under a paragraph in document order."""
    out: list[tuple[minidom.Element, str]] = []
    for child in node.childNodes:
        if child.nodeType != child.ELEMENT_NODE:
            continue
        if child.namespaceURI in (_WORD_NS_URI, None):
            if child.localName == "t":
                out.append((child, "t"))
                continue
            if child.localName == "tab":
                out.append((child, "tab"))
                continue
            if child.localName in ("br", "cr"):
                out.append((child, "br"))
                continue
        out.extend(_iter_paragraph_pieces(child))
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


def _collect_minidom_paragraphs(container: minidom.Element) -> list[minidom.Element]:
    """Collect non-nested `<w:p>` elements under `container` (including table cells)."""
    paragraphs: list[minidom.Element] = []

    def _walk(node: minidom.Node) -> None:
        for child in node.childNodes:
            if _is_word_elem(child, "p"):
                paragraphs.append(child)
            elif child.nodeType == child.ELEMENT_NODE:
                _walk(child)

    _walk(container)
    return paragraphs


def _collect_part_paragraphs(part_name: str, dom_doc: minidom.Document) -> list[minidom.Element]:
    root = dom_doc.documentElement
    if part_name == "word/document.xml":
        bodies = root.getElementsByTagNameNS(_WORD_NS_URI, "body")
        if not bodies:
            bodies = list(root.getElementsByTagName("w:body"))
        paragraphs: list[minidom.Element] = []
        for body in bodies:
            paragraphs.extend(_collect_minidom_paragraphs(body))
        return paragraphs

    paragraphs = []
    for child in root.childNodes:
        if child.nodeType != child.ELEMENT_NODE or child.localName not in ("footnote", "endnote"):
            continue
        note_type = child.getAttributeNS(_WORD_NS_URI, "type") or child.getAttribute("w:type") or child.getAttribute("type")
        if note_type in _SKIP_NOTE_TYPES:
            continue
        paragraphs.extend(_collect_minidom_paragraphs(child))
    return paragraphs


def _build_piece_records(
    p_node: minidom.Element,
) -> tuple[str, list[tuple[minidom.Element, str, str, int, int]]]:
    records: list[tuple[minidom.Element, str, str, int, int]] = []
    parts: list[str] = []
    pos = 0
    for elem, kind in _iter_paragraph_pieces(p_node):
        txt = _get_t_text(elem) if kind == "t" else ("\t" if kind == "tab" else "\n")
        records.append((elem, kind, txt, pos, pos + len(txt)))
        parts.append(txt)
        pos += len(txt)
    return "".join(parts), records


def _apply_span_to_paragraph(
    doc: minidom.Document,
    p_node: minidom.Element,
    start: int,
    end: int,
    replacement: str,
) -> None:
    _, records = _build_piece_records(p_node)
    overlapping = [i for i, (_, _, _, s, e) in enumerate(records) if e > start and s < end]
    editable = [i for i in overlapping if records[i][1] == "t"]
    if not editable:
        return

    first_i, last_i = editable[0], editable[-1]
    first_elem, _, first_txt, first_s, _ = records[first_i]
    last_elem, _, last_txt, last_s, _ = records[last_i]
    prefix = first_txt[: max(0, start - first_s)]
    suffix = last_txt[max(0, end - last_s) :]

    if first_i == last_i:
        _set_t_text(doc, first_elem, prefix + replacement + suffix)
    else:
        _set_t_text(doc, first_elem, prefix + replacement)
        for mid_i in editable[1:-1]:
            _set_t_text(doc, records[mid_i][0], "")
        _set_t_text(doc, last_elem, suffix)

    # Drop spanned <w:br>/<w:tab> delimiters enclosed inside the replaced span
    for i in overlapping:
        elem, kind, _, s, e = records[i]
        if kind != "t" and s >= start and e <= end and elem.parentNode is not None:
            elem.parentNode.removeChild(elem)


def apply_edits_to_docx(
    raw_bytes: bytes,
    edits: Sequence[Mapping[str, Any]],
    *,
    max_chunk_chars: int = 12000,
) -> DocxPatchResult:
    """Apply non-overlapping edits inside .docx body, tables, footnotes, and endnotes."""
    try:
        src_buf = io.BytesIO(raw_bytes)
        with zipfile.ZipFile(src_buf, "r") as zf:
            entries = [(info, zf.read(info.filename)) for info in zf.infolist()]
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid .docx file: missing word/document.xml") from exc

    entry_map = {info.filename: data for info, data in entries}
    if "word/document.xml" not in entry_map:
        raise ValueError("Invalid .docx file: missing word/document.xml")

    target_parts = ["word/document.xml"] + [p for p in _DOCX_NOTE_PARTS if p in entry_map]
    for part in target_parts:
        validate_xml_bytes(entry_map[part])

    if not edits:
        return DocxPatchResult(content=raw_bytes, applied_count=0, skipped_count=0, skipped=[])

    dom_docs = {part: minidom.parseString(entry_map[part]) for part in target_parts}

    # Collect non-empty paragraphs across document/footnotes/endnotes matching extract_docx_text order
    para_states: list[dict[str, Any]] = []
    chunk_no = 1
    current_len = 0
    for part in target_parts:
        dom_doc = dom_docs[part]
        for p_node in _collect_part_paragraphs(part, dom_doc):
            full_text, _ = _build_piece_records(p_node)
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
                    "part": part,
                    "doc": dom_doc,
                    "p_node": p_node,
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

    modified_parts: set[str] = set()
    for state in para_states:
        if not state["planned"]:
            continue
        modified_parts.add(state["part"])
        # Apply right-to-left so earlier character offsets in the paragraph stay valid.
        for start, end, replacement in sorted(state["planned"], key=lambda item: item[0], reverse=True):
            _apply_span_to_paragraph(state["doc"], state["p_node"], start, end, replacement)

    updated_xml = {part: dom_docs[part].toxml(encoding="utf-8") for part in modified_parts}
    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w") as zf_out:
        for info, data in entries:
            payload = updated_xml.get(info.filename, data)
            zf_out.writestr(info.filename, payload, compress_type=info.compress_type)

    return DocxPatchResult(
        content=out_buf.getvalue(),
        applied_count=applied_count,
        skipped_count=len(skipped),
        skipped=skipped,
    )
