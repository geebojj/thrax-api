"""Cross-chunk consistency checks and summary deduplication without extra LLM calls."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

# Unambiguous US <-> UK academic spelling pairs.
_US_UK_PAIRS: tuple[tuple[str, str], ...] = (
    ("analyze", "analyse"),
    ("analyzed", "analysed"),
    ("analyzing", "analysing"),
    ("behavior", "behaviour"),
    ("behaviors", "behaviours"),
    ("behavioral", "behavioural"),
    ("center", "centre"),
    ("centers", "centres"),
    ("color", "colour"),
    ("colors", "colours"),
    ("defense", "defence"),
    ("emphasize", "emphasise"),
    ("emphasized", "emphasised"),
    ("favor", "favour"),
    ("favors", "favours"),
    ("favorite", "favourite"),
    ("honor", "honour"),
    ("labor", "labour"),
    ("labeled", "labelled"),
    ("labeling", "labelling"),
    ("minimize", "minimise"),
    ("minimized", "minimised"),
    ("modeled", "modelled"),
    ("modeling", "modelling"),
    ("neighbor", "neighbour"),
    ("neighbors", "neighbours"),
    ("optimize", "optimise"),
    ("optimized", "optimised"),
    ("optimizing", "optimising"),
    ("organization", "organisation"),
    ("organizations", "organisations"),
    ("summarize", "summarise"),
    ("summarized", "summarised"),
    ("utilize", "utilise"),
    ("utilized", "utilised"),
    ("utilizing", "utilising"),
    ("visualization", "visualisation"),
)

_US_TO_UK = dict(_US_UK_PAIRS)
_UK_TO_US = {uk: us for us, uk in _US_UK_PAIRS}

_HYPHEN_WORD_RE = re.compile(r"\b([A-Za-z]{2,})-([A-Za-z]{2,})\b")
_SOLID_WORD_RE = re.compile(r"\b([A-Za-z]{4,})\b")
_MIXED_CASE_RE = re.compile(r"\b([A-Za-z]*[a-z][A-Z][A-Za-z]*)\b")
_WORD_RE = re.compile(r"\b([A-Za-z]{4,})\b")

_TRIVIAL_CLEAN_SUMMARY_RE = re.compile(
    r"^(?:no (?:genuine )?(?:issues|errors|problems) (?:found|detected)|"
    r"clean overall|the text is clean|no errors|everything looks (?:good|clean))\.?$",
    re.IGNORECASE,
)


def _match_case(sample: str, replacement: str) -> str:
    """Apply basic casing pattern of `sample` onto `replacement`."""
    if sample.isupper():
        return replacement.upper()
    if sample[:1].isupper() and sample[1:].islower():
        return replacement[:1].upper() + replacement[1:].lower()
    if sample.islower():
        return replacement.lower()
    return replacement


def _context_replacement(chunk: str, start: int, end: int, replacement: str) -> tuple[str, str]:
    """Expand a short match slightly within its line so `original` anchors uniquely."""
    line_start = chunk.rfind("\n", 0, start) + 1
    line_end = chunk.find("\n", end)
    if line_end == -1:
        line_end = len(chunk)

    left_tokens = list(re.finditer(r"\S+", chunk[line_start:start]))
    right_tokens = list(re.finditer(r"\S+", chunk[end:line_end]))

    left_idx = 0
    right_idx = 0
    while True:
        s = line_start + left_tokens[-left_idx].start() if left_idx > 0 else start
        e = end + right_tokens[right_idx - 1].end() if right_idx > 0 else end
        snippet = chunk[s:e]
        if (chunk.count(snippet) == 1 and len(snippet) >= 12) or (
            left_idx >= min(2, len(left_tokens)) and right_idx >= min(2, len(right_tokens))
        ):
            return snippet, chunk[s:start] + replacement + chunk[end:e]
        if left_idx < min(2, len(left_tokens)):
            left_idx += 1
        elif right_idx < min(2, len(right_tokens)):
            right_idx += 1
        else:
            return snippet, chunk[s:start] + replacement + chunk[end:e]


def _already_flagged(
    existing_by_chunk: dict[int, list[str]],
    chunk_no: int,
    token_lower: str,
    snippet_lower: str,
) -> bool:
    for existing_orig in existing_by_chunk.get(chunk_no, ()):
        if token_lower in existing_orig or (len(existing_orig) >= 3 and existing_orig in snippet_lower):
            return True
    return False


def _is_code_or_url_boundary(chunk: str, start: int, end: int) -> bool:
    before = chunk[start - 1] if start > 0 else ""
    after = chunk[end] if end < len(chunk) else ""
    return before in ("/", "\\", "@", "_", "-") or after in ("/", "\\", "@", "_", "-")


def deduplicate_issues(issues: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate identical issues within the same chunk while preserving order."""
    seen: set[tuple[Any, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for issue in issues:
        key = (
            issue.get("chunk"),
            str(issue.get("original", "")).strip().lower(),
            str(issue.get("suggestion", "")).strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(dict(issue))
    return unique


def detect_cross_chunk_consistency(
    chunks: Sequence[str],
    *,
    dialect: str = "en-US",
    ignore_terms: Sequence[str] | None = None,
    existing_issues: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Detect hyphenation, mixed-case, and US/UK dialect drift across multi-chunk papers."""
    if len(chunks) < 2:
        return []

    ignored = {t.strip().lower() for t in (ignore_terms or []) if t.strip()}
    existing_by_chunk: dict[int, list[str]] = {}
    for issue in existing_issues:
        c_no = int(issue.get("chunk") or 1)
        orig = str(issue.get("original", "")).strip().lower()
        if orig:
            existing_by_chunk.setdefault(c_no, []).append(orig)

    findings: list[dict[str, Any]] = []
    claimed_spans: set[tuple[int, int, int]] = set()

    def _emit(
        chunk_no: int,
        start: int,
        end: int,
        token: str,
        target: str,
        reason: str,
    ) -> None:
        if (chunk_no, start, end) in claimed_spans:
            return
        chunk_text = chunks[chunk_no - 1]
        snippet, suggested = _context_replacement(chunk_text, start, end, target)
        if snippet == suggested:
            return
        if _already_flagged(existing_by_chunk, chunk_no, token.lower(), snippet.lower()):
            return
        claimed_spans.add((chunk_no, start, end))
        existing_by_chunk.setdefault(chunk_no, []).append(snippet.lower())
        findings.append(
            {
                "original": snippet,
                "suggestion": suggested,
                "category": "consistency",
                "severity": "warning",
                "reason": reason,
                "chunk": chunk_no,
            }
        )

    # 1. Hyphenated vs solid compound drift (e.g., "real-time" vs "realtime")
    hyphen_hits: dict[str, list[tuple[int, int, int, str]]] = {}
    for idx, chunk in enumerate(chunks, start=1):
        for m in _HYPHEN_WORD_RE.finditer(chunk):
            if _is_code_or_url_boundary(chunk, m.start(), m.end()):
                continue
            raw = m.group(0)
            key = (m.group(1) + m.group(2)).lower()
            if raw.lower() in ignored or key in ignored:
                continue
            hyphen_hits.setdefault(key, []).append((idx, m.start(), m.end(), raw))

    if hyphen_hits:
        solid_hits: dict[str, list[tuple[int, int, int, str]]] = {}
        for idx, chunk in enumerate(chunks, start=1):
            for m in _SOLID_WORD_RE.finditer(chunk):
                if _is_code_or_url_boundary(chunk, m.start(), m.end()):
                    continue
                raw = m.group(1)
                key = raw.lower()
                if key in hyphen_hits and raw.lower() not in ignored:
                    solid_hits.setdefault(key, []).append((idx, m.start(), m.end(), raw))

        for key, h_list in hyphen_hits.items():
            s_list = solid_hits.get(key, [])
            if not s_list:
                continue
            # Pick dominant form; break ties by earliest appearance in document
            if len(h_list) != len(s_list):
                prefer_hyphen = len(h_list) > len(s_list)
            else:
                prefer_hyphen = (h_list[0][0], h_list[0][1]) <= (s_list[0][0], s_list[0][1])
            canonical_base = (h_list[0][3] if prefer_hyphen else s_list[0][3]).lower()
            minority = s_list if prefer_hyphen else h_list
            for c_no, s, e, raw in minority:
                _emit(
                    c_no,
                    s,
                    e,
                    raw,
                    _match_case(raw, canonical_base),
                    f"Inconsistent compound spelling across chunks: '{raw}' vs '{canonical_base}'.",
                )

    # 2. Mixed-case proper/technical term drift (e.g., "GitHub" vs "Github", "PyTorch" vs "Pytorch")
    mixed_keys: set[str] = set()
    for chunk in chunks:
        for m in _MIXED_CASE_RE.finditer(chunk):
            if _is_code_or_url_boundary(chunk, m.start(), m.end()):
                continue
            raw = m.group(1)
            if raw.lower() not in ignored:
                mixed_keys.add(raw.lower())

    if mixed_keys:
        case_variants: dict[str, list[tuple[int, int, int, str]]] = {}
        for idx, chunk in enumerate(chunks, start=1):
            for m in _WORD_RE.finditer(chunk):
                if _is_code_or_url_boundary(chunk, m.start(), m.end()):
                    continue
                raw = m.group(1)
                low = raw.lower()
                if low in mixed_keys and not raw.isupper():
                    case_variants.setdefault(low, []).append((idx, m.start(), m.end(), raw))

        for low, occs in case_variants.items():
            counts: dict[str, int] = {}
            for _, _, _, raw in occs:
                counts[raw] = counts.get(raw, 0) + 1
            if len(counts) < 2:
                continue
            # Prefer highest frequency, breaking ties in favor of mixed-case forms
            canonical = max(
                counts.keys(),
                key=lambda form: (counts[form], sum(1 for ch in form[1:] if ch.isupper())),
            )
            for c_no, s, e, raw in occs:
                if raw != canonical:
                    _emit(
                        c_no,
                        s,
                        e,
                        raw,
                        canonical,
                        f"Inconsistent capitalization across document: '{raw}' vs '{canonical}'.",
                    )

    # 3. US/UK spelling drift across chunks (and opposite-dialect cleanup)
    wrong_map = _UK_TO_US if dialect == "en-US" else _US_TO_UK
    target_label = "American English (en-US)" if dialect == "en-US" else "British English (en-GB)"
    us_seen = False
    uk_seen = False
    dialect_hits: list[tuple[int, int, int, str, str]] = []

    for idx, chunk in enumerate(chunks, start=1):
        for m in _WORD_RE.finditer(chunk):
            if _is_code_or_url_boundary(chunk, m.start(), m.end()):
                continue
            raw = m.group(1)
            low = raw.lower()
            if low in ignored:
                continue
            if low in _US_TO_UK:
                us_seen = True
            if low in _UK_TO_US:
                uk_seen = True
            if low in wrong_map:
                dialect_hits.append((idx, m.start(), m.end(), raw, _match_case(raw, wrong_map[low])))

    mixed_dialect = us_seen and uk_seen
    for c_no, s, e, raw, target in dialect_hits:
        note = (
            f"Mixed US/UK spelling across document; use '{target}' for {target_label}."
            if mixed_dialect
            else f"Dialect consistency: use '{target}' for {target_label}."
        )
        _emit(c_no, s, e, raw, target, note)

    findings.sort(key=lambda item: (item["chunk"], item["original"]))
    return findings


def merge_summaries(
    summaries: Sequence[str],
    issues: Sequence[Mapping[str, Any]],
    chunks_processed: int,
) -> str:
    """Merge per-chunk summaries into a concise, deduplicated paper overview."""
    raw_sentences: list[str] = []
    for block in summaries:
        cleaned = str(block or "").strip()
        if not cleaned:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
            s = sentence.strip()
            if s:
                raw_sentences.append(s)

    has_issues = len(issues) > 0
    seen_keys: set[str] = set()
    unique: list[str] = []
    for sentence in raw_sentences:
        if has_issues and _TRIVIAL_CLEAN_SUMMARY_RE.match(sentence):
            continue
        norm = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
        if not norm or norm in seen_keys:
            continue
        seen_keys.add(norm)
        unique.append(sentence)
        if len(unique) >= 4:
            break

    if not unique and raw_sentences:
        unique.append(raw_sentences[0])

    consistency_count = sum(1 for it in issues if it.get("category") == "consistency")
    if chunks_processed > 1 and consistency_count > 0:
        note = f"Flagged {consistency_count} cross-chunk consistency issue(s)."
        if not any("consisten" in s.lower() for s in unique):
            unique.append(note)

    if not unique:
        if has_issues:
            return f"Found {len(issues)} issue(s) across {chunks_processed} chunk(s)."
        return "No issues found." if chunks_processed > 0 else ""

    return " ".join(unique)


def finalize_results(
    chunks: Sequence[str],
    summaries: Sequence[str],
    issues: Sequence[Mapping[str, Any]],
    *,
    dialect: str = "en-US",
    ignore_terms: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Deduplicate issues, detect cross-chunk consistency drift, and merge summaries."""
    deduped = deduplicate_issues(issues)
    consistency_issues = detect_cross_chunk_consistency(
        chunks,
        dialect=dialect,
        ignore_terms=ignore_terms,
        existing_issues=deduped,
    )
    if consistency_issues:
        deduped = deduplicate_issues([*deduped, *consistency_issues])
    final_summary = merge_summaries(summaries, deduped, len(chunks))
    return deduped, consistency_issues, final_summary
