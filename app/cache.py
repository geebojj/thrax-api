"""Lightweight SQLite chunk cache to avoid re-sending unchanged text to Gemini."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence


def make_cache_key(
    *,
    chunk: str,
    model: str,
    fmt: str,
    dialect: str,
    focus: str,
    style_rules: str | None = None,
    ignore_terms: Sequence[str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 key for a proofread chunk and its options."""
    cleaned_terms = sorted({t.strip().lower() for t in (ignore_terms or []) if t.strip()})
    payload = {
        "v": 1,
        "chunk": chunk,
        "model": model,
        "fmt": fmt,
        "dialect": dialect,
        "focus": focus,
        "style_rules": (style_rules or "").strip(),
        "ignore_terms": cleaned_terms,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ChunkCache:
    """Persistent SQLite cache storing per-chunk proofreading results."""

    def __init__(self, db_path: str | Path, *, ttl_seconds: float | None = 7 * 86400) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds if (ttl_seconds is not None and ttl_seconds > 0) else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_cache (
                    cache_key TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    issues_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached {summary, issues} for `key`, or None if missing/expired."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary, issues_json, created_at FROM chunk_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            summary, issues_json, created_at = row
            if self.ttl_seconds is not None and (time.time() - float(created_at)) > self.ttl_seconds:
                conn.execute("DELETE FROM chunk_cache WHERE cache_key = ?", (key,))
                return None
        try:
            issues = json.loads(issues_json)
        except json.JSONDecodeError:
            return None
        return {"summary": str(summary), "issues": issues if isinstance(issues, list) else []}

    def set(self, key: str, summary: str, issues: list[dict[str, Any]]) -> None:
        """Store or refresh a chunk result in the cache."""
        clean_issues = [{k: v for k, v in item.items() if k != "chunk"} for item in issues]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunk_cache (cache_key, summary, issues_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, summary, json.dumps(clean_issues, ensure_ascii=False), time.time()),
            )

    def clear(self) -> int:
        """Delete all cached entries and return how many rows were removed."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chunk_cache")
            return cur.rowcount or 0

    def count(self) -> int:
        """Return total cached chunk entries."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunk_cache").fetchone()
            return int(row[0]) if row else 0
