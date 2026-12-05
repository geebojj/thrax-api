"""Lightweight SQLite chunk cache with TTL and bounded entry eviction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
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
    """Thread-safe persistent SQLite cache storing per-chunk proofreading results."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        ttl_seconds: float | None = 7 * 86400,
        max_entries: int | None = 5000,
    ) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds if (ttl_seconds is not None and ttl_seconds > 0) else None
        self.max_entries = max_entries if (max_entries is not None and max_entries > 0) else None
        self._lock = threading.Lock()
        self._writes_since_prune = 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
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
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_cache_created ON chunk_cache (created_at)")
            self._prune_conn(conn)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)

    def _prune_conn(self, conn: sqlite3.Connection) -> int:
        removed = 0
        if self.ttl_seconds is not None:
            cutoff = time.time() - self.ttl_seconds
            cur = conn.execute("DELETE FROM chunk_cache WHERE created_at < ?", (cutoff,))
            removed += cur.rowcount or 0
        if self.max_entries is not None:
            cur = conn.execute(
                """
                DELETE FROM chunk_cache
                WHERE cache_key IN (
                    SELECT cache_key FROM chunk_cache
                    ORDER BY created_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self.max_entries,),
            )
            removed += cur.rowcount or 0
        return removed

    def prune(self) -> int:
        """Remove expired entries and enforce max_entries cap."""
        with self._lock, self._connect() as conn:
            return self._prune_conn(conn)

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached {summary, issues} for `key`, or None if missing/expired."""
        with self._lock, self._connect() as conn:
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
        """Store or refresh a chunk result in the cache and periodically prune old rows."""
        clean_issues = [{k: v for k, v in item.items() if k != "chunk"} for item in issues]
        payload = json.dumps(clean_issues, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunk_cache (cache_key, summary, issues_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, summary, payload, time.time()),
            )
            self._writes_since_prune += 1
            if self._writes_since_prune >= 25 or (self.max_entries is not None and self._writes_since_prune >= 1):
                # Enforce max_entries immediately when small; prune TTL every 25 writes.
                if self._writes_since_prune >= 25:
                    self._prune_conn(conn)
                    self._writes_since_prune = 0
                elif self.max_entries is not None:
                    row = conn.execute("SELECT COUNT(*) FROM chunk_cache").fetchone()
                    if row and int(row[0]) > self.max_entries:
                        self._prune_conn(conn)

    def clear(self) -> int:
        """Delete all cached entries and return how many rows were removed."""
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM chunk_cache")
            return cur.rowcount or 0

    def count(self) -> int:
        """Return total cached chunk entries."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunk_cache").fetchone()
            return int(row[0]) if row else 0
