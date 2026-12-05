"""Pydantic request and response schemas for Thrax API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Dialect = Literal["en-US", "en-GB"]
Focus = Literal["academic", "standard", "concise", "grammar_only"]
TextFormat = Literal["plain", "txt", "md", "tex"]


class ProofreadRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Paper text to proofread.")
    format: TextFormat = Field("plain", description="Source text format.")
    dialect: Dialect = Field("en-US", description="Target English dialect.")
    focus: Focus = Field("academic", description="Proofreading style focus.")
    style_rules: str | None = Field(None, max_length=4000, description="Optional custom style rules.")
    ignore_terms: list[str] = Field(default_factory=list, max_length=200, description="Protected terms not to flag.")
    include_chunks: bool = Field(False, description="Include chunked text in response for inline highlighting.")
    use_cache: bool = Field(True, description="Reuse cached chunk results when unchanged.")


class EditItem(BaseModel):
    original: str = Field(..., min_length=1, description="Exact original text snippet to replace.")
    suggestion: str = Field(..., description="Replacement text.")
    chunk: int | None = Field(None, ge=1, description="Optional 1-based chunk index hint.")


class ApplyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Source text to patch.")
    edits: list[EditItem] = Field(default_factory=list, max_length=1000, description="Accepted edits to apply.")


class IssueItem(BaseModel):
    original: str
    suggestion: str
    category: str
    severity: str
    reason: str
    chunk: int | None = None


class ProofreadResponse(BaseModel):
    filename: str | None = None
    format: str
    dialect: str
    focus: str
    char_count: int
    word_count: int
    model_used: str | None = None
    chunks_processed: int
    cache_hits: int = 0
    issue_count: int
    summary: str
    issues: list[IssueItem]
    chunks: list[str] | None = None


class ExtractResponse(BaseModel):
    filename: str | None = None
    format: str
    char_count: int
    word_count: int
    chunk_count: int
    chunks: list[str]


class SkippedEditItem(BaseModel):
    original: str
    suggestion: str
    chunk: int | None = None
    reason: str


class ApplyTextResponse(BaseModel):
    text: str
    applied_count: int
    skipped_count: int
    skipped: list[SkippedEditItem]


class CacheStatusResponse(BaseModel):
    enabled: bool
    entries: int


class CacheClearResponse(BaseModel):
    cleared: int


class HealthResponse(BaseModel):
    status: str
    model: str
    fallback_model: str | None = None
    cache_enabled: bool = True
