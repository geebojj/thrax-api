"""Unit and endpoint tests for the private proofread API."""

from __future__ import annotations

import io
import json
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import gemini_client, main
from app.auth import reset_rate_limiter
from app.cache import ChunkCache, make_cache_key
from app.consistency import detect_cross_chunk_consistency, merge_summaries
from app.extractors import chunk_text, extract_text
from app.patcher import apply_edits_to_docx, apply_edits_to_text
from cli import proofread as proofread_cli


@pytest.fixture(autouse=True)
def _clean_rate_limiter():
    reset_rate_limiter()
    yield
    reset_rate_limiter()


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _make_pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extract_formats():
    assert extract_text("notes.txt", b"Hello world.") == ("txt", "Hello world.")
    assert extract_text("paper.md", b"# Intro\n\nBody text.") == ("md", "# Intro\n\nBody text.")

    tex = b"Results show 50\\% gain. % hidden comment\nNext line."
    fmt, parsed_tex = extract_text("main.tex", tex)
    assert fmt == "tex"
    assert "hidden comment" not in parsed_tex
    assert "50\\% gain." in parsed_tex

    docx_bytes = _make_docx_bytes(["First paragraph.", "Second paragraph."])
    assert extract_text("draft.docx", docx_bytes) == ("docx", "First paragraph.\n\nSecond paragraph.")

    pdf_bytes = _make_pdf_bytes("Hello PDF paper.")
    assert extract_text("paper.pdf", pdf_bytes) == ("pdf", "Hello PDF paper.")


def test_extract_rejects_unsupported_and_empty():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_text("paper.exe", b"MZ")
    with pytest.raises(ValueError, match="Invalid .pdf"):
        extract_text("broken.pdf", b"not-a-pdf")
    with pytest.raises(ValueError, match="no readable text"):
        extract_text("empty.txt", b"   \n ")


def test_chunk_text_splits_on_paragraphs():
    text = "Para one.\n\nPara two.\n\nPara three."
    chunks = chunk_text(text, max_chars=20)
    assert chunks == ["Para one.\n\nPara two.", "Para three."]


def test_auth_and_endpoints_with_mocked_gemini(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    async def fake_proofread_chunks(chunks, **kwargs):
        return {
            "chunks_processed": len(chunks),
            "issue_count": 1,
            "summary": "Minor grammar fix.",
            "issues": [
                {
                    "original": "were conducted",
                    "suggestion": "was conducted",
                    "category": "grammar",
                    "severity": "error",
                    "reason": "Singular subject requires 'was'.",
                    "chunk": 1,
                }
            ],
        }

    monkeypatch.setattr(main, "proofread_chunks", fake_proofread_chunks)
    client = TestClient(main.app)

    # Web UI & Health work without token
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Thrax API" in ui_resp.text
    assert client.get("/health").status_code == 200

    # Missing or wrong token rejected
    assert client.post("/v1/proofread", json={"text": "Test"}).status_code == 401
    assert (
        client.post(
            "/v1/proofread",
            headers={"Authorization": "Bearer wrong"},
            json={"text": "Test"},
        ).status_code
        == 401
    )

    # Valid text proofread
    resp = client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": "The experiment were conducted well.", "format": "plain"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["issue_count"] == 1
    assert data["issues"][0]["suggestion"] == "was conducted"

    # Valid .docx upload
    docx_bytes = _make_docx_bytes(["The experiment were conducted well."])
    file_resp = client.post(
        "/v1/proofread/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"dialect": "en-US", "focus": "academic"},
    )
    assert file_resp.status_code == 200
    file_data = file_resp.json()
    assert file_data["filename"] == "paper.docx"
    assert file_data["format"] == "docx"


def test_file_size_limit_enforced(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("MAX_FILE_MB", "1")
    client = TestClient(main.app)

    oversized = b"a" * (1024 * 1024 + 5)
    resp = client.post(
        "/v1/proofread/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert resp.status_code == 413


@pytest.mark.anyio
async def test_gemini_client_parses_mock_http_response():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "key" not in request.url.params
        assert request.headers["x-goog-api-key"] == "fake-key"
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "summary": "Clean overall.",
                                        "issues": [
                                            {
                                                "original": "teh",
                                                "suggestion": "the",
                                                "category": "spelling",
                                                "severity": "error",
                                                "reason": "Typo.",
                                            }
                                        ],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    res = await gemini_client.proofread_chunks(
        ["teh paper"],
        api_key="fake-key",
        model="gemini-2.5-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        transport=transport,
        chunk_delay_s=0.0,
    )
    assert res["issue_count"] == 1
    assert res["issues"][0]["suggestion"] == "the"


@pytest.mark.anyio
async def test_gemini_client_retries_429_and_503(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(gemini_client.asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "2.5"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps({"summary": "OK", "issues": []})}]}}
                ]
            },
        )

    res = await gemini_client.proofread_chunks(
        ["clean text"],
        api_key="fake-key",
        model="gemini-2.5-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        transport=httpx.MockTransport(handler),
        chunk_delay_s=0.0,
        max_retries=3,
        retry_base_delay_s=1.0,
    )
    assert attempts == 3
    assert sleeps == [2.5, 2.0]
    assert res["issue_count"] == 0


@pytest.mark.anyio
async def test_gemini_client_does_not_retry_400_and_raises_after_exhaustion(monkeypatch: pytest.MonkeyPatch):
    async def fake_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(gemini_client.asyncio, "sleep", fake_sleep)

    bad_attempts = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_attempts
        bad_attempts += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(gemini_client.GeminiError, match="400"):
        await gemini_client.proofread_chunks(
            ["text"],
            api_key="fake-key",
            model="gemini-2.5-flash",
            fmt="txt",
            dialect="en-US",
            focus="academic",
            transport=httpx.MockTransport(bad_request_handler),
            chunk_delay_s=0.0,
            max_retries=3,
        )
    assert bad_attempts == 1

    exhaust_attempts = 0

    def always_429_handler(request: httpx.Request) -> httpx.Response:
        nonlocal exhaust_attempts
        exhaust_attempts += 1
        return httpx.Response(429, text="quota exceeded")

    with pytest.raises(gemini_client.GeminiError, match="429"):
        await gemini_client.proofread_chunks(
            ["text"],
            api_key="fake-key",
            model="gemini-2.5-flash",
            fmt="txt",
            dialect="en-US",
            focus="academic",
            transport=httpx.MockTransport(always_429_handler),
            chunk_delay_s=0.0,
            max_retries=2,
        )
    assert exhaust_attempts == 3


@pytest.mark.anyio
async def test_style_rules_and_ignore_terms_prompt_and_filtering():
    captured_prompt = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_prompt
        payload = json.loads(request.content.decode("utf-8"))
        captured_prompt = payload["contents"][0]["parts"][0]["text"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "Reviewed.",
                                            "issues": [
                                                {
                                                    "original": "FastAPI",
                                                    "suggestion": "Fast API",
                                                    "category": "spelling",
                                                    "severity": "warning",
                                                    "reason": "Acronym check.",
                                                },
                                                {
                                                    "original": "teh",
                                                    "suggestion": "the",
                                                    "category": "spelling",
                                                    "severity": "error",
                                                    "reason": "Typo.",
                                                },
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    res = await gemini_client.proofread_chunks(
        ["FastAPI is teh framework."],
        api_key="fake-key",
        model="gemini-2.5-flash",
        fmt="md",
        dialect="en-US",
        focus="academic",
        style_rules="Use active voice in Methods.",
        ignore_terms=["FastAPI"],
        transport=httpx.MockTransport(handler),
        chunk_delay_s=0.0,
    )
    assert "Use active voice in Methods." in captured_prompt
    assert "FastAPI" in captured_prompt
    assert res["issue_count"] == 1
    assert res["issues"][0]["original"] == "teh"


def test_endpoints_forward_style_rules_and_ignore_terms(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    seen: list[dict] = []

    async def fake_proofread_chunks(chunks, **kwargs):
        seen.append(kwargs)
        return {"chunks_processed": len(chunks), "issue_count": 0, "summary": "OK", "issues": []}

    monkeypatch.setattr(main, "proofread_chunks", fake_proofread_chunks)
    client = TestClient(main.app)

    r1 = client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token"},
        json={
            "text": "Sample text.",
            "style_rules": "Prefer Oxford commas.",
            "ignore_terms": ["CIM-APP", "cim-app", "FastAPI"],
        },
    )
    assert r1.status_code == 200
    assert seen[-1]["style_rules"] == "Prefer Oxford commas."
    assert seen[-1]["ignore_terms"] == ["CIM-APP", "FastAPI"]

    r2 = client.post(
        "/v1/proofread/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.txt", b"Sample text.", "text/plain")},
        data={"style_rules": "Use passive voice.", "ignore_terms": "PyTorch, JAX\nPyTorch"},
    )
    assert r2.status_code == 200
    assert seen[-1]["style_rules"] == "Use passive voice."
    assert seen[-1]["ignore_terms"] == ["PyTorch", "JAX"]


def test_cli_saves_markdown_report_and_sends_rules(tmp_path, monkeypatch: pytest.MonkeyPatch):
    paper = tmp_path / "draft.md"
    paper.write_text("The data was analyzed.", encoding="utf-8")
    rules = tmp_path / "rules.md"
    rules.write_text("Use American English.", encoding="utf-8")
    report = tmp_path / "out" / "report.md"

    posted: dict = {}

    class DummyResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "filename": "draft.md",
                "format": "md",
                "dialect": "en-US",
                "focus": "academic",
                "word_count": 4,
                "chunks_processed": 1,
                "issue_count": 1,
                "summary": "One minor style note.",
                "issues": [
                    {
                        "original": "was analyzed",
                        "suggestion": "were analyzed",
                        "category": "grammar",
                        "severity": "warning",
                        "reason": "Plural agreement if referring to multiple points.",
                        "chunk": 1,
                    }
                ],
            }

    def fake_post(url, *, headers, files, data, timeout):
        posted["data"] = data
        return DummyResp()

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setattr(proofread_cli.httpx, "post", fake_post)
    monkeypatch.setattr(
        "sys.argv",
        [
            "proofread_cli.py",
            str(paper),
            "--rules-file",
            str(rules),
            "--ignore",
            "CIM-APP,FastAPI",
            "--out",
            str(report),
        ],
    )
    rc = proofread_cli.main()
    assert rc == 0
    assert posted["data"]["style_rules"] == "Use American English."
    assert posted["data"]["ignore_terms"] == "CIM-APP,FastAPI"
    md = report.read_text(encoding="utf-8")
    assert "# Proofread Report: draft.md" in md
    assert "`was analyzed`" in md
    assert "`were analyzed`" in md


def test_extract_preview_and_include_chunks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    async def fake_proofread_chunks(chunks, **kwargs):
        return {
            "model_used": kwargs.get("model"),
            "chunks_processed": len(chunks),
            "issue_count": 1,
            "summary": "One fix.",
            "issues": [
                {
                    "original": "were conducted",
                    "suggestion": "was conducted",
                    "category": "grammar",
                    "severity": "error",
                    "reason": "Singular verb needed.",
                    "chunk": 1,
                }
            ],
        }

    monkeypatch.setattr(main, "proofread_chunks", fake_proofread_chunks)
    client = TestClient(main.app)

    # /v1/extract requires Bearer auth
    assert client.post("/v1/extract", files={"file": ("note.txt", b"Hello.", "text/plain")}).status_code == 401

    # /v1/extract returns extracted chunks without calling Gemini
    ext_resp = client.post(
        "/v1/extract",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.md", b"# Title\n\nThe experiment were conducted well.", "text/markdown")},
    )
    assert ext_resp.status_code == 200
    ext = ext_resp.json()
    assert ext["filename"] == "paper.md"
    assert ext["format"] == "md"
    assert ext["chunk_count"] == 1
    assert ext["chunks"] == ["# Title\n\nThe experiment were conducted well."]

    # include_chunks=true returns chunks on /v1/proofread and /v1/proofread/file
    txt_resp = client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": "The experiment were conducted well.", "include_chunks": True},
    )
    assert txt_resp.status_code == 200
    assert txt_resp.json()["chunks"] == ["The experiment were conducted well."]

    file_resp = client.post(
        "/v1/proofread/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.txt", b"The experiment were conducted well.", "text/plain")},
        data={"include_chunks": "true"},
    )
    assert file_resp.status_code == 200
    assert file_resp.json()["chunks"] == ["The experiment were conducted well."]


@pytest.mark.anyio
async def test_gemini_client_falls_back_on_503(monkeypatch: pytest.MonkeyPatch):
    async def fake_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(gemini_client.asyncio, "sleep", fake_sleep)
    called_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # URL looks like .../models/<model>:generateContent
        model_name = request.url.path.rsplit("/", 1)[-1].split(":", 1)[0]
        called_models.append(model_name)
        if model_name == "gemini-3.8-flash":
            return httpx.Response(503, text="high demand")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps({"summary": "Clean.", "issues": []})}
                            ]
                        }
                    }
                ]
            },
        )

    res = await gemini_client.proofread_chunks(
        ["Chunk one.", "Chunk two."],
        api_key="fake-key",
        model="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        transport=httpx.MockTransport(handler),
        chunk_delay_s=0.0,
        max_retries=1,
    )
    # Chunk 1 fails primary twice (1 + 1 retry) -> falls back; Chunk 2 goes straight to fallback
    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert res["model_used"] == "gemini-3.5-flash-lite"
    assert res["issue_count"] == 0


def test_apply_edits_to_text_respects_chunks_and_skips_missing():
    text = "The test were conducted early.\n\nLater, the test were conducted again."
    res = apply_edits_to_text(
        text,
        [
            {"original": "were conducted", "suggestion": "was conducted", "chunk": 2},
            {"original": "nonexistent snippet", "suggestion": "x", "chunk": 1},
        ],
        max_chunk_chars=35,
    )
    assert res.applied_count == 1
    assert res.skipped_count == 1
    # Chunk 1 remains untouched; chunk 2 gets the fix
    assert res.text == "The test were conducted early.\n\nLater, the test was conducted again."


def test_apply_edits_to_docx_preserves_runs_namespaces_and_patches_cross_run():
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'mc:Ignorable="w14">'
        "<w:body>"
        '<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>The experiment </w:t></w:r>'
        '<w:r><w:t>were </w:t></w:r><w:r><w:t>conducted well and </w:t></w:r>'
        '<w:r><w:t>teh result holds.</w:t></w:r></w:p>'
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", doc_xml)

    res = apply_edits_to_docx(
        buf.getvalue(),
        [
            {"original": "were conducted", "suggestion": "was conducted", "chunk": 1},
            {"original": "teh result", "suggestion": "the result", "chunk": 1},
        ],
    )
    assert res.applied_count == 2
    assert res.skipped_count == 0

    _, extracted = extract_text("revised.docx", res.content)
    assert extracted == "The experiment was conducted well and the result holds."

    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        assert "[Content_Types].xml" in zf.namelist()
        updated_xml = zf.read("word/document.xml").decode("utf-8")
        assert 'mc:Ignorable="w14"' in updated_xml
        assert "<w:b/>" in updated_xml


def test_apply_endpoints_for_text_tex_docx_and_pdf(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    client = TestClient(main.app)

    # Auth enforced
    assert client.post("/v1/apply", json={"text": "hello", "edits": []}).status_code == 401
    assert client.post("/v1/apply/file", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 401

    # /v1/apply patches raw text
    r_text = client.post(
        "/v1/apply",
        headers={"Authorization": "Bearer secret-token"},
        json={
            "text": "The data were clean and teh plot is clear.",
            "edits": [{"original": "teh plot", "suggestion": "the plot", "chunk": 1}],
        },
    )
    assert r_text.status_code == 200
    assert r_text.json()["text"] == "The data were clean and the plot is clear."
    assert r_text.json()["applied_count"] == 1

    # /v1/apply/file preserves LaTeX % comments in .tex
    tex_src = b"Results show teh gain.\n% keep this comment\nDone.\n"
    r_tex = client.post(
        "/v1/apply/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.tex", tex_src, "text/plain")},
        data={"edits_json": json.dumps([{"original": "teh gain", "suggestion": "the gain"}])},
    )
    assert r_tex.status_code == 200
    assert r_tex.headers["X-Applied-Count"] == "1"
    assert "paper-revised.tex" in r_tex.headers["Content-Disposition"]
    assert r_tex.text == "Results show the gain.\n% keep this comment\nDone.\n"

    # /v1/apply/file patches .docx and returns downloadable docx
    docx_bytes = _make_docx_bytes(["The experiment were conducted well."])
    r_docx = client.post(
        "/v1/apply/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("draft.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"edits_json": json.dumps([{"original": "were conducted", "suggestion": "was conducted"}])},
    )
    assert r_docx.status_code == 200
    assert "draft-revised.docx" in r_docx.headers["Content-Disposition"]
    assert extract_text("draft-revised.docx", r_docx.content) == ("docx", "The experiment was conducted well.")

    # /v1/apply/file converts .pdf to -revised.txt
    pdf_bytes = _make_pdf_bytes("Hello teh world.")
    r_pdf = client.post(
        "/v1/apply/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"edits_json": json.dumps([{"original": "teh world", "suggestion": "the world"}])},
    )
    assert r_pdf.status_code == 200
    assert "paper-revised.txt" in r_pdf.headers["Content-Disposition"]
    assert r_pdf.text == "Hello the world."

    # Bad edits_json rejected cleanly
    r_bad = client.post(
        "/v1/apply/file",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"edits_json": "{not-json"},
    )
    assert r_bad.status_code == 400


def test_ui_serves_interactive_editor_controls():
    client = TestClient(main.app)
    html = client.get("/").text
    assert "Revised Preview" in html
    assert "Download Revised" in html
    assert "Accept All Errors" in html


def test_cli_apply_filters_severity_and_writes_revised_file(tmp_path, monkeypatch: pytest.MonkeyPatch):
    paper = tmp_path / "draft.md"
    paper.write_text("Teh data was shown.", encoding="utf-8")
    calls: list[dict] = []

    class ProofreadResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "filename": "draft.md",
                "format": "md",
                "dialect": "en-US",
                "focus": "academic",
                "word_count": 4,
                "chunks_processed": 1,
                "issue_count": 2,
                "summary": "Two items.",
                "issues": [
                    {
                        "original": "Teh",
                        "suggestion": "The",
                        "category": "spelling",
                        "severity": "error",
                        "reason": "Typo.",
                        "chunk": 1,
                    },
                    {
                        "original": "was shown",
                        "suggestion": "is presented",
                        "category": "academic_tone",
                        "severity": "suggestion",
                        "reason": "Style.",
                        "chunk": 1,
                    },
                ],
            }

    class ApplyResp:
        status_code = 200
        content = b"The data was shown."
        headers = {"X-Applied-Count": "1", "X-Skipped-Count": "0"}

    def fake_post(url, *, headers, files, data, timeout):
        calls.append({"url": url, "data": data})
        return ApplyResp() if url.endswith("/v1/apply/file") else ProofreadResp()

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setattr(proofread_cli.httpx, "post", fake_post)
    monkeypatch.setattr(
        "sys.argv",
        ["proofread_cli.py", str(paper), "--apply", "--apply-severity", "error"],
    )
    rc = proofread_cli.main()
    assert rc == 0
    assert len(calls) == 2
    sent_edits = json.loads(calls[1]["data"]["edits_json"])
    assert len(sent_edits) == 1
    assert sent_edits[0]["original"] == "Teh"
    revised_path = tmp_path / "draft-revised.md"
    assert revised_path.read_bytes() == b"The data was shown."


@pytest.mark.anyio
async def test_chunk_cache_reuses_unchanged_chunks_and_expires(tmp_path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "cache.sqlite3"
    cache = ChunkCache(db_path, ttl_seconds=60.0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        prompt = payload["contents"][0]["parts"][0]["text"]
        calls.append(prompt)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "Reviewed chunk.",
                                            "issues": [
                                                {
                                                    "original": "teh",
                                                    "suggestion": "the",
                                                    "category": "spelling",
                                                    "severity": "error",
                                                    "reason": "Typo.",
                                                }
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    res1 = await gemini_client.proofread_chunks(
        ["Chunk one teh.", "Chunk two teh."],
        api_key="fake-key",
        model="gemini-3.8-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        ignore_terms=["FastAPI", "PyTorch"],
        cache=cache,
        transport=transport,
        chunk_delay_s=0.0,
    )
    assert len(calls) == 2
    assert res1["cache_hits"] == 0
    assert cache.count() == 2

    # Second run: chunk 1 unchanged (even with reordered ignore_terms), chunk 2 modified -> only 1 API call
    res2 = await gemini_client.proofread_chunks(
        ["Chunk one teh.", "Chunk two edited teh."],
        api_key="fake-key",
        model="gemini-3.8-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        ignore_terms=["pytorch", "FastAPI"],
        cache=cache,
        transport=transport,
        chunk_delay_s=0.0,
    )
    assert len(calls) == 3
    assert res2["cache_hits"] == 1
    assert [it["chunk"] for it in res2["issues"]] == [1, 2]

    # TTL expiration removes stale entry
    k = make_cache_key(
        chunk="Chunk one teh.",
        model="gemini-3.8-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        ignore_terms=["FastAPI", "PyTorch"],
    )
    assert cache.get(k) is not None
    monkeypatch.setattr("app.cache.time.time", lambda: 9_999_999_999.0)
    assert cache.get(k) is None


def test_cache_endpoints_and_ui_presets(tmp_path, monkeypatch: pytest.MonkeyPatch):
    cache_db = tmp_path / "api_cache.sqlite3"
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_PATH", str(cache_db))

    c = ChunkCache(cache_db)
    c.set("k1", "Summary.", [])

    client = TestClient(main.app)
    assert client.get("/v1/cache").status_code == 401
    assert client.delete("/v1/cache").status_code == 401

    r_get = client.get("/v1/cache", headers={"Authorization": "Bearer secret-token"})
    assert r_get.status_code == 200
    assert r_get.json() == {"enabled": True, "entries": 1}

    r_del = client.delete("/v1/cache", headers={"Authorization": "Bearer secret-token"})
    assert r_del.status_code == 200
    assert r_del.json() == {"cleared": 1}
    assert client.get("/v1/cache", headers={"Authorization": "Bearer secret-token"}).json()["entries"] == 0

    seen: list[dict] = []

    async def fake_proofread_chunks(chunks, **kwargs):
        seen.append(kwargs)
        return {"chunks_processed": len(chunks), "cache_hits": 0, "issue_count": 0, "summary": "OK", "issues": []}

    monkeypatch.setattr(main, "proofread_chunks", fake_proofread_chunks)
    client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": "Hello world.", "use_cache": False},
    )
    assert seen[-1]["cache"] is None

    client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": "Hello world.", "use_cache": True},
    )
    assert seen[-1]["cache"] is not None

    html = client.get("/").text
    assert "Save Preset" in html
    assert "Clear Cache" in html
    assert "Use chunk cache" in html


def test_cli_loads_thrax_config_thraxignore_and_no_cache(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    paper = tmp_path / "paper.md"
    paper.write_text("Some paper prose.", encoding="utf-8")
    rules = tmp_path / "ieee.md"
    rules.write_text("Use IEEE style.", encoding="utf-8")
    (tmp_path / ".thraxignore").write_text("# Domain acronyms\nCIM-APP\nFastAPI\n", encoding="utf-8")
    (tmp_path / ".thrax.json").write_text(
        json.dumps(
            {
                "dialect": "en-GB",
                "focus": "concise",
                "rules_file": "ieee.md",
                "ignore_terms": ["PyTorch"],
            }
        ),
        encoding="utf-8",
    )

    posted: dict = {}

    class DummyResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "filename": "paper.md",
                "format": "md",
                "dialect": "en-GB",
                "focus": "concise",
                "word_count": 3,
                "chunks_processed": 1,
                "cache_hits": 0,
                "issue_count": 0,
                "summary": "Clean.",
                "issues": [],
            }

    def fake_post(url, *, headers, files, data, timeout):
        posted["data"] = data
        return DummyResp()

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setattr(proofread_cli.httpx, "post", fake_post)
    monkeypatch.setattr("sys.argv", ["proofread_cli.py", str(paper), "--ignore", "fastapi,JAX", "--no-cache"])
    rc = proofread_cli.main()
    assert rc == 0
    assert posted["data"]["dialect"] == "en-GB"
    assert posted["data"]["focus"] == "concise"
    assert posted["data"]["style_rules"] == "Use IEEE style."
    assert posted["data"]["ignore_terms"] == "PyTorch,CIM-APP,FastAPI,JAX"
    assert posted["data"]["use_cache"] == "false"


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_stream_endpoints_emit_sse_events_and_handle_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("MAX_CHUNK_CHARS", "500")

    client = TestClient(main.app)
    assert client.post("/v1/proofread/stream", json={"text": "Test."}).status_code == 401
    assert client.post("/v1/proofread/file/stream", files={"file": ("a.txt", b"Test.", "text/plain")}).status_code == 401

    async def fake_iter(chunks, **kwargs):
        for idx, _chunk in enumerate(chunks, start=1):
            yield {
                "chunk": idx,
                "total": len(chunks),
                "model_used": "gemini-3.8-flash",
                "fallback_triggered": False,
                "cached": idx == 1,
                "summary": f"Part {idx}.",
                "issues": [
                    {
                        "original": f"word{idx}",
                        "suggestion": f"fixed{idx}",
                        "category": "spelling",
                        "severity": "error",
                        "reason": "Typo.",
                        "chunk": idx,
                    }
                ],
            }

    monkeypatch.setattr(main, "iter_proofread_chunks", fake_iter)

    para1 = "A" * 350 + " word1."
    para2 = "B" * 350 + " word2."
    resp = client.post(
        "/v1/proofread/stream",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": f"{para1}\n\n{para2}", "include_chunks": True},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    events = _parse_sse_events(resp.text)
    assert [name for name, _ in events] == ["start", "chunk", "chunk", "done"]
    assert events[0][1]["chunk_count"] == 2
    assert len(events[0][1]["chunks"]) == 2
    assert events[1][1]["cached"] is True
    assert events[3][1]["cache_hits"] == 1
    assert events[3][1]["issue_count"] == 2

    file_resp = client.post(
        "/v1/proofread/file/stream",
        headers={"Authorization": "Bearer secret-token"},
        files={"file": ("paper.txt", f"{para1}\n\n{para2}".encode("utf-8"), "text/plain")},
    )
    assert file_resp.status_code == 200
    file_events = _parse_sse_events(file_resp.text)
    assert file_events[0][1]["filename"] == "paper.txt"
    assert file_events[-1][0] == "done"
    assert file_events[-1][1]["filename"] == "paper.txt"

    async def failing_iter(chunks, **kwargs):
        yield {
            "chunk": 1,
            "total": len(chunks),
            "model_used": "gemini-3.8-flash",
            "fallback_triggered": False,
            "cached": False,
            "summary": "Ok.",
            "issues": [],
        }
        raise gemini_client.GeminiError("Gemini quota exhausted.")

    monkeypatch.setattr(main, "iter_proofread_chunks", failing_iter)
    err_resp = client.post(
        "/v1/proofread/stream",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": f"{para1}\n\n{para2}"},
    )
    err_events = _parse_sse_events(err_resp.text)
    assert [name for name, _ in err_events] == ["start", "chunk", "error"]
    assert "quota exhausted" in err_events[-1][1]["detail"]


def test_ui_includes_stream_progress_and_cli_stream_works(tmp_path, monkeypatch: pytest.MonkeyPatch):
    client = TestClient(main.app)
    html = client.get("/").text
    assert "/v1/proofread/file/stream" in html
    assert "/v1/proofread/stream" in html
    assert "progressWrap" in html
    assert "cancelBtn" in html

    paper = tmp_path / "draft.md"
    paper.write_text("Teh draft.", encoding="utf-8")
    out_md = tmp_path / "report.md"

    sse_lines = [
        'event: start',
        'data: {"filename": "draft.md", "chunk_count": 1, "model": "gemini-3.8-flash"}',
        "",
        'event: chunk',
        'data: {"chunk": 1, "total": 1, "model_used": "gemini-3.8-flash", "cached": false, "fallback_triggered": false, "summary": "Fixed.", "issues": [{"original": "Teh", "suggestion": "The", "category": "spelling", "severity": "error", "reason": "Typo.", "chunk": 1}]}',
        "",
        'event: done',
        'data: {"filename": "draft.md", "format": "md", "dialect": "en-US", "focus": "academic", "word_count": 2, "chunks_processed": 1, "cache_hits": 0, "issue_count": 1, "summary": "Fixed.", "issues": [{"original": "Teh", "suggestion": "The", "category": "spelling", "severity": "error", "reason": "Typo.", "chunk": 1}]}',
        "",
    ]

    class FakeStreamCtx:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        @staticmethod
        def iter_lines():
            return iter(sse_lines)

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setattr(proofread_cli.httpx, "stream", lambda *args, **kwargs: FakeStreamCtx())
    monkeypatch.setattr("sys.argv", ["proofread_cli.py", str(paper), "--stream", "--out", str(out_md)])
    assert proofread_cli.main() == 0
    assert "`Teh`" in out_md.read_text(encoding="utf-8")


def test_docx_extracts_and_patches_tables_footnotes_endnotes_and_breaks():
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>Body line</w:t><w:br/><w:t>teh detail.</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Table</w:t><w:tab/><w:t>teh metric.</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        "</w:body></w:document>"
    )
    footnotes_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>'
        '<w:footnote w:id="1"><w:p><w:r><w:t>Footnote were added.</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )
    endnotes_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:endnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:endnote w:id="1"><w:p><w:r><w:t>Endnote teh check.</w:t></w:r></w:p></w:endnote>'
        "</w:endnotes>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/footnotes.xml", footnotes_xml)
        zf.writestr("word/endnotes.xml", endnotes_xml)

    fmt, extracted = extract_text("rich.docx", buf.getvalue())
    assert fmt == "docx"
    assert "---" not in extracted
    assert extracted == (
        "Body line\nteh detail.\n\n"
        "Table\tteh metric.\n\n"
        "Footnote were added.\n\n"
        "Endnote teh check."
    )

    patched = apply_edits_to_docx(
        buf.getvalue(),
        [
            {"original": "teh detail", "suggestion": "the detail"},
            {"original": "teh metric", "suggestion": "the metric"},
            {"original": "were added", "suggestion": "was added"},
            {"original": "teh check", "suggestion": "the check"},
        ],
    )
    assert patched.applied_count == 4
    assert patched.skipped_count == 0
    _, post = extract_text("rich-revised.docx", patched.content)
    assert post == (
        "Body line\nthe detail.\n\n"
        "Table\tthe metric.\n\n"
        "Footnote was added.\n\n"
        "Endnote the check."
    )


def test_pdf_cleans_hyphenation_wrapped_lines_and_repeated_headers():
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    page_specs = [
        ["IEEE Journal 2026", "This paper presents an algorith-", "mic approach.", "1"],
        ["IEEE Journal 2026", "The system improves", "throughput significantly.", "2"],
        ["IEEE Journal 2026", "Conclusions are strong.", "3"],
    ]
    for lines in page_specs:
        page = writer.add_blank_page(width=400, height=400)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        ops = ["BT /F1 12 Tf"]
        y = 350
        for ln in lines:
            ops.append(f"1 0 0 1 20 {y} Tm ({ln}) Tj")
            y -= 20
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data(" ".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    fmt, text = extract_text("journal.pdf", buf.getvalue())
    assert fmt == "pdf"
    assert "IEEE Journal 2026" not in text
    assert "algorithmic approach." in text
    assert "improves throughput significantly." in text
    assert "\n1\n" not in text and not text.endswith("\n3")


def test_cross_chunk_consistency_and_summary_dedup():
    chunks = [
        "We built a real-time engine in PyTorch to analyze logs. Also visit https://example.com/realtime.",
        "Our real-time pipeline uses PyTorch and PYTORCH modules. We will analyze more.",
        "Later, realtime checks in Pytorch help analyse edge cases.",
    ]
    findings = detect_cross_chunk_consistency(
        chunks,
        dialect="en-US",
        existing_issues=[{"chunk": 3, "original": "analyse edge", "suggestion": "analyze edge"}],
    )
    originals = [item["original"] for item in findings]
    suggestions = [item["suggestion"] for item in findings]
    # Catches "realtime" -> "real-time" and "Pytorch" -> "PyTorch" in chunk 3
    assert any("realtime" in orig and "real-time" in sug for orig, sug in zip(originals, suggestions))
    assert any("Pytorch" in orig and "PyTorch" in sug for orig, sug in zip(originals, suggestions))
    # Skips URL "/realtime", ALL-CAPS "PYTORCH", and already-flagged "analyse"
    assert not any("example.com" in orig for orig in originals)
    assert not any("PYTORCH" in orig for orig in originals)
    assert not any("analyse" in orig for orig in originals)

    # All emitted consistency edits apply cleanly back onto chunk 3 text
    patched = apply_edits_to_text(chunks[2], findings)
    assert patched.applied_count == len(findings)
    assert "real-time" in patched.text
    assert "PyTorch" in patched.text

    # Summary deduplication drops boilerplate repeats & contradictory clean notes
    summary = merge_summaries(
        [
            "No issues found.",
            "Minor grammar fixes needed. Check punctuation.",
            "Minor grammar fixes needed. Clear overall.",
        ],
        findings,
        chunks_processed=3,
    )
    assert summary.count("Minor grammar fixes needed.") == 1
    assert "No issues found." not in summary
    assert "cross-chunk consistency" in summary


@pytest.mark.anyio
async def test_proofread_chunks_and_stream_include_consistency_and_clean_summary(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "summary": "Generally well written.",
                                        "issues": [],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    res = await gemini_client.proofread_chunks(
        [
            "The system uses real-time tracking to analyze data.",
            "Another section tests realtime tracking for users.",
        ],
        api_key="fake-key",
        model="gemini-3.8-flash",
        fmt="txt",
        dialect="en-US",
        focus="academic",
        transport=httpx.MockTransport(handler),
        chunk_delay_s=0.0,
    )
    assert res["issue_count"] == 1
    assert res["issues"][0]["category"] == "consistency"
    assert res["issues"][0]["chunk"] == 2
    assert res["summary"].count("Generally well written.") == 1
    assert "consistency" in res["summary"]

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("MAX_CHUNK_CHARS", "500")

    async def fake_iter(chunks, **kwargs):
        for idx, _c in enumerate(chunks, start=1):
            yield {
                "chunk": idx,
                "total": len(chunks),
                "model_used": "gemini-3.8-flash",
                "fallback_triggered": False,
                "cached": False,
                "summary": "Good prose.",
                "issues": [],
            }

    monkeypatch.setattr(main, "iter_proofread_chunks", fake_iter)
    client = TestClient(main.app)
    p1 = ("A " * 200) + "real-time pipeline."
    p2 = ("B " * 200) + "realtime pipeline."
    resp = client.post(
        "/v1/proofread/stream",
        headers={"Authorization": "Bearer secret-token"},
        json={"text": f"{p1}\n\n{p2}"},
    )
    events = _parse_sse_events(resp.text)
    assert [name for name, _ in events] == ["start", "chunk", "chunk", "consistency", "done"]
    assert events[3][1]["issues"][0]["category"] == "consistency"
    assert events[4][1]["summary"].count("Good prose.") == 1


def test_modular_openapi_tags_health_and_icon_rail_modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("CACHE_ENABLED", "true")

    client = TestClient(main.app)
    health_data = client.get("/health").json()
    assert health_data["status"] == "ok"
    assert health_data["model"] == "gemini-3.8-flash"
    assert health_data["fallback_model"] == "gemini-3.5-flash-lite"
    assert health_data["cache_enabled"] is True

    schema = client.get("/openapi.json").json()
    tag_names = [t["name"] for t in schema.get("tags", [])]
    assert tag_names == [
        "Proofreading",
        "Patch & Export",
        "Document Extraction",
        "Cache Management",
        "System & UI",
    ]
    assert schema["paths"]["/v1/proofread/stream"]["post"]["tags"] == ["Proofreading"]
    assert schema["paths"]["/v1/apply/file"]["post"]["tags"] == ["Patch & Export"]
    assert schema["paths"]["/v1/extract"]["post"]["tags"] == ["Document Extraction"]
    assert schema["paths"]["/v1/cache"]["get"]["tags"] == ["Cache Management"]

    html = client.get("/").text
    for mod in ("studio", "export", "inspect", "rules", "cache", "api"):
        assert f'data-module="{mod}"' in html


@pytest.mark.anyio
async def test_gemini_error_redacts_secret_and_docx_zip_bomb_rejected(tmp_path):
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed talking with secret-abc-123 at {request.url}", request=request)

    with pytest.raises(gemini_client.GeminiTransientError) as exc_info:
        await gemini_client.proofread_chunks(
            ["hello"],
            api_key="secret-abc-123",
            model="gemini-3.8-flash",
            fmt="txt",
            dialect="en-US",
            focus="academic",
            transport=httpx.MockTransport(failing_handler),
            chunk_delay_s=0.0,
            max_retries=0,
        )
    assert "secret-abc-123" not in str(exc_info.value)

    # Craft a tiny valid .docx exceeding a tight max_docx_uncompressed_bytes cap
    docx_bytes = _make_docx_bytes(["A" * 5000])
    with pytest.raises(ValueError, match="safety size limit"):
        extract_text("bomb.docx", docx_bytes, max_docx_uncompressed_bytes=1024)
    with pytest.raises(ValueError, match="safety size limit"):
        apply_edits_to_docx(docx_bytes, [{"original": "A", "suggestion": "B"}], max_uncompressed_bytes=1024)


def test_cache_max_entries_pruning_rate_limit_byok_and_security_headers(tmp_path, monkeypatch: pytest.MonkeyPatch):
    cache = ChunkCache(tmp_path / "bounded.sqlite3", ttl_seconds=60.0, max_entries=2)
    cache.set("k1", "s1", [])
    cache.set("k2", "s2", [])
    cache.set("k3", "s3", [])
    assert cache.count() == 2
    assert cache.get("k1") is None
    assert cache.get("k3") is not None

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("RATE_LIMIT_RPM", "3")
    monkeypatch.setenv("ALLOW_CLIENT_GEMINI_KEY", "true")

    seen_keys: list[str] = []

    async def fake_proofread_chunks(chunks, **kwargs):
        seen_keys.append(kwargs["api_key"])
        return {"chunks_processed": len(chunks), "cache_hits": 0, "issue_count": 0, "summary": "OK", "issues": []}

    monkeypatch.setattr(main, "proofread_chunks", fake_proofread_chunks)
    client = TestClient(main.app)

    # Security headers & favicon
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.headers["content-type"]
    assert fav.headers["X-Content-Type-Options"] == "nosniff"
    assert fav.headers["X-Frame-Options"] == "DENY"
    assert fav.headers["Referrer-Policy"] == "no-referrer"

    # BYOK X-Gemini-Key overrides empty server GEMINI_API_KEY
    r1 = client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token", "X-Gemini-Key": "byok-key-1"},
        json={"text": "Hello world."},
    )
    assert r1.status_code == 200
    assert seen_keys == ["byok-key-1"]

    # Disabling BYOK blocks X-Gemini-Key with 403
    monkeypatch.setenv("ALLOW_CLIENT_GEMINI_KEY", "false")
    r2 = client.post(
        "/v1/proofread",
        headers={"Authorization": "Bearer secret-token", "X-Gemini-Key": "byok-key-2"},
        json={"text": "Hello world."},
    )
    assert r2.status_code == 403

    # 3rd request allowed, 4th within 60s hits RATE_LIMIT_RPM=3 -> 429
    monkeypatch.setenv("GEMINI_API_KEY", "server-key")
    r3 = client.post("/v1/proofread", headers={"Authorization": "Bearer secret-token"}, json={"text": "Hello."})
    assert r3.status_code == 200
    r4 = client.post("/v1/proofread", headers={"Authorization": "Bearer secret-token"}, json={"text": "Hello."})
    assert r4.status_code == 429


@pytest.mark.anyio
async def test_concurrency_cap_returns_429_when_busy(monkeypatch: pytest.MonkeyPatch):
    import asyncio

    monkeypatch.setenv("API_TOKEN", "secret-token")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("MAX_CONCURRENT_PROOFREADS", "1")
    monkeypatch.setenv("RATE_LIMIT_RPM", "0")

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_proofread_chunks(chunks, **kwargs):
        started.set()
        await release.wait()
        return {"chunks_processed": len(chunks), "cache_hits": 0, "issue_count": 0, "summary": "OK", "issues": []}

    monkeypatch.setattr(main, "proofread_chunks", slow_proofread_chunks)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        t1 = asyncio.create_task(
            ac.post("/v1/proofread", headers={"Authorization": "Bearer secret-token"}, json={"text": "One."})
        )
        await started.wait()
        r2 = await ac.post("/v1/proofread", headers={"Authorization": "Bearer secret-token"}, json={"text": "Two."})
        assert r2.status_code == 429
        release.set()
        r1 = await t1
        assert r1.status_code == 200
