# Thrax API

Personal FastAPI service (named after Dionysius Thrax) running on `localhost` to proofread `.docx`, `.pdf`, `.tex`, `.md`, and `.txt` papers using the Gemini API free tier.

## 1. Configure `.env`
Copy `.env.example` to `.env` and fill in your values:
- `GEMINI_API_KEY`: your free key from Google AI Studio
- `API_TOKEN`: any long random secret string (used as your Bearer token)

```powershell
Copy-Item .env.example .env
```

## 2. Start the server on `localhost`
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```
*(Or `uvicorn main:app ...` via the root entrypoint.)*

- Web UI: `http://127.0.0.1:8000/` (6-icon modular Editorial Proofing Press: Proofread Studio with live SSE progress, Revise & Export redline/clean diff, Document Inspector, Presets & Consistency Ledger, Cache & Models telemetry, and API/CLI Workbench)
- Swagger UI: `http://127.0.0.1:8000/docs` (grouped by `Proofreading`, `Patch & Export`, `Document Extraction`, `Cache Management`, and `System & UI` — click **Authorize**, enter your `API_TOKEN`, and test endpoints directly)

## 3. Use from the CLI
```powershell
.\.venv\Scripts\python.exe -m cli.proofread path\to\paper.docx --dialect en-US --focus academic
```
Optional flags:
- `--rules-file rules.md` — custom style rules / manuscript guidelines
- `--ignore "CIM-APP,FastAPI"` — comma-separated protected terms not to flag
- `--config .thrax.json` — preset config JSON (auto-loads `.thrax.json` and `.thraxignore` from the current/file folder)
- `--no-cache` — bypass server chunk cache for a fresh Gemini pass
- `--stream` — stream live chunk-by-chunk progress while proofreading
- `--out report.md` — save a formatted Markdown review report
- `--apply` — write a revised copy with fixes applied (`paper-revised.docx`; `.txt` for `.pdf`)
- `--apply-out revised.docx` — custom output path for the revised file (implies `--apply`)
- `--apply-severity {all,error,warning}` — filter which severities `--apply` applies (default: `all`)

## Run tests
```powershell
.\.venv\Scripts\pytest.exe -q
```
