"""Simple CLI client for Thrax API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def format_markdown_report(data: dict) -> str:
    """Format an API proofread response as a readable Markdown review report."""
    lines = [
        f"# Proofread Report: {data.get('filename') or 'Text'}",
        "",
        f"- **Format:** `{data.get('format', '?')}` | **Dialect:** `{data.get('dialect', '?')}` | **Focus:** `{data.get('focus', '?')}`",
        f"- **Words:** {data.get('word_count', 0)} | **Chunks:** {data.get('chunks_processed', 0)} | **Issues:** {data.get('issue_count', 0)}",
    ]
    if data.get("summary"):
        lines.extend(["", "## Summary", "", data["summary"]])
    issues = data.get("issues", [])
    lines.extend(["", "## Issues", ""])
    if not issues:
        lines.append("No issues found.")
    for idx, issue in enumerate(issues, start=1):
        lines.extend(
            [
                f"### {idx}. [{issue['severity']}] {issue['category']} (chunk {issue.get('chunk', '?')})",
                f"- **Original:** `{issue['original']}`",
                f"- **Suggestion:** `{issue['suggestion']}`",
                f"- **Reason:** {issue['reason']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _load_cli_config(config_path: Path | None) -> tuple[dict, Path | None]:
    """Load optional .thrax.json project config from explicit path or CWD."""
    target = config_path if config_path is not None else (Path.cwd() / ".thrax.json")
    if not target.is_file():
        if config_path is not None:
            raise ValueError(f"Config file not found: {config_path}")
        return {}, None
    try:
        parsed = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {target}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Config in {target} must be a JSON object.")
    return parsed, target


def _load_ignore_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    terms: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms


def _merge_ignore_terms(*sources: list[str] | str | None) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for src in sources:
        if not src:
            continue
        items = src.split(",") if isinstance(src, str) else src
        for item in items:
            term = str(item).strip()
            key = term.lower()
            if term and key not in seen:
                seen.add(key)
                merged.append(term)
    return merged


def _stream_file_proofread(url: str, token: str, file_path: Path, form_data: dict) -> dict | None:
    """Stream chunk progress via SSE and return the final proofread payload, or None on error."""
    done_payload: dict | None = None
    event_name = "message"
    data_lines: list[str] = []

    def _flush_event() -> tuple[bool, dict | None]:
        nonlocal event_name, data_lines
        if not data_lines:
            event_name = "message"
            return True, None
        payload = json.loads("\n".join(data_lines))
        cur_event = event_name
        event_name = "message"
        data_lines = []
        if cur_event == "start":
            print(
                f"Streaming {payload.get('filename') or file_path.name} "
                f"({payload.get('chunk_count', '?')} chunk(s), model: {payload.get('model', '?')})..."
            )
        elif cur_event == "chunk":
            tag = "cached" if payload.get("cached") else ("fallback" if payload.get("fallback_triggered") else "live")
            print(
                f"  [{payload['chunk']}/{payload['total']}] {payload['model_used']} ({tag}) "
                f"- {len(payload.get('issues', []))} issue(s)"
            )
        elif cur_event == "consistency":
            print(f"  [consistency] +{len(payload.get('issues', []))} cross-chunk issue(s)")
        elif cur_event == "error":
            print(f"Stream error: {payload.get('detail', 'Unknown error')}", file=sys.stderr)
            return False, None
        elif cur_event == "done":
            return True, payload
        return True, None

    with file_path.open("rb") as fh:
        with httpx.stream(
            "POST",
            f"{url.rstrip('/')}/v1/proofread/file/stream",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": (file_path.name, fh)},
            data=form_data,
            timeout=httpx.Timeout(120.0, connect=15.0),
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                print(f"API error ({resp.status_code}): {body}", file=sys.stderr)
                return None
            for line in resp.iter_lines():
                if not line:
                    ok, payload = _flush_event()
                    if not ok:
                        return None
                    if payload is not None:
                        done_payload = payload
                elif line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            ok, payload = _flush_event()
            if not ok:
                return None
            if payload is not None:
                done_payload = payload

    if done_payload is None:
        print("Stream ended unexpectedly without a final result.", file=sys.stderr)
    return done_payload


def _select_issues_to_apply(issues: list[dict], severity_mode: str) -> list[dict]:
    if severity_mode == "error":
        allowed = {"error"}
    elif severity_mode == "warning":
        allowed = {"error", "warning"}
    else:
        allowed = {"error", "warning", "suggestion"}
    return [it for it in issues if it.get("severity") in allowed]


def main() -> int:
    parser = argparse.ArgumentParser(description="Proofread a paper (.docx, .pdf, .tex, .md, .txt) via localhost API.")
    parser.add_argument("file", type=Path, help="Path to the paper file.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to .thrax.json preset config.")
    parser.add_argument("--url", default=None)
    parser.add_argument("--dialect", default=None, choices=["en-US", "en-GB"])
    parser.add_argument("--focus", default=None, choices=["academic", "standard", "concise", "grammar_only"])
    parser.add_argument("--rules-file", type=Path, default=None, help="Optional file with custom style rules.")
    parser.add_argument("--ignore", default="", help="Comma-separated protected terms not to flag.")
    parser.add_argument("--no-cache", action="store_true", help="Bypass server chunk cache for a fresh Gemini pass.")
    parser.add_argument("--stream", action="store_true", help="Stream live chunk-by-chunk progress from /v1/proofread/file/stream.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save a Markdown report.")
    parser.add_argument("--apply", action="store_true", help="Write a revised file with accepted fixes applied.")
    parser.add_argument("--apply-out", type=Path, default=None, help="Output path for revised file (implies --apply).")
    parser.add_argument(
        "--apply-severity",
        default="all",
        choices=["all", "error", "warning"],
        help="Issues to apply with --apply: all, error (errors only), or warning (errors + warnings).",
    )
    args = parser.parse_args()

    token = os.getenv("API_TOKEN", "").strip()
    if not token:
        print("Error: API_TOKEN is not set in .env or environment.", file=sys.stderr)
        return 1
    if not args.file.is_file():
        print(f"Error: File not found: {args.file}", file=sys.stderr)
        return 1

    try:
        cfg, cfg_path = _load_cli_config(args.config)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    url = args.url or cfg.get("url") or os.getenv("PROOFREAD_API_URL", "http://127.0.0.1:8000")
    dialect = args.dialect or cfg.get("dialect") or "en-US"
    focus = args.focus or cfg.get("focus") or "academic"
    no_cache = args.no_cache or bool(cfg.get("no_cache", False))

    form_data = {"dialect": dialect, "focus": focus}
    if args.rules_file is not None:
        if not args.rules_file.is_file():
            print(f"Error: Rules file not found: {args.rules_file}", file=sys.stderr)
            return 1
        form_data["style_rules"] = args.rules_file.read_text(encoding="utf-8")
    elif cfg.get("rules_file"):
        rules_path = Path(cfg["rules_file"])
        if not rules_path.is_absolute() and cfg_path is not None:
            rules_path = cfg_path.parent / rules_path
        if not rules_path.is_file():
            print(f"Error: Rules file in config not found: {rules_path}", file=sys.stderr)
            return 1
        form_data["style_rules"] = rules_path.read_text(encoding="utf-8")
    elif isinstance(cfg.get("style_rules"), str) and cfg["style_rules"].strip():
        form_data["style_rules"] = cfg["style_rules"].strip()

    ignore_files = [Path.cwd() / ".thraxignore"]
    file_ignore = args.file.resolve().parent / ".thraxignore"
    if file_ignore != ignore_files[0].resolve():
        ignore_files.append(file_ignore)
    merged_ignores = _merge_ignore_terms(
        cfg.get("ignore_terms"),
        *[_load_ignore_file(p) for p in ignore_files],
        args.ignore,
    )
    if merged_ignores:
        form_data["ignore_terms"] = ",".join(merged_ignores)
    if no_cache:
        form_data["use_cache"] = "false"

    if args.stream:
        data = _stream_file_proofread(url, token, args.file, form_data)
        if data is None:
            return 1
    else:
        with args.file.open("rb") as fh:
            resp = httpx.post(
                f"{url.rstrip('/')}/v1/proofread/file",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (args.file.name, fh)},
                data=form_data,
                timeout=180.0,
            )

        if resp.status_code >= 400:
            print(f"API error ({resp.status_code}): {resp.text}", file=sys.stderr)
            return 1

        data = resp.json()
    cache_note = f" | Cached: {data['cache_hits']}/{data['chunks_processed']}" if data.get("cache_hits") else ""
    print(
        f"File: {data.get('filename')} | Words: {data['word_count']} | "
        f"Chunks: {data['chunks_processed']}{cache_note} | Issues: {data['issue_count']}"
    )
    if data.get("summary"):
        print(f"\nSummary: {data['summary']}")
    for idx, issue in enumerate(data.get("issues", []), start=1):
        print(f"\n[{idx}] ({issue['severity']} / {issue['category']}) chunk {issue.get('chunk', '?')}")
        print(f"  Original:   {issue['original']}")
        print(f"  Suggestion: {issue['suggestion']}")
        print(f"  Reason:     {issue['reason']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(format_markdown_report(data), encoding="utf-8")
        print(f"\nSaved report to {args.out}")

    if args.apply or args.apply_out is not None:
        selected = _select_issues_to_apply(data.get("issues", []), args.apply_severity)
        if not selected and args.apply_out is None:
            print("\nNo matching issues to apply.")
            return 0
        edits = [
            {
                "original": it["original"],
                "suggestion": it["suggestion"],
                "chunk": it.get("chunk"),
            }
            for it in selected
        ]
        with args.file.open("rb") as fh:
            apply_resp = httpx.post(
                f"{url.rstrip('/')}/v1/apply/file",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (args.file.name, fh)},
                data={"edits_json": json.dumps(edits)},
                timeout=60.0,
            )
        if apply_resp.status_code >= 400:
            print(f"Apply error ({apply_resp.status_code}): {apply_resp.text}", file=sys.stderr)
            return 1
        if args.apply_out is not None:
            out_path = args.apply_out
        else:
            out_ext = ".txt" if args.file.suffix.lower() == ".pdf" else args.file.suffix
            out_path = args.file.with_name(f"{args.file.stem}-revised{out_ext}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(apply_resp.content)
        applied = apply_resp.headers.get("X-Applied-Count", str(len(edits)))
        skipped = apply_resp.headers.get("X-Skipped-Count", "0")
        print(f"\nSaved revised file to {out_path} ({applied} applied, {skipped} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
