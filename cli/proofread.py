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
    parser.add_argument("--url", default=os.getenv("PROOFREAD_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--dialect", default="en-US", choices=["en-US", "en-GB"])
    parser.add_argument("--focus", default="academic", choices=["academic", "standard", "concise", "grammar_only"])
    parser.add_argument("--rules-file", type=Path, default=None, help="Optional file with custom style rules.")
    parser.add_argument("--ignore", default="", help="Comma-separated protected terms not to flag.")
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

    form_data = {"dialect": args.dialect, "focus": args.focus}
    if args.rules_file is not None:
        if not args.rules_file.is_file():
            print(f"Error: Rules file not found: {args.rules_file}", file=sys.stderr)
            return 1
        form_data["style_rules"] = args.rules_file.read_text(encoding="utf-8")
    if args.ignore.strip():
        form_data["ignore_terms"] = args.ignore.strip()

    with args.file.open("rb") as fh:
        resp = httpx.post(
            f"{args.url.rstrip('/')}/v1/proofread/file",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": (args.file.name, fh)},
            data=form_data,
            timeout=180.0,
        )

    if resp.status_code >= 400:
        print(f"API error ({resp.status_code}): {resp.text}", file=sys.stderr)
        return 1

    data = resp.json()
    print(f"File: {data.get('filename')} | Words: {data['word_count']} | Chunks: {data['chunks_processed']} | Issues: {data['issue_count']}")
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
                f"{args.url.rstrip('/')}/v1/apply/file",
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
