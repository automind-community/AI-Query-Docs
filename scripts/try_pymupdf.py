"""
scripts/try_pymupdf.py
======================
Day 1 exploration script – manually tests extraction on every file in
samples/ and prints a per-file report showing page count, character count,
and any problems detected.

Run from project root:
    python scripts/try_pymupdf.py

Output is also written to: extraction_notes.md
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

# Allow running from project root without installing the package.
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from extraction import extract_text, ExtractionError

SAMPLES_DIR = PROJECT_ROOT / "samples"
NOTES_PATH  = PROJECT_ROOT / "extraction_notes.md"


def _preview(text: str, max_chars: int = 120) -> str:
    """Return a one-line preview of text."""
    flat = " ".join(text.split())
    return flat[:max_chars] + ("…" if len(flat) > max_chars else "")


def run() -> None:
    sample_files = sorted(SAMPLES_DIR.glob("*"))
    if not sample_files:
        print(f"No files found in {SAMPLES_DIR}. Run scripts/create_sample_pdfs.py first.")
        return

    print(f"Found {len(sample_files)} file(s) in {SAMPLES_DIR}\n")
    print("=" * 70)

    report_lines: list[str] = [
        "# Extraction Notes – Day 1\n",
        f"Processed {len(sample_files)} file(s) from `samples/`.\n",
        "",
        "---",
        "",
    ]

    for filepath in sample_files:
        if filepath.name.startswith("."):
            continue

        print(f"\n📄  {filepath.name}")
        print("-" * 50)

        status = "OK"
        notes  = []
        pages_info: list[str] = []

        try:
            pages = extract_text(filepath)
            total_chars = sum(len(p["text"]) for p in pages)
            empty_pages = [p["page"] for p in pages if not p["text"].strip()]

            print(f"  Pages returned : {len(pages)}")
            print(f"  Total chars    : {total_chars:,}")

            if empty_pages:
                print(f"  ⚠️  Empty pages : {empty_pages}")
                notes.append(f"Empty page(s): {empty_pages}")
                status = "WARNING"

            for p in pages:
                preview = _preview(p["text"]) if p["text"].strip() else "(empty)"
                page_line = f"  Page {p['page']:>2}: {preview}"
                print(page_line)
                pages_info.append(f"- Page {p['page']}: {preview}")

        except ExtractionError as exc:
            status = "ERROR"
            notes.append(str(exc))
            print(f"  ❌ ExtractionError: {exc.reason}")

        except Exception as exc:
            status = "UNEXPECTED ERROR"
            notes.append(str(exc))
            print(f"  ❌ Unexpected error: {exc}")

        # Build report section for this file
        report_lines += [
            f"### `{filepath.name}`",
            "",
            f"**Status:** {status}  ",
            f"**Type:** `{filepath.suffix.lower()}`  ",
        ]
        if pages_info:
            report_lines.append(f"**Pages:** {len(pages_info)}  ")
            report_lines.append("")
            report_lines.append("Page previews:")
            report_lines.append("")
            report_lines += pages_info
        if notes:
            report_lines.append("")
            report_lines.append("**Notes:**")
            for n in notes:
                report_lines.append(f"- {n}")
        report_lines += ["", "---", ""]

    print("\n" + "=" * 70)
    print(f"\nReport written to: {NOTES_PATH}")

    report_lines += [
        "## Summary",
        "",
        "| File | Status |",
        "|------|--------|",
    ]
    for filepath in sample_files:
        if not filepath.name.startswith("."):
            report_lines.append(f"| `{filepath.name}` | see above |")

    NOTES_PATH.write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    run()
