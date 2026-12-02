"""
extraction/extractor.py
=======================
Core text-extraction logic for PDF and TXT files.

Public API
----------
extract_text(file_path) -> list[dict]
    Returns a list of ``{"page": int, "text": str}`` dicts – one per page for
    PDFs, one item (page=1) for TXT files.

ExtractionError
    Raised when extraction cannot produce usable text.  Always includes a
    human-readable ``reason`` attribute so callers (and Muniba's pipeline)
    can log or surface the problem without swallowing it.

Design rules (from task sheet)
-------------------------------
- If a file gives no text (scanned PDF), **do not hide it**.  Raise
  ``ExtractionError`` with a clear message.
- OCR is **not** in scope.
- Page numbers must be preserved exactly (1-based).
- Caller decides what to do with the error – this module never silently
  returns empty lists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ExtractionError(Exception):
    """
    Raised when text extraction fails or produces unusable output.

    Attributes:
        file_path: Path to the file that caused the problem.
        reason:    Human-readable description of what went wrong.
    """

    def __init__(self, file_path: Union[str, Path], reason: str) -> None:
        self.file_path = str(file_path)
        self.reason = reason
        super().__init__(f"ExtractionError [{self.file_path}]: {reason}")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Files larger than this are rejected before any reading attempt.
# Protects against OOM on unbounded read_text() / fitz.open() calls.
# Override at module level if your use-case requires larger files:
#   import extraction.extractor as ext; ext.MAX_FILE_SIZE_BYTES = 200 * 1024 * 1024
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024   # 50 MB

# Encodings tried in order for TXT files.
# utf-8-sig strips the UTF-8 BOM that Windows tools often prepend.
_TXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_text(file_path: Union[str, Path]) -> list[dict]:
    """
    Extract text from a PDF or TXT file.

    Args:
        file_path: Path to the source file.  Must end with ``.pdf`` or
                   ``.txt`` (case-insensitive).

    Returns:
        A list of page dicts::

            [
                {"page": 1, "text": "...page one text..."},
                {"page": 2, "text": "...page two text..."},
            ]

        For TXT files the list always has exactly one item (``"page": 1``).
        For PDFs, one dict is returned per physical page.  Blank pages are
        included with ``"text": ""``.

    Raises:
        ExtractionError: If the file does not exist, is empty, exceeds the
            50 MB size limit, is an unsupported format, or is a scanned PDF
            that yields no selectable text on any page.
    """
    path = Path(file_path)
    _validate_path(path)

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    elif suffix == ".txt":
        return _extract_txt(path)
    else:
        raise ExtractionError(
            path,
            f"Unsupported file type '{suffix}'. Only .pdf and .txt are supported.",
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_path(path: Path) -> None:
    """Raise ExtractionError for missing, zero-byte, or oversized files."""
    if not path.exists():
        raise ExtractionError(path, "File does not exist.")
    if not path.is_file():
        raise ExtractionError(path, "Path points to a directory, not a file.")
    if path.stat().st_size == 0:
        raise ExtractionError(path, "File is empty (0 bytes).")
    if path.stat().st_size > MAX_FILE_SIZE_BYTES:
        size_mb = path.stat().st_size / (1024 * 1024)
        limit_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
        raise ExtractionError(
            path,
            f"File is too large ({size_mb:.1f} MB). "
            f"Maximum supported size is {limit_mb:.0f} MB. "
            "Split the file into smaller parts before processing.",
        )


def _extract_pdf(path: Path) -> list[dict]:
    """
    Use PyMuPDF (fitz) to extract text page-by-page.

    Uses a ``with`` block so the document is always closed, even if an error
    occurs mid-extraction.  Pages that yield only whitespace are recorded with
    an empty string – the caller can decide whether to skip them.  If *every*
    page is empty (scanned PDF) an ``ExtractionError`` is raised immediately
    so the problem is visible.

    Returns:
        List of ``{"page": <1-based int>, "text": <str>}`` dicts, one per page.

    Raises:
        ExtractionError: If PyMuPDF is not installed, the file cannot be
            opened as a PDF, it has no pages, every page is image-only
            (scanned), or a per-page extraction error occurs.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ExtractionError(
            path,
            "PyMuPDF is not installed. Run: pip install PyMuPDF",
        ) from exc

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError(
            path, f"Could not open PDF: {exc}"
        ) from exc

    with doc:
        if doc.page_count == 0:
            raise ExtractionError(path, "PDF contains no pages.")

        pages: list[dict] = []
        total_chars = 0

        for page_num in range(doc.page_count):
            try:
                page = doc.load_page(page_num)
                raw_text: str = page.get_text("text")   # UTF-8, layout preserved
            except Exception as exc:
                raise ExtractionError(
                    path,
                    f"Failed to extract text from page {page_num + 1}: {exc}",
                ) from exc

            cleaned_text: str = raw_text.strip()
            pages.append({"page": page_num + 1, "text": cleaned_text})
            total_chars += len(cleaned_text)

    if total_chars == 0:
        raise ExtractionError(
            path,
            "PDF appears to be scanned (no selectable text on any page). "
            "OCR is not supported in this project.",
        )

    return pages


def _extract_txt(path: Path) -> list[dict]:
    """
    Read a plain-text file and return it as a single-page result.

    Encoding is detected by trying each entry in ``_TXT_ENCODINGS`` in order:
      1. ``utf-8-sig`` – UTF-8 with optional BOM (common from Windows tools).
      2. ``utf-8``     – standard UTF-8 without BOM.
      3. ``cp1252``    – Windows-1252 / Western European fallback.

    Returns:
        A one-item list: ``[{"page": 1, "text": <full file content>}]``.

    Raises:
        ExtractionError: If none of the tried encodings succeed, or if the
            decoded text contains no non-whitespace characters.
    """
    text: str | None = None
    for encoding in _TXT_ENCODINGS:
        try:
            text = path.read_text(encoding=encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if text is None:
        raise ExtractionError(
            path,
            f"Could not decode file with any of the tried encodings "
            f"({', '.join(_TXT_ENCODINGS)}). "
            "Please save the file with UTF-8 encoding.",
        )

    if not text.strip():
        raise ExtractionError(path, "TXT file contains no readable text.")

    return [{"page": 1, "text": text.strip()}]
