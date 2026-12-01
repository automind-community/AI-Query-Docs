"""
chunking/chunker.py
===================
Splits extraction output (list of ``{page, text}`` dicts) into smaller
overlapping chunks suitable for embedding and retrieval.

Public API
----------
chunk_pages(pages, chunk_size, overlap) -> list[dict]
    Returns ``[{"text": str, "page": int, "index": int}, ...]``.

ChunkingError
    Raised for invalid inputs (empty page list, bad size/overlap values,
    wrong types for chunk_size, overlap, page numbers, or text).

Chunking strategy
-----------------
Word-based sliding window:

1. Concatenate all page text into a flat stream of ``(word, page_number)``
   pairs, preserving which page each word came from.
2. Slide a fixed-width window of ``chunk_size`` words across the stream with
   a step of ``chunk_size - overlap`` words between consecutive windows.
3. Each window becomes one chunk.  The ``page`` value is the page number of
   the *first* word in that window — if the window spans a page boundary the
   start page is used, which is unambiguous.

The strategy is purely word-based (split on whitespace).  It does not
detect or preserve sentence boundaries.

Defaults (tuneable):
    chunk_size = 300 words  (≈ 1-2 paragraphs)
    overlap    = 50  words  (keeps context across chunk boundaries)

These numbers are intentionally simple and easy to override for the
embedding experiments on Day 3.
"""

from __future__ import annotations

from typing import Union


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ChunkingError(Exception):
    """Raised when chunking inputs are invalid."""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 300   # words per chunk
DEFAULT_OVERLAP    = 50    # words of overlap between adjacent chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict]:
    """
    Split a list of page dicts into overlapping word-window chunks.

    Args:
        pages:      Output of ``extraction.extract_text()`` – a list of
                    ``{"page": int, "text": str}`` dicts.
        chunk_size: Maximum number of words per chunk (default 300).
        overlap:    Number of words shared between consecutive chunks
                    (default 50).  Must be less than ``chunk_size``.

    Returns:
        List of chunk dicts::

            [
                {"text": "...", "page": 1, "index": 0},
                {"text": "...", "page": 1, "index": 1},
                ...
            ]

        ``index`` is the global 0-based chunk position across the document.
        ``page`` is the page number of the first word in the chunk.

    Raises:
        ChunkingError: If ``pages`` is empty, ``chunk_size`` < 1, or
            ``overlap`` >= ``chunk_size``.
    """
    _validate_inputs(pages, chunk_size, overlap)

    # Build a flat list of (word, page_number) pairs.
    word_stream: list[tuple[str, int]] = _build_word_stream(pages)

    if not word_stream:
        # All pages had empty text – return empty list (no error; the
        # extraction module already screened for fully-empty documents).
        return []

    step = chunk_size - overlap
    chunks: list[dict] = []
    index = 0
    pos = 0

    while pos < len(word_stream):
        window = word_stream[pos : pos + chunk_size]
        chunk_text = " ".join(w for w, _ in window)
        chunk_page = window[0][1]   # page of the first word in this window

        chunks.append({
            "text":  chunk_text,
            "page":  chunk_page,
            "index": index,
        })

        index += 1
        pos += step

    return chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_inputs(pages: list[dict], chunk_size: int, overlap: int) -> None:
    if not pages:
        raise ChunkingError("pages list is empty – nothing to chunk.")
    # bool is a subclass of int in Python (True == 1, False == 0).
    # We reject it explicitly so callers get a clear error instead of silent
    # misuse (e.g. chunk_size=True would otherwise silently mean chunk_size=1).
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ChunkingError(
            f"chunk_size must be an int, got {type(chunk_size).__name__}."
        )
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ChunkingError(
            f"overlap must be an int, got {type(overlap).__name__}."
        )
    if chunk_size < 1:
        raise ChunkingError(f"chunk_size must be >= 1, got {chunk_size}.")
    if overlap < 0:
        raise ChunkingError(f"overlap must be >= 0, got {overlap}.")
    if overlap >= chunk_size:
        raise ChunkingError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
        )
    for i, p in enumerate(pages):
        if not isinstance(p, dict):
            raise ChunkingError(f"pages[{i}] is not a dict.")
        if "page" not in p or "text" not in p:
            raise ChunkingError(
                f"pages[{i}] is missing 'page' or 'text' key: {p}"
            )
        if isinstance(p["page"], bool) or not isinstance(p["page"], int):
            raise ChunkingError(
                f"pages[{i}]['page'] must be an int, "
                f"got {type(p['page']).__name__}."
            )
        if p["page"] < 1:
            raise ChunkingError(
                f"pages[{i}]['page'] must be >= 1 (1-based), "
                f"got {p['page']}."
            )
        if not isinstance(p["text"], str):
            raise ChunkingError(
                f"pages[{i}]['text'] must be a str, "
                f"got {type(p['text']).__name__}."
            )


def _build_word_stream(pages: list[dict]) -> list[tuple[str, int]]:
    """
    Flatten pages into a list of ``(word, page_number)`` tuples.

    Words are split on whitespace.  Empty strings are skipped.
    """
    stream: list[tuple[str, int]] = []
    for page_dict in pages:
        page_num: int = page_dict["page"]
        text: str = page_dict.get("text", "") or ""
        for word in text.split():
            if word:
                stream.append((word, page_num))
    return stream
