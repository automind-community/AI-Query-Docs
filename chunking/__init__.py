"""
chunking package
================
Provides :func:`chunk_pages` – takes the output of the extraction module
and returns a flat list of chunk dicts consumed by Muniba's database /
embeddings pipeline.

Output contract:

    [
        {"text": "...", "page": 1, "index": 0},
        {"text": "...", "page": 1, "index": 1},
        ...
    ]

``index`` is the 0-based position of the chunk across the whole document
(not per-page).  ``page`` carries the source page number from the extraction
module.
"""

from chunking.chunker import ChunkingError, chunk_pages

__all__ = ["chunk_pages", "ChunkingError"]
