"""
extraction package
==================
Provides :func:`extract_text` – a single entry point that accepts a file
path (PDF or TXT) and returns a list of page dicts consumed by the chunking
module.

Output contract (agreed with Muniba / database team):

    [
        {"page": 1, "text": "..."},
        {"page": 2, "text": "..."},
        ...
    ]

For TXT files there is no concept of pages, so the entire file is returned
as a single item with ``"page": 1``.

If the file cannot be processed (scanned PDF with no selectable text, empty
file, unsupported format, etc.) the function raises an informative
:class:`ExtractionError` instead of returning empty or garbage output.  The
caller must handle this – OCR is out of scope for this project.
"""

from extraction.extractor import ExtractionError, extract_text

__all__ = ["extract_text", "ExtractionError"]
