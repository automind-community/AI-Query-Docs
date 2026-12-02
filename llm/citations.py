"""
Citation assembly for AI QueryDocs.

Builds structured, deduplicated citations from the ``RetrievalResult`` objects
returned by the retrieval service.  All metadata — document ID, document name,
page number — is sourced directly from the database records carried in those
objects.  The LLM never contributes to citation data.

Design
------
- A :class:`Citation` groups one or more chunks from the same
  ``(document_id, page_number)`` pair into a single citable reference.
  Duplicate source pairings are therefore collapsed rather than listed twice.
- Citation numbers (1-based) are assigned in order of best retrieval score
  among the chunks belonging to each citation, so the highest-relevance
  source is always [1].
- The :class:`CitationBuilder` is a pure function wrapper; it has no I/O,
  no database access, and no LLM interaction.

Usage::

    from llm.citations import CitationBuilder
    from retrieval.service import RetrievalResult   # list produced by RetrievalService

    builder = CitationBuilder()
    citations = builder.build(retrieved_chunks)

    for c in citations:
        print(f"[{c.number}] {c.filename}  p.{c.page_number}  score={c.best_score:.2f}")
        for chunk in c.chunks:
            print(f"    chunk {chunk.chunk_index}: {chunk.snippet[:60]}")
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from retrieval.service import RetrievalResult


# ---------------------------------------------------------------------------
# CitationChunk — one chunk's contribution to a citation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CitationChunk:
    """
    A single chunk contribution within a :class:`Citation`.

    All fields come directly from the database record carried in
    :class:`~retrieval.service.RetrievalResult`.

    Attributes:
        chunk_id:    UUID of the Chunk row.
        chunk_index: 0-based position within the document (may be ``None``).
        score:       Cosine-similarity score for this chunk.
        snippet:     First 300 characters of the chunk text.
    """

    chunk_id: uuid.UUID
    chunk_index: int | None
    score: float
    snippet: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": str(self.chunk_id),
            "chunk_index": self.chunk_index,
            "score": self.score,
            "snippet": self.snippet,
        }


# ---------------------------------------------------------------------------
# Citation — one citable source reference
# ---------------------------------------------------------------------------

@dataclass
class Citation:
    """
    A single citable source reference, potentially backed by multiple chunks.

    When more than one retrieved chunk originates from the same document page,
    they are merged into a single Citation rather than listed separately.

    Attributes:
        number:      1-based citation index (assigned by :class:`CitationBuilder`
                     in descending best-score order).
        document_id: UUID of the source Document row in the database.
        filename:    Original filename of the source document (e.g. ``"report.pdf"``).
        page_number: Page number within the document, taken directly from the
                     database record.  May be ``None`` when page tracking was
                     not applied during ingestion.
        chunks:      Ordered list of :class:`CitationChunk` objects that
                     contributed to this citation (highest-score first).
        best_score:  Highest cosine-similarity score among all contributing chunks.
    """

    number: int
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    chunks: list[CitationChunk] = field(default_factory=list)

    @property
    def best_score(self) -> float:
        """Highest score among contributing chunks (0.0 when no chunks)."""
        if not self.chunks:
            return 0.0
        return max(c.score for c in self.chunks)

    @property
    def combined_snippet(self) -> str:
        """
        Concatenated snippets from all contributing chunks, joined by ' … '.

        Useful when a citation groups several adjacent chunks from the same page.
        """
        return " … ".join(c.snippet for c in self.chunks)

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "document_id": str(self.document_id),
            "filename": self.filename,
            "page_number": self.page_number,
            "best_score": self.best_score,
            "combined_snippet": self.combined_snippet,
            "chunks": [c.to_dict() for c in self.chunks],
        }


# ---------------------------------------------------------------------------
# CitationBuilder
# ---------------------------------------------------------------------------

class CitationBuilder:
    """
    Assembles deduplicated, numbered citations from retrieval results.

    Rules applied during assembly:

    1. **Deduplication key** — ``(document_id, page_number)``.  Two chunks
       from the same document and page are merged into one Citation.
       Chunks with ``page_number=None`` are keyed by
       ``(document_id, None)`` and also merged per document.

    2. **Ordering** — Citations are ordered by their best (highest)
       chunk score, descending.  Citation [1] is therefore the
       highest-relevance source.

    3. **Chunk ordering within a citation** — Chunks within a citation are
       sorted by ``chunk_index`` ascending (document reading order) when
       ``chunk_index`` is available, otherwise by score descending.

    4. **No LLM involvement** — citation numbers, page numbers, filenames,
       and document IDs are entirely database-derived.

    Example::

        builder = CitationBuilder()
        citations = builder.build(retrieved_chunks)
        for c in citations:
            print(f"[{c.number}] {c.filename} p.{c.page_number}")
    """

    def build(self, retrieved_chunks: list[RetrievalResult]) -> list[Citation]:
        """
        Convert a list of retrieval results into deduplicated, numbered Citations.

        Args:
            retrieved_chunks: Ordered list of :class:`~retrieval.service.RetrievalResult`
                               objects from the retrieval service (best-first).
                               May be empty.

        Returns:
            Ordered list of :class:`Citation` objects, numbered [1], [2], …
            Returns an empty list when ``retrieved_chunks`` is empty.
        """
        if not retrieved_chunks:
            return []

        # --- Group by (document_id, page_number) ---
        # We use a list to preserve first-seen order (insertion-ordered dict).
        groups: dict[tuple[uuid.UUID, int | None], list[RetrievalResult]] = {}

        for result in retrieved_chunks:
            key = (result.document_id, result.page_number)
            if key not in groups:
                groups[key] = []
            groups[key].append(result)

        # --- Build unsorted Citation objects from each group ---
        raw_citations: list[Citation] = []
        for (doc_id, page_num), results in groups.items():
            # Use the first result's filename/document_id (they share the same doc).
            citation = Citation(
                number=0,           # assigned after sorting
                document_id=doc_id,
                filename=results[0].filename,
                page_number=page_num,
            )
            # Populate CitationChunk list, sorted by chunk_index then score.
            citation_chunks = [
                CitationChunk(
                    chunk_id=r.chunk_id,
                    chunk_index=r.chunk_index,
                    score=r.score,
                    snippet=r.chunk_text[:300],
                )
                for r in results
            ]
            citation_chunks.sort(
                key=lambda c: (
                    c.chunk_index if c.chunk_index is not None else 999999,
                    -c.score,
                )
            )
            citation.chunks = citation_chunks
            raw_citations.append(citation)

        # --- Sort citations: best score descending ---
        raw_citations.sort(key=lambda c: c.best_score, reverse=True)

        # --- Assign 1-based citation numbers ---
        for i, citation in enumerate(raw_citations, start=1):
            citation.number = i

        return raw_citations

    @staticmethod
    def to_inline_map(citations: list[Citation]) -> dict[str, int]:
        """
        Return a mapping of ``filename → citation_number`` for inline references.

        When a document appears on multiple pages each page gets its own
        Citation, so this map uses ``"filename:page"`` as the key when
        ``page_number`` is not ``None``.

        Args:
            citations: Output of :meth:`build`.

        Returns:
            Dict such as ``{"report.pdf:3": 1, "appendix.pdf:1": 2}``.
        """
        result: dict[str, int] = {}
        for c in citations:
            if c.page_number is not None:
                key = f"{c.filename}:{c.page_number}"
            else:
                key = c.filename
            # First citation for a key wins (highest score, lowest number).
            result.setdefault(key, c.number)
        return result
