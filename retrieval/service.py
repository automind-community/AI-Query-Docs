"""
Semantic retrieval service for AI QueryDocs.

Orchestrates the full retrieve path:
    1. Validate and embed the user question (via existing EmbeddingService).
    2. Run a pgvector cosine-similarity search over ``chunks.embedding``.
    3. Load the parent Document for each hit to supply filename / metadata.
    4. Return a ranked list of RetrievalResult objects.

Design decisions
----------------
- Reuses ``EmbeddingService`` and all CRUD functions from ``database.crud``
  without duplicating any logic.
- ``RetrievalService`` is stateless between calls; the caller supplies the
  SQLAlchemy session so the service stays testable and the session lifecycle
  is controlled externally (consistent with the rest of the project).
- ``RetrievalResult`` is a plain dataclass — no ORM objects leak out of this
  layer, keeping the retrieval API easy to serialise and test.

Usage::

    from database.crud import session_scope
    from retrieval.service import RetrievalService

    svc = RetrievalService()
    with session_scope() as session:
        results = svc.retrieve("What is supervised learning?", session, top_k=5)
        for r in results:
            print(f"[{r.score:.3f}] {r.filename} p{r.page_number}: {r.chunk_text[:80]}")
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from database.crud import get_document, search_similar_chunks
from embeddings.service import EmbeddingService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RetrievalResult:
    """
    A single ranked retrieval hit.

    Attributes:
        chunk_id:    UUID of the matching Chunk row.
        document_id: UUID of the parent Document.
        filename:    Original filename of the source document.
        chunk_text:  Full text of the retrieved chunk.
        chunk_index: 0-based position of the chunk within its document.
        page_number: Source page number (may be None for documents where
                     page boundaries were not tracked).
        score:       Cosine similarity in [0, 1].  Higher is more relevant.
        doc_metadata: The document-level metadata dict (may be empty).
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_text: str
    chunk_index: int | None
    page_number: int | None
    score: float
    doc_metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict (UUIDs as strings)."""
        return {
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "filename": self.filename,
            "chunk_text": self.chunk_text,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "score": self.score,
            "doc_metadata": self.doc_metadata,
        }


# ---------------------------------------------------------------------------
# RetrievalService
# ---------------------------------------------------------------------------

class RetrievalService:
    """
    Semantic chunk retrieval using pgvector cosine similarity.

    Args:
        embedding_service:  An ``EmbeddingService`` instance.  One is created
                            automatically if not supplied, sharing the
                            class-level model cache.
        default_top_k:      Default number of results when ``top_k`` is not
                            passed to ``retrieve()``.

    Example::

        from database.crud import session_scope
        from retrieval.service import RetrievalService

        svc = RetrievalService()
        with session_scope() as session:
            results = svc.retrieve("What is gradient descent?", session)
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        default_top_k: int = 5,
    ) -> None:
        self._embedder = embedding_service or EmbeddingService()
        self.default_top_k = default_top_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        question: str,
        session: Session,
        top_k: int | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """
        Find the most semantically relevant chunks for ``question``.

        Args:
            question: The user's natural-language question.  Must be a
                      non-empty string.
            session:  An active SQLAlchemy session.  The caller owns its
                      lifecycle (open, commit, close).
            top_k:    How many results to return.  Defaults to
                      ``self.default_top_k``.  Must be a positive integer.
            min_score: Minimum cosine-similarity score for a chunk to be
                      considered relevant (default 0.0 = no filtering).
                      Chunks scoring below this are silently dropped, so a
                      question whose best match is weak returns ``[]``.
                      Must be within [0.0, 1.0].

        Returns:
            A list of :class:`RetrievalResult` objects ordered by similarity
            score descending (most relevant first).  Returns an empty list
            when the question is empty/whitespace, no embedded chunks exist,
            or no chunk scores at least ``min_score``.

        Raises:
            ValueError: If ``top_k`` is not a positive integer or
                        ``min_score`` is outside [0.0, 1.0].
        """
        k = top_k if top_k is not None else self.default_top_k
        if k < 1:
            raise ValueError(f"top_k must be at least 1, got {k}.")
        if not (0.0 <= min_score <= 1.0):
            raise ValueError(
                f"min_score must be within [0.0, 1.0], got {min_score}."
            )

        # --- Validate question ---
        cleaned = question.strip() if isinstance(question, str) else ""
        if not cleaned:
            logger.debug("retrieve() called with empty question — returning [].")
            return []

        # --- Embed the question ---
        logger.debug("Embedding question (%d chars).", len(cleaned))
        query_vector = self._embedder.embed_one(cleaned)

        # --- Vector similarity search ---
        logger.debug("Searching top-%d chunks.", k)
        hits = search_similar_chunks(session, query_vector, top_k=k)

        # --- Relevance threshold (Day 5 "not found" handling) ---
        # Drop chunks whose cosine similarity falls below min_score so the
        # LLM is never invoked with only weakly-related context.  With the
        # all-MiniLM-L6-v2 model, related passages score 0.30+ while
        # unrelated ones stay below ~0.25, so a threshold of 0.30 (the
        # configurable default) cleanly separates the two regimes.
        if min_score > 0.0 and hits:
            before = len(hits)
            hits = [(chunk, score) for chunk, score in hits if score >= min_score]
            logger.debug(
                "Relevance filter (min_score=%.2f): kept %d of %d chunks.",
                min_score, len(hits), before,
            )

        if not hits:
            logger.debug("No relevant chunks above threshold — returning [].")
            return []

        # --- Enrich with document metadata ---
        results: list[RetrievalResult] = []
        doc_cache: dict[uuid.UUID, object] = {}   # avoid repeated DB fetches

        for chunk, score in hits:
            doc_id = chunk.document_id

            if doc_id not in doc_cache:
                doc_cache[doc_id] = get_document(session, doc_id)

            doc = doc_cache[doc_id]
            filename = doc.filename if doc is not None else "unknown"
            doc_metadata = (doc.doc_metadata or {}) if doc is not None else {}

            results.append(
                RetrievalResult(
                    chunk_id=chunk.id,
                    document_id=doc_id,
                    filename=filename,
                    chunk_text=chunk.text,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    score=score,
                    doc_metadata=doc_metadata,
                )
            )

        logger.debug("Returning %d results.", len(results))
        return results

    def retrieve_texts(
        self,
        question: str,
        session: Session,
        top_k: int | None = None,
    ) -> list[str]:
        """
        Convenience method: return only the chunk texts, ordered by relevance.

        Useful for building a plain-text context window for an LLM prompt.

        Args:
            question: The user's question.
            session:  Active SQLAlchemy session.
            top_k:    Number of chunks to retrieve.

        Returns:
            List of chunk text strings, most relevant first.
        """
        return [r.chunk_text for r in self.retrieve(question, session, top_k=top_k)]
