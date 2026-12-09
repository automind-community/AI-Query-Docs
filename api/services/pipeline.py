"""
Document ingestion and QA answer pipeline — Day 5 API integration.

Exposes three clean service functions that Gul Shair's routers wire in:

    ingest_document(doc_id, filename, raw_bytes)
        Extract text, split into chunks, embed each chunk, persist to the
        database.  Uses the API-generated doc_id as the database primary key
        so one identifier spans the API record, the vector store and all
        citations.

    delete_document_vectors(doc_id)
        Remove the Document row and its chunks/embeddings from the database.
        The FK ON DELETE CASCADE in the schema handles chunk cleanup.

    answer_question(question)
        Thin wrapper over RAGQAService.  Returns the agreed
        {"answer": str, "sources": list[dict]} shape for direct use in the
        router.

Design rules
------------
- Never exposes credentials.  DATABASE_URL and GROQ_API_KEY are read by the
  sub-services that need them (database.config, llm.service).
- All heavy imports (sentence-transformers, fitz/PyMuPDF) are deferred so
  the module is importable even when those packages are absent.
- ingest_document is intentionally synchronous.  Async background processing
  would need a task queue; that is out of scope.  For large PDFs the upload
  response will be delayed — acceptable for the current project stage.
- Indexing is only attempted when both DATABASE_URL and GROQ_API_KEY (or at
  least DATABASE_URL for embedding) are present.  The function
  ``indexing_enabled()`` returns False when the vector store is not
  configured, keeping existing "stored_mock" behaviour intact.
"""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Guard: only attempt indexing when the database stack is configured
# ---------------------------------------------------------------------------

def indexing_enabled() -> bool:
    """
    Return True when the database is configured for vector storage.

    Reads ``DATABASE_URL`` from ``Settings.from_env()``, which checks
    ``os.environ`` first and falls back to ``.env`` via ``dotenv_values()``.
    This means values supplied only in ``.env`` (without being exported to
    the process environment) are correctly detected.

    The embedding model (sentence-transformers) runs locally, so only
    DATABASE_URL is strictly required for indexing.  GROQ_API_KEY is checked
    separately by RAGQAService at question-answering time.
    """
    from api.config import Settings
    return bool(Settings.from_env().DATABASE_URL)


# ---------------------------------------------------------------------------
# Result type for ingest_document
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    """
    Outcome of a single document ingestion.

    Attributes:
        doc_id:    The UUID that was written to the database (same as the
                   API-layer record — one identifier throughout).
        status:    "indexed"       — text extracted, chunks embedded, persisted.
                   "failed"        — extraction or embedding error; nothing
                                     written to the database.
                   "skipped"       — indexing_enabled() is False.
        n_chunks:  Number of chunks written (0 on failure or skip).
        reason:    Human-readable explanation on failure.
    """

    doc_id: uuid.UUID
    status: str          # "indexed" | "failed" | "skipped"
    n_chunks: int
    reason: str = ""


# ---------------------------------------------------------------------------
# Public service functions
# ---------------------------------------------------------------------------

def ingest_document(
    doc_id: uuid.UUID,
    filename: str,
    file_type: str,
    raw_bytes: bytes,
) -> IngestResult:
    """
    Extract text, chunk, embed and persist a document.

    The ``doc_id`` is the UUID already returned to the client by
    ``POST /upload``.  It becomes the database primary key so the API record
    and the vector store share one identifier.

    Args:
        doc_id:     UUID already assigned by the upload route.
        filename:   Original filename, e.g. ``"report.pdf"``.
        file_type:  ``"PDF"`` or ``"TXT"`` (from DocumentRecord).
        raw_bytes:  Raw file content already validated by validate_upload().

    Returns:
        :class:`IngestResult` describing the outcome.
    """
    if not indexing_enabled():
        logger.debug("Indexing skipped (DATABASE_URL not configured).")
        return IngestResult(doc_id=doc_id, status="skipped", n_chunks=0,
                            reason="DATABASE_URL not configured.")

    # --- Extract text ---
    try:
        pages = _extract(filename, raw_bytes)
    except Exception as exc:
        logger.warning("Text extraction failed for %s: %s", filename, exc)
        return IngestResult(
            doc_id=doc_id, status="failed", n_chunks=0,
            reason=f"Extraction failed: {exc}",
        )

    # --- Chunk ---
    try:
        chunks = _chunk(pages)
    except Exception as exc:
        logger.warning("Chunking failed for %s: %s", filename, exc)
        return IngestResult(
            doc_id=doc_id, status="failed", n_chunks=0,
            reason=f"Chunking failed: {exc}",
        )

    if not chunks:
        return IngestResult(
            doc_id=doc_id, status="failed", n_chunks=0,
            reason="Document produced no text chunks after extraction.",
        )

    # --- Embed ---
    try:
        embedded_chunks = _embed(chunks)
    except Exception as exc:
        logger.warning("Embedding failed for %s: %s", filename, exc)
        return IngestResult(
            doc_id=doc_id, status="failed", n_chunks=0,
            reason=f"Embedding failed: {exc}",
        )

    # --- Persist ---
    try:
        n = _persist(doc_id, filename, file_type, len(raw_bytes), embedded_chunks)
    except Exception as exc:
        logger.warning("DB persistence failed for %s: %s", filename, exc)
        return IngestResult(
            doc_id=doc_id, status="failed", n_chunks=0,
            reason=f"Database write failed: {exc}",
        )

    logger.info(
        "Ingested %s → doc_id=%s  chunks=%d", filename, doc_id, n
    )
    return IngestResult(doc_id=doc_id, status="indexed", n_chunks=n)


def delete_document_vectors(doc_id: uuid.UUID) -> bool:
    """
    Remove a document and all its vectors from the database.

    The ``Document`` row's ON DELETE CASCADE automatically removes the
    associated ``Chunk`` rows (and their embeddings).

    Args:
        doc_id: UUID from the API-layer DocumentRecord.

    Returns:
        True if the document was found and deleted, False if it was not in
        the database (possibly was never indexed, or already removed).
    """
    if not indexing_enabled():
        return False

    from database.crud import delete_document, session_scope

    with session_scope() as session:
        deleted = delete_document(session, doc_id)

    logger.info("delete_document_vectors(%s) → %s", doc_id, deleted)
    return deleted


def answer_question(question: str) -> dict:
    """
    Answer a question by searching the indexed documents.

    Returns the agreed contract shape::

        {
            "answer": "Based on the report, revenue grew by 18% [1].",
            "sources": [
                {"doc": "report.pdf", "page": 3,
                 "snippet": "Revenue grew by 18%..."}
            ]
        }

    When no relevant content is found, ``sources`` is ``[]`` and ``answer``
    is the not-found message.

    Args:
        question:  User question string (stripped by the router before here).

    Returns:
        Dict with ``"answer"`` and ``"sources"`` keys.
    """
    if not indexing_enabled():
        # RAG not available — return the not-found message directly rather
        # than failing with a configuration error at question time.
        from api.services.rag import NOT_FOUND_ANSWER
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    from api.config import Settings
    from api.services.rag import RAGQAService

    # Settings are read from the process environment; no credentials in code.
    svc = RAGQAService(Settings.from_env())
    response = svc.answer(question)

    return {
        "answer": response.answer,
        "sources": [
            {"doc": s.doc, "page": s.page, "snippet": s.snippet}
            for s in response.sources
        ],
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract(filename: str, raw_bytes: bytes) -> list[dict]:
    """
    Write raw bytes to a temp file and run Furqan's extract_text().

    Returns list of ``{"page": int, "text": str}`` dicts.
    """
    from extraction.extractor import extract_text

    suffix = Path(filename).suffix.lower() or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        return extract_text(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _chunk(pages: list[dict]) -> list[dict]:
    """
    Run Furqan's chunk_pages() with project defaults.

    Returns list of ``{"text": str, "page": int, "index": int}`` dicts.
    ``page`` is 1-based (the chunker ensures this).
    """
    from chunking.chunker import chunk_pages

    return chunk_pages(pages)


def _embed(chunks: list[dict]) -> list[dict]:
    """
    Embed each chunk using the existing EmbeddingService.

    Returns the same list of dicts with an ``"embedding": list[float]`` key
    added.  EmbeddingService.embed_chunks does not mutate the originals.
    """
    from embeddings.service import EmbeddingService

    svc = EmbeddingService()
    return svc.embed_chunks(chunks, text_key="text")


def _persist(
    doc_id: uuid.UUID,
    filename: str,
    file_type: str,
    file_size_bytes: int,
    embedded_chunks: list[dict],
) -> int:
    """
    Write one Document row and N Chunk rows to the database.

    The ``doc_id`` passed in is the same UUID the API returned to the client.

    Returns:
        Number of Chunk rows written.
    """
    from database.crud import create_chunk, create_document, session_scope

    with session_scope() as session:
        create_document(
            session,
            filename=filename,
            file_type=file_type.lower(),   # "pdf" / "txt"
            file_size_bytes=file_size_bytes,
            document_id=doc_id,
        )
        session.flush()   # ensure FK constraint passes on chunk insert

        for chunk in embedded_chunks:
            create_chunk(
                session,
                document_id=doc_id,
                text=chunk["text"],
                chunk_index=chunk["index"],
                page_number=chunk["page"],
                embedding=chunk["embedding"],
            )

        # session_scope commits on clean exit

    return len(embedded_chunks)
