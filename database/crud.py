"""
CRUD operations for Document and Chunk models.

Design principles:
- Every public function accepts a SQLAlchemy Session as its first argument.
  The caller (application code or tests) is responsible for creating and
  closing the session.  This keeps CRUD functions pure and easy to test.
- Errors are NOT swallowed: if the caller wants to roll back and retry,
  they can catch the exception themselves.  The session_scope() context
  manager (bottom of this module) handles rollback automatically for
  convenience.
- No credentials or environment variables are read here.

Usage example::

    from database.connection import get_session_factory
    from database.crud import session_scope, create_document, get_document

    with session_scope() as session:
        doc = create_document(session, filename="report.pdf", file_type="pdf")
        fetched = get_document(session, doc.id)
        print(fetched.filename, fetched.doc_metadata)
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Generator

from sqlalchemy.orm import Session

from database.connection import get_session_factory
from database.models import Chunk, Document


# ---------------------------------------------------------------------------
# Session scope helper
# ---------------------------------------------------------------------------

@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """
    Provide a transactional scope around a series of operations.

    Commits on clean exit, rolls back on any exception, always closes the
    session.  Use this in application code; pass a custom session in tests.

    Example::

        with session_scope() as session:
            doc = create_document(session, filename="file.pdf")
            # session commits automatically when the ``with`` block exits
    """
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Document CRUD
# ---------------------------------------------------------------------------

def create_document(
    session: Session,
    filename: str,
    file_type: str | None = None,
    file_size_bytes: int | None = None,
    supabase_path: str | None = None,
    doc_metadata: dict | None = None,
    document_id: uuid.UUID | None = None,
) -> Document:
    """
    Insert a new Document row and return the ORM object.

    The object is added to the session but NOT yet committed — the caller
    decides when to commit (or use ``session_scope()`` which commits on
    clean exit).

    Args:
        session:          Active SQLAlchemy session.
        filename:         Original file name, e.g. ``"quarterly_report.pdf"``.
        file_type:        Extension / MIME hint, e.g. ``"pdf"``.
        file_size_bytes:  Raw file size in bytes.
        supabase_path:    Storage path in Supabase bucket (set after upload).
        doc_metadata:     Any extra key/value pairs (author, language, …).
                          Stored in the ``metadata`` JSONB column.
        document_id:      Optional pre-generated UUID.  The API layer
                          generates the doc_id it returns to clients and
                          passes it here so the API record, the database
                          row and the citation trail share ONE identifier.
                          When omitted, a fresh UUID is generated.

    Returns:
        The newly created :class:`Document` instance (pending commit).
    """
    doc = Document(
        id=document_id if document_id is not None else uuid.uuid4(),
        filename=filename,
        file_type=file_type,
        file_size_bytes=file_size_bytes,
        supabase_path=supabase_path,
        doc_metadata=doc_metadata or {},
    )
    session.add(doc)
    return doc


def get_document(session: Session, document_id: uuid.UUID) -> Document | None:
    """
    Fetch a single Document by its UUID primary key.

    Returns:
        The :class:`Document` instance, or ``None`` if not found.
    """
    return session.get(Document, document_id)


def list_documents(session: Session) -> list[Document]:
    """
    Return all Document rows, ordered by creation time (oldest first).
    """
    return (
        session.query(Document)
        .order_by(Document.created_at.asc())
        .all()
    )


def delete_document(session: Session, document_id: uuid.UUID) -> bool:
    """
    Delete a Document (and its Chunks via CASCADE) by UUID.

    Because the ORM relationship has ``cascade="all, delete-orphan"``
    and the database has ``ON DELETE CASCADE``, all associated Chunk rows
    are removed automatically.

    Args:
        session:      Active SQLAlchemy session.
        document_id:  UUID of the Document to delete.

    Returns:
        ``True`` if a row was found and queued for deletion, ``False`` if
        the document did not exist (no-op).  Deletion is staged in the
        session but NOT committed yet.
    """
    doc = session.get(Document, document_id)
    if doc is None:
        return False
    session.delete(doc)
    return True


# ---------------------------------------------------------------------------
# Chunk CRUD
# ---------------------------------------------------------------------------

def create_chunk(
    session: Session,
    document_id: uuid.UUID,
    text: str,
    chunk_index: int | None = None,
    page_number: int | None = None,
    chunk_metadata: dict | None = None,
    embedding: list[float] | None = None,
) -> Chunk:
    """
    Insert a new Chunk row linked to an existing Document.

    Args:
        session:        Active SQLAlchemy session.
        document_id:    UUID of the parent Document (must exist in DB).
        text:           The raw text content of this chunk.
        chunk_index:    Position within the document (0-based).
        page_number:    Source page number (provisional — may change to array).
        chunk_metadata: Extra fields from the document-processing team.
                        Stored in the ``metadata`` JSONB column.
        embedding:      384-dimensional float list from the embedding service.
                        Pass ``None`` to leave the vector unpopulated (can be
                        set later via ``set_chunk_embedding``).

    Returns:
        The newly created :class:`Chunk` instance (pending commit).
    """
    chunk = Chunk(
        document_id=document_id,
        text=text,
        chunk_index=chunk_index,
        page_number=page_number,
        chunk_metadata=chunk_metadata or {},
        embedding=embedding,
    )
    session.add(chunk)
    return chunk


def get_chunk(session: Session, chunk_id: uuid.UUID) -> Chunk | None:
    """
    Fetch a single Chunk by its UUID.

    Returns:
        The :class:`Chunk` instance, or ``None`` if not found.
    """
    return session.get(Chunk, chunk_id)


def set_chunk_embedding(
    session: Session,
    chunk_id: uuid.UUID,
    embedding: list[float],
) -> bool:
    """
    Update the ``embedding`` vector on an existing Chunk row.

    Use this when chunks are created first (without embeddings) and
    embedded in a separate pass.

    Args:
        session:    Active SQLAlchemy session.
        chunk_id:   UUID of the Chunk to update.
        embedding:  384-dimensional float list from the embedding service.

    Returns:
        ``True`` if the chunk was found and updated, ``False`` if not found.
        The update is staged but NOT committed yet.
    """
    chunk = session.get(Chunk, chunk_id)
    if chunk is None:
        return False
    chunk.embedding = embedding
    return True


def list_chunks_for_document(
    session: Session,
    document_id: uuid.UUID,
) -> list[Chunk]:
    """
    Return all Chunks belonging to a Document, ordered by chunk_index.

    Returns an empty list if the document has no chunks or doesn't exist.
    """
    return (
        session.query(Chunk)
        .filter(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )


def delete_chunks_for_document(
    session: Session,
    document_id: uuid.UUID,
) -> int:
    """
    Delete all Chunks for a given Document without deleting the Document.

    Useful when re-processing a document (replace its chunks without losing
    the document record).

    Args:
        session:      Active SQLAlchemy session.
        document_id:  UUID of the parent Document.

    Returns:
        Number of Chunk rows deleted.
    """
    count: int = (
        session.query(Chunk)
        .filter(Chunk.document_id == document_id)
        .delete(synchronize_session="fetch")
    )
    return count


# ---------------------------------------------------------------------------
# Vector similarity search
# ---------------------------------------------------------------------------

def search_similar_chunks(
    session: Session,
    query_vector: list[float],
    top_k: int = 5,
) -> list[tuple[Chunk, float]]:
    """
    Return the top-k Chunks closest to ``query_vector`` by cosine distance.

    Uses pgvector's ``<=>`` cosine-distance operator, which is registered on
    the ``Vector`` column type by ``pgvector.sqlalchemy``.  Results are
    ordered closest-first (smallest cosine distance = most similar).

    A *similarity score* in [0, 1] is derived as ``1 - cosine_distance`` so
    that callers receive an intuitive "higher is more similar" value.

    Only chunks that have a non-NULL embedding are considered — chunks that
    were saved before embeddings were generated are excluded automatically.

    Args:
        session:       Active SQLAlchemy session.
        query_vector:  384-dimensional float list (from EmbeddingService).
        top_k:         Maximum number of results to return (default 5).
                       Must be a positive integer.

    Returns:
        List of ``(Chunk, similarity_score)`` tuples, ordered by similarity
        descending (best match first).  Empty list when no embedded chunks
        exist or when no results are found.

    Raises:
        ValueError:  If ``top_k`` is not a positive integer, or if
                     ``query_vector`` is empty.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}.")
    if not query_vector:
        raise ValueError("query_vector must be a non-empty list.")

    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")

    rows = (
        session.query(Chunk, distance)
        .filter(Chunk.embedding.is_not(None))
        .order_by(distance.asc())
        .limit(top_k)
        .all()
    )

    # Convert cosine distance → similarity score: similarity = 1 - distance.
    # Cosine distance is in [0, 2]; cosine similarity is in [-1, 1].
    # Clamp to [0, 1] so callers always get a clean percentage-style score.
    return [
        (chunk, max(0.0, min(1.0, 1.0 - float(dist))))
        for chunk, dist in rows
    ]
