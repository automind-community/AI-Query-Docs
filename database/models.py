"""
SQLAlchemy ORM models for AI-Query-Docs.

These models mirror the SQL schema defined in database/schema.sql exactly.
Do NOT add or remove columns without Team Lead approval (schema changes
must be reviewed before being applied to Supabase).

Attribute-name note:
    SQLAlchemy's DeclarativeBase reserves the name ``metadata`` on every
    mapped class (it stores the table's MetaData object).  The two JSON
    columns that are called ``metadata`` in the database are therefore
    mapped to Python attributes named ``doc_metadata`` (Document) and
    ``chunk_metadata`` (Chunk).  The column= argument makes sure the
    actual Postgres column is still named ``metadata``.

Embedding column (Day 3):
    Model: sentence-transformers/all-MiniLM-L6-v2
    Dimension: 384
    The ``pgvector`` package provides the ``Vector`` column type.
    The live Supabase schema requires:
        ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(384);
    Run database/migrate_v2.py to apply this to Supabase.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector


# ---------------------------------------------------------------------------
# Shared declarative base.  All models in this project inherit from Base.
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------
class Document(Base):
    """
    Represents one uploaded source file.

    One Document → many Chunks (via the ``chunks`` relationship).
    Deleting a Document cascades to its Chunks in the database
    (ON DELETE CASCADE is defined in schema.sql).

    Attributes:
        id:               UUID primary key, generated client-side.
        filename:         Original file name, e.g. ``"report.pdf"``.
        file_type:        Extension hint, e.g. ``"pdf"``, ``"docx"``.
        file_size_bytes:  Raw file size in bytes.
        supabase_path:    Path in Supabase Storage bucket (after upload).
        doc_metadata:     Flexible JSONB bag (maps to column ``metadata``).
        created_at:       UTC timestamp set on creation.
        chunks:           ORM relationship to associated Chunk rows.
    """

    __tablename__ = "documents"

    # Primary key: UUID generated client-side (also the Postgres default).
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Required: original filename, e.g. "report.pdf".
    filename: Mapped[str] = mapped_column(String, nullable=False)

    # Optional descriptive fields.
    file_type: Mapped[str | None] = mapped_column(String, nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # Path in Supabase Storage bucket (populated when file is uploaded).
    supabase_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Flexible extra data (title, author, language, …).
    # Python attribute is ``doc_metadata``; the database column is ``metadata``.
    # DeclarativeBase reserves the name ``metadata`` for its own MetaData
    # object, so we must use a different Python name.
    doc_metadata: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, nullable=False
    )

    # Auto-set to UTC now on creation.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # ORM relationship: access doc.chunks to get all related Chunk objects.
    # cascade="all, delete-orphan" mirrors ON DELETE CASCADE in schema.sql.
    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk",
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="select",
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id!s:.8} filename={self.filename!r}>"


# ---------------------------------------------------------------------------
# Chunk model
# ---------------------------------------------------------------------------
class Chunk(Base):
    """
    Represents one text chunk extracted from a Document.

    Schema notes:
    - ``page_number`` may become an array if chunks span multiple pages.
    - ``embedding`` stores a 384-dimensional float32 vector produced by
      ``sentence-transformers/all-MiniLM-L6-v2``.  Requires the
      ``pgvector`` Postgres extension and ``pgvector`` Python package.
    - Additional metadata fields may be added after team confirmation.

    Attributes:
        id:             UUID primary key, generated client-side.
        document_id:    FK → documents.id (ON DELETE CASCADE).
        chunk_index:    0-based position within the parent document.
        text:           Raw text content of this chunk.
        page_number:    Source page (provisional; may become int[]).
        embedding:      384-dim vector (Vector(384)); None until embedded.
        chunk_metadata: Flexible JSONB bag (maps to column ``metadata``).
        created_at:     UTC timestamp set on creation.
        document:       Back-reference to the parent Document.
    """

    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Foreign key to documents.id.  Reflects ON DELETE CASCADE in schema.sql.
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Position of this chunk within the document (0-based).
    chunk_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # The actual text of this chunk.
    text: Mapped[str] = mapped_column(Text, nullable=False)

    # Source page number.  Provisional — may change to an array type later.
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # 384-dimensional embedding vector from all-MiniLM-L6-v2.
    # Stored as vector(384) in Postgres (requires pgvector extension).
    # None until embeddings/service.py has been run on this chunk.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384), nullable=True
    )

    # Spare JSON bag for any extra fields from the document-processing team.
    # Python attribute is ``chunk_metadata``; the DB column is ``metadata``.
    chunk_metadata: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Back-reference to the parent Document.
    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    def __repr__(self) -> str:
        return (
            f"<Chunk id={self.id!s:.8} doc={self.document_id!s:.8} "
            f"index={self.chunk_index} page={self.page_number}>"
        )
