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

Embedding column note (Day 2):
    The ``pgvector`` Python package is not installed yet (it is commented
    out in requirements.txt).  The ``embedding`` column is declared as
    ``Text`` here as a placeholder.  It will be replaced with the proper
    ``Vector(n)`` type on Day 3 once the embedding model and dimension are
    confirmed.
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

    PROVISIONAL schema — pending confirmation from the document-processing
    team:

    - ``page_number`` may become an array if chunks span multiple pages.
    - ``embedding`` will be replaced with ``Vector(n)`` on Day 3 once the
      model is selected and the pgvector Python package is added.
    - Additional metadata fields (section heading, bounding box, …) may
      be added.

    Attributes:
        id:            UUID primary key, generated client-side.
        document_id:   FK → documents.id (ON DELETE CASCADE).
        chunk_index:   0-based position within the parent document.
        text:          Raw text content of this chunk.
        page_number:   Source page (provisional; may become int[]).
        embedding:     Placeholder Text column; will become Vector(n) Day 3.
        chunk_metadata: Flexible JSONB bag (maps to column ``metadata``).
        created_at:    UTC timestamp set on creation.
        document:      Back-reference to the parent Document.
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

    # TODO (Day 3): Replace with Vector(n) once embedding model is confirmed
    # and pgvector package is added to requirements.txt.
    # embedding: Mapped[list[float] | None] = mapped_column(Vector(1536), nullable=True)
    embedding: Mapped[str | None] = mapped_column(Text, nullable=True)  # PLACEHOLDER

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
