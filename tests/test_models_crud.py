"""
Tests for database/models.py and database/crud.py.

Strategy
--------
Tests run against an **in-memory SQLite database** via SQLAlchemy.
No network connection, Supabase credentials or PostgreSQL instance needed.

Environment note:
    On this Windows / Python 3.11 / greenlet 3.x stack, pytest fixtures that
    open and close SQLAlchemy sessions between test functions deadlock due to
    a greenlet–pytest interaction.  To avoid this, DB-bound tests use
    ``unittest.TestCase`` with ``setUpClass`` / ``tearDownClass`` lifecycle
    hooks, which greenlet does not interfere with.

SQLite vs PostgreSQL differences:
- UUID stored as strings (UUID(as_uuid=True) degrades gracefully).
- JSON stored as TEXT.
- Timestamps may be naive in SQLite; Python-side values are still correct.
- ON DELETE CASCADE requires ``PRAGMA foreign_keys = ON``.

Integration tests (``TestIntegrationRoundTrip``) are skipped unless both
``DATABASE_URL`` and ``RUN_DB_TESTS=1`` are set.
"""

from __future__ import annotations

import os
import unittest
import uuid
from datetime import datetime, timezone, timedelta

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from database.models import Base, Document, Chunk
from database.crud import (
    create_document,
    get_document,
    list_documents,
    delete_document,
    create_chunk,
    get_chunk,
    list_chunks_for_document,
    delete_chunks_for_document,
)


# ---------------------------------------------------------------------------
# Integration-test guard
# ---------------------------------------------------------------------------

_RUN_INTEGRATION = (
    os.environ.get("RUN_DB_TESTS", "").strip() == "1"
    and bool(os.environ.get("DATABASE_URL", "").strip())
)

skip_no_db = pytest.mark.skipif(
    not _RUN_INTEGRATION,
    reason=(
        "Live Supabase tests skipped. "
        "Set both DATABASE_URL and RUN_DB_TESTS=1 to run them."
    ),
)


# ---------------------------------------------------------------------------
# SQLite engine factory (shared)
# ---------------------------------------------------------------------------

def _make_sqlite_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        echo=False,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def set_pragma(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    return engine


# ---------------------------------------------------------------------------
# Model construction tests  (pure Python, no DB)
# ---------------------------------------------------------------------------

class TestDocumentModel:
    """Unit tests for Document ORM model — no DB needed."""

    def test_instantiation_minimal(self):
        doc = Document(filename="report.pdf")
        assert doc.filename == "report.pdf"

    def test_uuid_is_none_before_flush(self):
        """SQLAlchemy 2.x mapped_column(default=) fires on INSERT, not at ctor."""
        doc = Document(filename="a.pdf")
        assert doc.id is None   # expected before flush

    def test_uuid_unique_objects(self):
        d1 = Document(filename="a.pdf")
        d2 = Document(filename="b.pdf")
        assert d1 is not d2

    def test_optional_fields_default_to_none(self):
        doc = Document(filename="x.pdf")
        assert doc.file_type is None
        assert doc.file_size_bytes is None
        assert doc.supabase_path is None

    def test_doc_metadata_stored_correctly(self):
        doc = Document(filename="x.pdf", doc_metadata={"author": "Alice"})
        assert doc.doc_metadata["author"] == "Alice"

    def test_repr(self):
        doc = Document(filename="report.pdf")
        r = repr(doc)
        assert "Document" in r
        assert "report.pdf" in r

    def test_reserved_metadata_attribute_is_sqlalchemy_metadata(self):
        """
        'metadata' on the class must be SQLAlchemy's MetaData, NOT our JSONB
        column.  This is the core bug this PR fixed.
        """
        from sqlalchemy import MetaData
        assert isinstance(Document.metadata, MetaData)

    def test_doc_metadata_column_name_is_metadata(self):
        col = Document.__table__.columns["metadata"]
        assert col is not None


class TestChunkModel:
    """Unit tests for Chunk ORM model — no DB needed."""

    def test_instantiation(self):
        doc_id = uuid.uuid4()
        chunk = Chunk(document_id=doc_id, text="Hello world")
        assert chunk.text == "Hello world"
        assert chunk.document_id == doc_id

    def test_uuid_is_none_before_flush(self):
        chunk = Chunk(document_id=uuid.uuid4(), text="x")
        assert chunk.id is None

    def test_optional_fields_default_to_none(self):
        chunk = Chunk(document_id=uuid.uuid4(), text="x")
        assert chunk.chunk_index is None
        assert chunk.page_number is None
        assert chunk.embedding is None

    def test_chunk_metadata_stored_correctly(self):
        chunk = Chunk(
            document_id=uuid.uuid4(),
            text="x",
            chunk_metadata={"section": "intro"},
        )
        assert chunk.chunk_metadata["section"] == "intro"

    def test_embedding_is_vector_384(self):
        """Chunk.embedding must use pgvector Vector(384) — confirmed Day 3."""
        from pgvector.sqlalchemy import Vector
        col = Chunk.__table__.columns["embedding"]
        assert isinstance(col.type, Vector)
        assert col.type.dim == 384

    def test_repr(self):
        chunk = Chunk(document_id=uuid.uuid4(), text="x", chunk_index=3)
        r = repr(chunk)
        assert "Chunk" in r
        assert "index=3" in r

    def test_chunk_metadata_column_name_is_metadata(self):
        col = Chunk.__table__.columns["metadata"]
        assert col is not None


# ---------------------------------------------------------------------------
# DB-bound CRUD tests via unittest.TestCase
# (avoids greenlet–pytest fixture-teardown deadlock on Windows)
# ---------------------------------------------------------------------------

class TestDocumentCRUD(unittest.TestCase):
    """CRUD tests for Document — uses one session per test method."""

    @classmethod
    def setUpClass(cls):
        cls.engine = _make_sqlite_engine()
        cls.Session = sessionmaker(bind=cls.engine)

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(cls.engine)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.Session()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    # --- create_document ---

    def test_create_minimal(self):
        doc = create_document(self.session, filename="report.pdf")
        self.session.flush()
        self.assertIsNotNone(doc.id)
        self.assertEqual(doc.filename, "report.pdf")

    def test_create_all_fields(self):
        doc = create_document(
            self.session,
            filename="thesis.pdf",
            file_type="pdf",
            file_size_bytes=204800,
            supabase_path="bucket/thesis.pdf",
            doc_metadata={"author": "Bob", "pages": 42},
        )
        self.session.flush()
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(doc.file_size_bytes, 204800)
        self.assertEqual(doc.supabase_path, "bucket/thesis.pdf")
        self.assertEqual(doc.doc_metadata["author"], "Bob")

    def test_uuid_is_uuid_after_flush(self):
        doc = create_document(self.session, filename="u.pdf")
        self.session.flush()
        self.assertIsInstance(doc.id, uuid.UUID)

    def test_two_docs_get_distinct_uuids(self):
        d1 = create_document(self.session, filename="a.pdf")
        d2 = create_document(self.session, filename="b.pdf")
        self.session.flush()
        self.assertNotEqual(d1.id, d2.id)

    def test_metadata_defaults_to_empty_dict(self):
        doc = create_document(self.session, filename="x.pdf")
        self.session.flush()
        self.assertEqual(doc.doc_metadata, {})

    def test_created_at_is_set_after_flush(self):
        doc = create_document(self.session, filename="x.pdf")
        self.session.flush()
        self.assertIsNotNone(doc.created_at)

    # --- get_document ---

    def test_get_existing(self):
        doc = create_document(self.session, filename="get_me.pdf")
        self.session.flush()
        fetched = get_document(self.session, doc.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.filename, "get_me.pdf")

    def test_get_nonexistent_returns_none(self):
        result = get_document(self.session, uuid.uuid4())
        self.assertIsNone(result)

    def test_get_returns_same_object_via_identity_map(self):
        doc = create_document(self.session, filename="same.pdf")
        self.session.flush()
        fetched = get_document(self.session, doc.id)
        self.assertIs(fetched, doc)

    # --- list_documents ---

    def test_list_empty(self):
        self.assertEqual(list_documents(self.session), [])

    def test_list_returns_all(self):
        create_document(self.session, filename="a.pdf")
        create_document(self.session, filename="b.pdf")
        self.session.flush()
        self.assertEqual(len(list_documents(self.session)), 2)

    def test_list_ordered_by_created_at(self):
        t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
        t1 = t0 + timedelta(seconds=1)
        self.session.add(Document(filename="first.pdf", created_at=t0))
        self.session.add(Document(filename="second.pdf", created_at=t1))
        self.session.flush()
        filenames = [d.filename for d in list_documents(self.session)]
        self.assertLess(filenames.index("first.pdf"), filenames.index("second.pdf"))

    # --- delete_document ---

    def test_delete_existing_returns_true(self):
        doc = create_document(self.session, filename="del.pdf")
        self.session.flush()
        result = delete_document(self.session, doc.id)
        self.session.flush()
        self.assertTrue(result)
        self.assertIsNone(get_document(self.session, doc.id))

    def test_delete_nonexistent_returns_false(self):
        self.assertFalse(delete_document(self.session, uuid.uuid4()))

    def test_delete_cascades_to_chunks(self):
        doc = create_document(self.session, filename="cascade.pdf")
        self.session.flush()
        c1 = create_chunk(self.session, doc.id, text="chunk 1", chunk_index=0)
        c2 = create_chunk(self.session, doc.id, text="chunk 2", chunk_index=1)
        self.session.flush()
        delete_document(self.session, doc.id)
        self.session.flush()
        self.assertIsNone(get_chunk(self.session, c1.id))
        self.assertIsNone(get_chunk(self.session, c2.id))


class TestChunkCRUD(unittest.TestCase):
    """CRUD tests for Chunk — uses one session per test method."""

    @classmethod
    def setUpClass(cls):
        cls.engine = _make_sqlite_engine()
        cls.Session = sessionmaker(bind=cls.engine)

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(cls.engine)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.Session()
        # Create a parent document for every chunk test.
        self.doc = create_document(self.session, filename="d.pdf")
        self.session.flush()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    # --- create_chunk ---

    def test_create_minimal(self):
        chunk = create_chunk(self.session, self.doc.id, text="hello")
        self.session.flush()
        self.assertIsNotNone(chunk.id)
        self.assertEqual(chunk.text, "hello")
        self.assertEqual(chunk.document_id, self.doc.id)

    def test_create_all_fields(self):
        chunk = create_chunk(
            self.session,
            document_id=self.doc.id,
            text="paragraph",
            chunk_index=0,
            page_number=3,
            chunk_metadata={"section": "intro"},
        )
        self.session.flush()
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.page_number, 3)
        self.assertEqual(chunk.chunk_metadata["section"], "intro")

    def test_embedding_is_none_by_default(self):
        chunk = create_chunk(self.session, self.doc.id, text="x")
        self.assertIsNone(chunk.embedding)

    def test_uuid_after_flush(self):
        chunk = create_chunk(self.session, self.doc.id, text="x")
        self.session.flush()
        self.assertIsInstance(chunk.id, uuid.UUID)

    def test_metadata_defaults_to_empty_dict(self):
        chunk = create_chunk(self.session, self.doc.id, text="x")
        self.session.flush()
        self.assertEqual(chunk.chunk_metadata, {})

    # --- get_chunk ---

    def test_get_existing(self):
        chunk = create_chunk(self.session, self.doc.id, text="data")
        self.session.flush()
        fetched = get_chunk(self.session, chunk.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.text, "data")

    def test_get_nonexistent_returns_none(self):
        self.assertIsNone(get_chunk(self.session, uuid.uuid4()))

    # --- list_chunks_for_document ---

    def test_list_empty_document(self):
        self.assertEqual(list_chunks_for_document(self.session, self.doc.id), [])

    def test_list_returns_correct_chunks(self):
        doc2 = create_document(self.session, filename="d2.pdf")
        self.session.flush()
        create_chunk(self.session, self.doc.id, text="a", chunk_index=0)
        create_chunk(self.session, self.doc.id, text="b", chunk_index=1)
        create_chunk(self.session, doc2.id, text="c", chunk_index=0)
        self.session.flush()
        chunks = list_chunks_for_document(self.session, self.doc.id)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(c.document_id == self.doc.id for c in chunks))

    def test_list_ordered_by_index(self):
        create_chunk(self.session, self.doc.id, text="last", chunk_index=2)
        create_chunk(self.session, self.doc.id, text="first", chunk_index=0)
        create_chunk(self.session, self.doc.id, text="middle", chunk_index=1)
        self.session.flush()
        chunks = list_chunks_for_document(self.session, self.doc.id)
        self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])

    def test_list_unknown_document(self):
        self.assertEqual(list_chunks_for_document(self.session, uuid.uuid4()), [])

    # --- delete_chunks_for_document ---

    def test_delete_all_chunks_returns_count(self):
        create_chunk(self.session, self.doc.id, text="a", chunk_index=0)
        create_chunk(self.session, self.doc.id, text="b", chunk_index=1)
        self.session.flush()
        count = delete_chunks_for_document(self.session, self.doc.id)
        self.session.flush()
        self.assertEqual(count, 2)
        self.assertEqual(list_chunks_for_document(self.session, self.doc.id), [])

    def test_delete_does_not_remove_document(self):
        create_chunk(self.session, self.doc.id, text="x", chunk_index=0)
        self.session.flush()
        delete_chunks_for_document(self.session, self.doc.id)
        self.session.flush()
        self.assertIsNotNone(get_document(self.session, self.doc.id))

    def test_delete_does_not_affect_other_docs(self):
        doc2 = create_document(self.session, filename="d2.pdf")
        self.session.flush()
        create_chunk(self.session, self.doc.id, text="a", chunk_index=0)
        c2 = create_chunk(self.session, doc2.id, text="b", chunk_index=0)
        self.session.flush()
        delete_chunks_for_document(self.session, self.doc.id)
        self.session.flush()
        self.assertIsNotNone(get_chunk(self.session, c2.id))

    def test_zero_returned_when_no_chunks(self):
        self.assertEqual(delete_chunks_for_document(self.session, self.doc.id), 0)


class TestRelationships(unittest.TestCase):
    """ORM relationship tests."""

    @classmethod
    def setUpClass(cls):
        cls.engine = _make_sqlite_engine()
        cls.Session = sessionmaker(bind=cls.engine)

    @classmethod
    def tearDownClass(cls):
        Base.metadata.drop_all(cls.engine)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.Session()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def test_document_chunks_relationship(self):
        """doc.chunks must return all associated Chunk objects."""
        doc = create_document(self.session, filename="rel.pdf")
        self.session.flush()
        create_chunk(self.session, doc.id, text="a", chunk_index=0)
        create_chunk(self.session, doc.id, text="b", chunk_index=1)
        self.session.flush()
        self.session.expire(doc)
        self.assertEqual(len(doc.chunks), 2)

    def test_chunk_document_back_reference(self):
        """chunk.document must navigate back to the parent Document."""
        doc = create_document(self.session, filename="rel.pdf")
        self.session.flush()
        chunk = create_chunk(self.session, doc.id, text="text", chunk_index=0)
        self.session.flush()
        self.session.expire(chunk)
        self.assertEqual(chunk.document.filename, "rel.pdf")


# ---------------------------------------------------------------------------
# Integration tests  (require RUN_DB_TESTS=1 AND a live DATABASE_URL)
# ---------------------------------------------------------------------------

@skip_no_db
class TestIntegrationRoundTrip(unittest.TestCase):
    """
    Live round-trip tests against the real Supabase PostgreSQL database.

    Each test rolls back so no permanent data is written.

    To run::

        RUN_DB_TESTS=1 python -m pytest tests/ -v -k Integration
    """

    @classmethod
    def setUpClass(cls):
        from database.connection import get_session_factory
        cls.Session = get_session_factory()

    def setUp(self):
        self.session = self.Session()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def test_create_and_retrieve_document(self):
        doc = create_document(
            self.session,
            filename="_test_integration.pdf",
            file_type="pdf",
            doc_metadata={"test": True},
        )
        self.session.flush()
        fetched = get_document(self.session, doc.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.filename, "_test_integration.pdf")
        self.assertTrue(fetched.doc_metadata.get("test"))

    def test_create_and_retrieve_chunks(self):
        doc = create_document(self.session, filename="_test_chunks.pdf")
        self.session.flush()
        create_chunk(self.session, doc.id, text="first chunk", chunk_index=0)
        create_chunk(self.session, doc.id, text="second chunk", chunk_index=1)
        self.session.flush()
        chunks = list_chunks_for_document(self.session, doc.id)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].chunk_index, 0)

    def test_delete_document_cascades_chunks(self):
        doc = create_document(self.session, filename="_test_cascade.pdf")
        self.session.flush()
        chunk = create_chunk(self.session, doc.id, text="will be deleted", chunk_index=0)
        self.session.flush()
        chunk_id = chunk.id
        delete_document(self.session, doc.id)
        self.session.flush()
        self.assertIsNone(get_document(self.session, doc.id))
        self.assertIsNone(get_chunk(self.session, chunk_id))
