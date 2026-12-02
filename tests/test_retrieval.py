"""
Tests for retrieval/service.py and database/crud.search_similar_chunks.

Test layers
-----------
1. TestRetrievalResult        — dataclass construction and to_dict().
2. TestSearchSimilarChunksUnit — unit tests for the new crud function using
                                  a mocked session (no real DB).
3. TestRetrievalServiceUnit   — unit tests for RetrievalService with both
                                  EmbeddingService and search_similar_chunks
                                  mocked out.  Verifies orchestration logic,
                                  edge cases, and RetrievalResult assembly.
4. TestRetrievalServiceDB     — integration tests against an in-memory SQLite
                                  database with the same pgvector shim used in
                                  test_embeddings.py.  Validates the full path
                                  from retrieve() down to the ORM query.
5. TestRetrievalServiceLive   — skipped unless RUN_DB_TESTS=1 + DATABASE_URL.

Run offline tests::

    python -m pytest tests/test_retrieval.py -v -s

Run live tests::

    RUN_DB_TESTS=1 python -m pytest tests/test_retrieval.py -v -s -k Live
"""

from __future__ import annotations

import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

import pytest

from retrieval.service import RetrievalResult, RetrievalService
from embeddings.service import EMBEDDING_DIM, EmbeddingService


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

_RUN_DB = (
    os.environ.get("RUN_DB_TESTS", "").strip() == "1"
    and bool(os.environ.get("DATABASE_URL", "").strip())
)
skip_no_db = pytest.mark.skipif(
    not _RUN_DB,
    reason="Set RUN_DB_TESTS=1 and DATABASE_URL to run live DB tests.",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _zero_vector(dim: int = EMBEDDING_DIM) -> list[float]:
    return [0.0] * dim


def _make_fake_chunk(
    text: str = "sample text",
    chunk_index: int = 0,
    page_number: int | None = 1,
    has_embedding: bool = True,
    doc_id: uuid.UUID | None = None,
) -> MagicMock:
    """Return a MagicMock that quacks like a Chunk ORM object."""
    chunk = MagicMock()
    chunk.id = uuid.uuid4()
    chunk.document_id = doc_id or uuid.uuid4()
    chunk.text = text
    chunk.chunk_index = chunk_index
    chunk.page_number = page_number
    chunk.embedding = _zero_vector() if has_embedding else None
    return chunk


def _make_fake_doc(
    filename: str = "report.pdf",
    doc_metadata: dict | None = None,
    doc_id: uuid.UUID | None = None,
) -> MagicMock:
    doc = MagicMock()
    doc.id = doc_id or uuid.uuid4()
    doc.filename = filename
    doc.doc_metadata = doc_metadata or {}
    return doc


# ---------------------------------------------------------------------------
# 1. RetrievalResult
# ---------------------------------------------------------------------------

class TestRetrievalResult(unittest.TestCase):

    def _make(self, **kwargs) -> RetrievalResult:
        defaults = dict(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="test.pdf",
            chunk_text="Some text.",
            chunk_index=0,
            page_number=1,
            score=0.87,
        )
        defaults.update(kwargs)
        return RetrievalResult(**defaults)

    def test_construction(self):
        r = self._make()
        self.assertEqual(r.filename, "test.pdf")
        self.assertAlmostEqual(r.score, 0.87)

    def test_frozen_immutable(self):
        r = self._make()
        with self.assertRaises((AttributeError, TypeError)):
            r.score = 0.5  # type: ignore[misc]

    def test_to_dict_keys(self):
        r = self._make()
        d = r.to_dict()
        expected_keys = {
            "chunk_id", "document_id", "filename", "chunk_text",
            "chunk_index", "page_number", "score", "doc_metadata",
        }
        self.assertEqual(set(d.keys()), expected_keys)

    def test_to_dict_uuids_are_strings(self):
        r = self._make()
        d = r.to_dict()
        self.assertIsInstance(d["chunk_id"], str)
        self.assertIsInstance(d["document_id"], str)

    def test_to_dict_score_is_float(self):
        r = self._make(score=0.75)
        self.assertAlmostEqual(r.to_dict()["score"], 0.75)

    def test_page_number_none_allowed(self):
        r = self._make(page_number=None)
        self.assertIsNone(r.page_number)
        self.assertIsNone(r.to_dict()["page_number"])

    def test_doc_metadata_defaults_to_empty_dict(self):
        r = self._make()
        self.assertEqual(r.doc_metadata, {})

    def test_doc_metadata_stored(self):
        r = self._make(doc_metadata={"author": "Alice"})
        self.assertEqual(r.doc_metadata["author"], "Alice")


# ---------------------------------------------------------------------------
# 2. search_similar_chunks (unit — mocked session)
# ---------------------------------------------------------------------------

class TestSearchSimilarChunksUnit(unittest.TestCase):
    """
    Test the new CRUD function without hitting any database.
    We verify argument validation and the similarity score conversion.
    """

    def test_top_k_zero_raises(self):
        from database.crud import search_similar_chunks
        mock_session = MagicMock()
        with self.assertRaises(ValueError):
            search_similar_chunks(mock_session, _zero_vector(), top_k=0)

    def test_top_k_negative_raises(self):
        from database.crud import search_similar_chunks
        mock_session = MagicMock()
        with self.assertRaises(ValueError):
            search_similar_chunks(mock_session, _zero_vector(), top_k=-1)

    def test_empty_query_vector_raises(self):
        from database.crud import search_similar_chunks
        mock_session = MagicMock()
        with self.assertRaises(ValueError):
            search_similar_chunks(mock_session, [], top_k=5)

    def test_score_conversion_distance_zero(self):
        """cosine distance 0 → similarity 1.0 (identical vectors)."""
        from database.crud import search_similar_chunks
        chunk = _make_fake_chunk()
        mock_session = MagicMock()
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = [(chunk, 0.0)]

        results = search_similar_chunks(mock_session, _zero_vector(), top_k=1)
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0][1], 1.0)

    def test_score_conversion_distance_one(self):
        """cosine distance 1 → similarity 0.0 (orthogonal vectors)."""
        from database.crud import search_similar_chunks
        chunk = _make_fake_chunk()
        mock_session = MagicMock()
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = [(chunk, 1.0)]

        results = search_similar_chunks(mock_session, _zero_vector(), top_k=1)
        self.assertAlmostEqual(results[0][1], 0.0)

    def test_score_clamped_at_zero(self):
        """cosine distance > 1 (can happen near antipodal vectors) is clamped."""
        from database.crud import search_similar_chunks
        chunk = _make_fake_chunk()
        mock_session = MagicMock()
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = [(chunk, 1.8)]

        results = search_similar_chunks(mock_session, _zero_vector(), top_k=1)
        self.assertGreaterEqual(results[0][1], 0.0)

    def test_empty_db_returns_empty(self):
        from database.crud import search_similar_chunks
        mock_session = MagicMock()
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = []

        results = search_similar_chunks(mock_session, _zero_vector(), top_k=5)
        self.assertEqual(results, [])


# ---------------------------------------------------------------------------
# 3. RetrievalService — unit tests (fully mocked)
# ---------------------------------------------------------------------------

class TestRetrievalServiceUnit(unittest.TestCase):
    """
    Test RetrievalService orchestration logic without touching the DB or
    loading the embedding model.
    """

    def _make_service(self) -> RetrievalService:
        """Return a RetrievalService with a mocked EmbeddingService."""
        mock_embedder = MagicMock(spec=EmbeddingService)
        mock_embedder.embed_one.return_value = _zero_vector()
        return RetrievalService(embedding_service=mock_embedder, default_top_k=3)

    # --- input validation ---

    def test_empty_string_returns_empty(self):
        svc = self._make_service()
        result = svc.retrieve("", session=MagicMock())
        self.assertEqual(result, [])

    def test_whitespace_only_returns_empty(self):
        svc = self._make_service()
        result = svc.retrieve("   \t\n", session=MagicMock())
        self.assertEqual(result, [])

    def test_none_question_returns_empty(self):
        svc = self._make_service()
        result = svc.retrieve(None, session=MagicMock())  # type: ignore
        self.assertEqual(result, [])

    def test_invalid_top_k_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.retrieve("valid question", session=MagicMock(), top_k=0)

    # --- empty DB ---

    def test_no_chunks_returns_empty(self):
        svc = self._make_service()
        mock_session = MagicMock()
        with patch("retrieval.service.search_similar_chunks", return_value=[]):
            result = svc.retrieve("What is ML?", session=mock_session)
        self.assertEqual(result, [])

    # --- normal path ---

    def test_returns_correct_number_of_results(self):
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        fake_chunks = [
            (_make_fake_chunk(f"chunk {i}", doc_id=doc_id), 0.9 - i * 0.1)
            for i in range(3)
        ]
        svc = self._make_service()
        mock_session = MagicMock()

        with patch("retrieval.service.search_similar_chunks", return_value=fake_chunks), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            results = svc.retrieve("test question", session=mock_session, top_k=3)

        self.assertEqual(len(results), 3)

    def test_results_are_retrieval_result_instances(self):
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        chunk = _make_fake_chunk(doc_id=doc_id)
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks", return_value=[(chunk, 0.85)]), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            results = svc.retrieve("test", session=MagicMock())

        self.assertIsInstance(results[0], RetrievalResult)

    def test_result_fields_populated_correctly(self):
        doc_id = uuid.uuid4()
        chunk_id = uuid.uuid4()
        fake_doc = _make_fake_doc(filename="paper.pdf", doc_id=doc_id,
                                  doc_metadata={"year": 2024})
        chunk = _make_fake_chunk(
            text="Deep learning basics.",
            chunk_index=2,
            page_number=5,
            doc_id=doc_id,
        )
        chunk.id = chunk_id
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks",
                   return_value=[(chunk, 0.92)]), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            results = svc.retrieve("deep learning", session=MagicMock())

        r = results[0]
        self.assertEqual(r.chunk_id, chunk_id)
        self.assertEqual(r.document_id, doc_id)
        self.assertEqual(r.filename, "paper.pdf")
        self.assertEqual(r.chunk_text, "Deep learning basics.")
        self.assertEqual(r.chunk_index, 2)
        self.assertEqual(r.page_number, 5)
        self.assertAlmostEqual(r.score, 0.92)
        self.assertEqual(r.doc_metadata["year"], 2024)

    def test_results_ordered_best_first(self):
        """search_similar_chunks returns in order; service must preserve it."""
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        ordered_hits = [
            (_make_fake_chunk(f"chunk {i}", doc_id=doc_id), 0.95 - i * 0.1)
            for i in range(3)
        ]
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks",
                   return_value=ordered_hits), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            results = svc.retrieve("question", session=MagicMock())

        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_document_fetched_once_per_unique_doc(self):
        """get_document should be called once per unique document_id."""
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        # Three chunks from the same document
        hits = [
            (_make_fake_chunk(f"c{i}", doc_id=doc_id), 0.9 - i * 0.05)
            for i in range(3)
        ]
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks", return_value=hits), \
             patch("retrieval.service.get_document", return_value=fake_doc) as mock_get:
            svc.retrieve("question", session=MagicMock())

        # Only one DB call despite three chunks
        self.assertEqual(mock_get.call_count, 1)

    def test_missing_document_uses_fallback_filename(self):
        """If get_document returns None, filename should fall back to 'unknown'."""
        chunk = _make_fake_chunk()
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks",
                   return_value=[(chunk, 0.8)]), \
             patch("retrieval.service.get_document", return_value=None):
            results = svc.retrieve("question", session=MagicMock())

        self.assertEqual(results[0].filename, "unknown")

    def test_page_number_none_propagated(self):
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        chunk = _make_fake_chunk(page_number=None, doc_id=doc_id)
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks",
                   return_value=[(chunk, 0.7)]), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            results = svc.retrieve("question", session=MagicMock())

        self.assertIsNone(results[0].page_number)

    def test_embedding_called_with_stripped_question(self):
        """Leading/trailing whitespace should be stripped before embedding."""
        svc = self._make_service()
        mock_session = MagicMock()

        with patch("retrieval.service.search_similar_chunks", return_value=[]):
            svc.retrieve("  deep learning  ", session=mock_session)

        svc._embedder.embed_one.assert_called_once_with("deep learning")

    def test_uses_default_top_k(self):
        """When top_k is omitted, default_top_k is used."""
        svc = RetrievalService(
            embedding_service=MagicMock(spec=EmbeddingService,
                                        embed_one=MagicMock(return_value=_zero_vector())),
            default_top_k=7,
        )
        with patch("retrieval.service.search_similar_chunks",
                   return_value=[]) as mock_search:
            svc.retrieve("question", session=MagicMock())

        _, kwargs = mock_search.call_args
        self.assertEqual(kwargs.get("top_k") or mock_search.call_args[0][2], 7)

    # --- retrieve_texts ---

    def test_retrieve_texts_returns_strings(self):
        doc_id = uuid.uuid4()
        fake_doc = _make_fake_doc(doc_id=doc_id)
        chunks = [_make_fake_chunk(f"text {i}", doc_id=doc_id) for i in range(2)]
        hits = [(c, 0.9 - i * 0.1) for i, c in enumerate(chunks)]
        svc = self._make_service()

        with patch("retrieval.service.search_similar_chunks", return_value=hits), \
             patch("retrieval.service.get_document", return_value=fake_doc):
            texts = svc.retrieve_texts("question", session=MagicMock())

        self.assertEqual(len(texts), 2)
        self.assertTrue(all(isinstance(t, str) for t in texts))

    def test_retrieve_texts_empty_question(self):
        svc = self._make_service()
        texts = svc.retrieve_texts("", session=MagicMock())
        self.assertEqual(texts, [])


# ---------------------------------------------------------------------------
# 4. RetrievalService — SQLite integration (real CRUD, mocked vector search)
# ---------------------------------------------------------------------------

class TestRetrievalServiceDB(unittest.TestCase):
    """
    Integration tests that exercise the full retrieve() path with a real
    in-memory SQLite database for Document/Chunk persistence.

    ``search_similar_chunks`` is patched to return the chunks we insert via
    CRUD so the test does not depend on pgvector's vector operators (which
    SQLite does not support).  Every other layer — session management,
    get_document(), RetrievalResult assembly — runs against real SQLite.
    """

    @classmethod
    def setUpClass(cls):
        import json
        from sqlalchemy import create_engine, event, types
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import StaticPool
        from pgvector import sqlalchemy as pv_sa

        # Shim Vector(384) → JSON text so SQLite can store embeddings.
        class VectorAsJSON(types.TypeDecorator):
            impl = types.Text
            cache_ok = True

            def process_bind_param(self, value, dialect):
                if value is None:
                    return None
                return json.dumps(list(value) if not isinstance(value, list) else value)

            def process_result_value(self, value, dialect):
                if value is None:
                    return None
                return json.loads(value)

        cls._orig_vector = pv_sa.Vector

        class PatchedVector(VectorAsJSON):
            def __init__(self, dim=None):
                super().__init__()
                self.dim = dim

        pv_sa.Vector = PatchedVector

        import importlib
        import database.models as dm
        importlib.reload(dm)
        import database.crud as dc
        importlib.reload(dc)

        engine = create_engine(
            "sqlite:///:memory:",
            echo=False,
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine, "connect")
        def set_pragma(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        dm.Base.metadata.create_all(engine)
        cls.Session = sessionmaker(bind=engine)
        cls.engine = engine
        cls.dm = dm
        cls.dc = dc
        cls._pv_sa = pv_sa

    @classmethod
    def tearDownClass(cls):
        cls._pv_sa.Vector = cls._orig_vector
        import importlib, database.models as dm, database.crud as dc
        importlib.reload(dm)
        importlib.reload(dc)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.Session()
        self._embedder = MagicMock(spec=EmbeddingService)
        self._embedder.embed_one.return_value = _zero_vector()
        self.svc = RetrievalService(
            embedding_service=self._embedder, default_top_k=5
        )

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def _add_doc_with_chunks(self, filename: str, texts: list[str]):
        """Insert a document + embedded chunks; return (doc, chunks)."""
        doc = self.dc.create_document(self.session, filename=filename)
        self.session.flush()
        chunks = []
        for i, text in enumerate(texts):
            c = self.dc.create_chunk(
                self.session,
                document_id=doc.id,
                text=text,
                chunk_index=i,
                page_number=i + 1,
                embedding=_zero_vector(),
            )
            chunks.append(c)
        self.session.flush()
        return doc, chunks

    def _patch_search(self, hits: list[tuple]) -> object:
        """Return a context manager that patches search_similar_chunks."""
        return patch("retrieval.service.search_similar_chunks", return_value=hits)

    # ------------------------------------------------------------------ tests

    def test_retrieve_returns_results(self):
        doc, chunks = self._add_doc_with_chunks("ml.pdf", ["Gradient descent."])
        hits = [(chunks[0], 0.9)]
        with self._patch_search(hits):
            results = self.svc.retrieve("machine learning", self.session)
        self.assertEqual(len(results), 1)

    def test_retrieve_result_has_correct_filename(self):
        doc, chunks = self._add_doc_with_chunks("neural.pdf", ["Neural networks."])
        with self._patch_search([(chunks[0], 0.88)]):
            results = self.svc.retrieve("neural", self.session)
        self.assertEqual(results[0].filename, "neural.pdf")

    def test_retrieve_empty_question_returns_empty(self):
        self._add_doc_with_chunks("any.pdf", ["some text"])
        results = self.svc.retrieve("", self.session)
        self.assertEqual(results, [])

    def test_retrieve_no_chunks_returns_empty(self):
        with self._patch_search([]):
            results = self.svc.retrieve("anything", self.session)
        self.assertEqual(results, [])

    def test_retrieve_top_k_limits_results(self):
        doc, chunks = self._add_doc_with_chunks(
            "big.pdf", [f"Chunk {i}." for i in range(5)]
        )
        hits = [(c, 0.9 - i * 0.05) for i, c in enumerate(chunks[:3])]
        with self._patch_search(hits):
            results = self.svc.retrieve("content", self.session, top_k=3)
        self.assertLessEqual(len(results), 3)

    def test_retrieve_result_fields(self):
        doc, chunks = self._add_doc_with_chunks("fields.pdf", ["Field test text."])
        with self._patch_search([(chunks[0], 0.75)]):
            results = self.svc.retrieve("field", self.session, top_k=1)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertIsInstance(r.chunk_id, uuid.UUID)
        self.assertIsInstance(r.document_id, uuid.UUID)
        self.assertEqual(r.filename, "fields.pdf")
        self.assertEqual(r.chunk_text, "Field test text.")
        self.assertAlmostEqual(r.score, 0.75)
        self.assertGreaterEqual(r.score, 0.0)
        self.assertLessEqual(r.score, 1.0)

    def test_retrieve_texts_convenience(self):
        doc, chunks = self._add_doc_with_chunks("text.pdf", ["Alpha.", "Beta."])
        hits = [(c, 0.9 - i * 0.1) for i, c in enumerate(chunks)]
        with self._patch_search(hits):
            texts = self.svc.retrieve_texts("alpha", self.session, top_k=2)
        self.assertIsInstance(texts, list)
        self.assertTrue(all(isinstance(t, str) for t in texts))

    def test_chunks_without_embedding_handled(self):
        """Service returns nothing for chunks that search_similar_chunks excludes."""
        doc, _ = self._add_doc_with_chunks("mixed.pdf", ["has embedding"])
        # Also add a chunk without embedding (simulated by search returning only embedded one)
        self.dc.create_chunk(
            self.session, doc.id, text="no embedding",
            chunk_index=1, embedding=None,
        )
        self.session.flush()
        # search_similar_chunks would naturally exclude the NULL embedding chunk;
        # simulate that by only returning the first chunk.
        _, embedded_chunks = self._add_doc_with_chunks("emb.pdf", ["has embedding"])
        with self._patch_search([(embedded_chunks[0], 0.8)]):
            results = self.svc.retrieve("test", self.session)
        texts = [r.chunk_text for r in results]
        self.assertNotIn("no embedding", texts)

    def test_multiple_documents_all_searchable(self):
        doc_a, chunks_a = self._add_doc_with_chunks("doc_a.pdf", ["Content A."])
        doc_b, chunks_b = self._add_doc_with_chunks("doc_b.pdf", ["Content B."])
        hits = [(chunks_a[0], 0.9), (chunks_b[0], 0.8)]
        with self._patch_search(hits):
            results = self.svc.retrieve("content", self.session, top_k=10)
        filenames = {r.filename for r in results}
        self.assertIn("doc_a.pdf", filenames)
        self.assertIn("doc_b.pdf", filenames)

    def test_to_dict_serialisable(self):
        """to_dict() output must be JSON-serialisable."""
        import json
        doc, chunks = self._add_doc_with_chunks("serial.pdf", ["Serialisable text."])
        with self._patch_search([(chunks[0], 0.82)]):
            results = self.svc.retrieve("serial", self.session, top_k=1)
        self.assertTrue(len(results) > 0)
        json.dumps(results[0].to_dict())  # must not raise

    def test_document_fetched_once_per_doc_id(self):
        """get_document is called once per unique document_id, not per chunk."""
        doc, chunks = self._add_doc_with_chunks(
            "cache.pdf", ["chunk a", "chunk b", "chunk c"]
        )
        hits = [(c, 0.9 - i * 0.05) for i, c in enumerate(chunks)]
        with self._patch_search(hits), \
             patch("retrieval.service.get_document",
                   wraps=lambda s, did: self.dc.get_document(s, did)) as mock_get:
            self.svc.retrieve("test", self.session)
        self.assertEqual(mock_get.call_count, 1)

    def test_page_number_preserved(self):
        doc, chunks = self._add_doc_with_chunks("pages.pdf", ["page content"])
        with self._patch_search([(chunks[0], 0.7)]):
            results = self.svc.retrieve("page", self.session, top_k=1)
        self.assertEqual(results[0].page_number, 1)

    def test_chunk_index_preserved(self):
        doc, chunks = self._add_doc_with_chunks("idx.pdf", ["first chunk", "second chunk"])
        with self._patch_search([(chunks[1], 0.8)]):
            results = self.svc.retrieve("second", self.session, top_k=1)
        self.assertEqual(results[0].chunk_index, 1)


# ---------------------------------------------------------------------------
# 5. Live Supabase integration tests
# ---------------------------------------------------------------------------

@skip_no_db
class TestRetrievalServiceLive(unittest.TestCase):
    """
    End-to-end tests against the real Supabase database.

    Creates test rows and rolls them back; nothing is permanently written.

    Run with::

        RUN_DB_TESTS=1 python -m pytest tests/test_retrieval.py -v -s -k Live
    """

    @classmethod
    def setUpClass(cls):
        from database.connection import get_session_factory
        cls.Session = get_session_factory()
        cls.svc = RetrievalService(default_top_k=3)

    def setUp(self):
        self.session = self.Session()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def test_retrieve_returns_list(self):
        from database.crud import create_document, create_chunk
        doc = create_document(self.session, filename="_live_test.pdf")
        self.session.flush()
        vec = self.svc._embedder.embed_one("live integration test chunk text")
        create_chunk(
            self.session, doc.id,
            text="live integration test chunk text",
            chunk_index=0, page_number=1, embedding=vec,
        )
        self.session.flush()
        results = self.svc.retrieve("integration test", self.session, top_k=3)
        self.assertIsInstance(results, list)

    def test_empty_question_live(self):
        results = self.svc.retrieve("", self.session)
        self.assertEqual(results, [])
