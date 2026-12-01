"""
Tests for embeddings/service.py and the Day 3 vector persistence layer.

Strategy
--------
- EmbeddingService tests mock the underlying SentenceTransformer so the
  model weights are never loaded during the test run.  This keeps the
  suite fast and offline-friendly.
- DB-persistence tests use an in-memory SQLite engine (same approach as
  test_models_crud.py).  SQLite does not support the pgvector type, so
  the Vector(384) column is mapped as a JSON-encoded list via a custom
  TypeDecorator for testing purposes.
- Integration tests that call the real SentenceTransformer or the live
  Supabase DB are gated behind RUN_EMBED_TESTS=1 / RUN_DB_TESTS=1.

Run all offline tests::

    python -m pytest tests/test_embeddings.py -v -s

Run with the real model (slow on first run — downloads ~80 MB)::

    RUN_EMBED_TESTS=1 python -m pytest tests/test_embeddings.py -v -s -k Real
"""

from __future__ import annotations

import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from embeddings.service import EMBEDDING_DIM, MODEL_NAME, EmbeddingService


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

_RUN_EMBED = os.environ.get("RUN_EMBED_TESTS", "").strip() == "1"
_RUN_DB = (
    os.environ.get("RUN_DB_TESTS", "").strip() == "1"
    and bool(os.environ.get("DATABASE_URL", "").strip())
)

skip_no_embed = pytest.mark.skipif(
    not _RUN_EMBED,
    reason="Set RUN_EMBED_TESTS=1 to run tests that load the real model.",
)
skip_no_db = pytest.mark.skipif(
    not _RUN_DB,
    reason="Set RUN_DB_TESTS=1 and DATABASE_URL to run live DB tests.",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_model(dim: int = EMBEDDING_DIM) -> MagicMock:
    """Return a MagicMock that mimics SentenceTransformer.encode()."""
    model = MagicMock()
    # encode() with convert_to_numpy=True returns a 1-D ndarray for single
    # text and a 2-D ndarray for a list.
    def _encode(texts, convert_to_numpy=True, batch_size=64, show_progress_bar=False):
        if isinstance(texts, str):
            return np.zeros(dim, dtype=np.float32)
        return np.zeros((len(texts), dim), dtype=np.float32)
    model.encode.side_effect = _encode
    return model


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants(unittest.TestCase):
    def test_model_name(self):
        self.assertEqual(MODEL_NAME, "sentence-transformers/all-MiniLM-L6-v2")

    def test_embedding_dim(self):
        self.assertEqual(EMBEDDING_DIM, 384)


# ---------------------------------------------------------------------------
# EmbeddingService — unit tests (mocked model)
# ---------------------------------------------------------------------------

class TestEmbeddingServiceUnit(unittest.TestCase):
    """Tests that do NOT load the real model weights."""

    def _make_service(self, dim: int = EMBEDDING_DIM) -> EmbeddingService:
        svc = EmbeddingService()
        EmbeddingService._cached_model = _fake_model(dim)
        return svc

    def tearDown(self):
        # Reset cached model after each test so tests are independent.
        EmbeddingService._cached_model = None

    # --- embed_one ---

    def test_embed_one_returns_list_of_floats(self):
        svc = self._make_service()
        result = svc.embed_one("Hello world")
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(v, float) for v in result))

    def test_embed_one_correct_dimension(self):
        svc = self._make_service()
        result = svc.embed_one("test text")
        self.assertEqual(len(result), EMBEDDING_DIM)

    def test_embed_one_empty_string_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.embed_one("")

    def test_embed_one_whitespace_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.embed_one("   \t\n  ")

    def test_embed_one_non_string_raises(self):
        svc = self._make_service()
        with self.assertRaises(TypeError):
            svc.embed_one(123)  # type: ignore[arg-type]

    def test_embed_one_dimension_mismatch_raises(self):
        """If the model returns the wrong dimension, ValueError is raised."""
        svc = EmbeddingService()
        EmbeddingService._cached_model = _fake_model(dim=512)  # wrong dim
        with self.assertRaises(ValueError, msg="dimension mismatch"):
            svc.embed_one("some text")

    def test_embed_one_calls_model_encode(self):
        svc = self._make_service()
        svc.embed_one("some text")
        EmbeddingService._cached_model.encode.assert_called_once()

    # --- embed_batch ---

    def test_embed_batch_returns_list_of_lists(self):
        svc = self._make_service()
        result = svc.embed_batch(["text one", "text two", "text three"])
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 3)
        for vec in result:
            self.assertIsInstance(vec, list)
            self.assertEqual(len(vec), EMBEDDING_DIM)

    def test_embed_batch_single_item(self):
        svc = self._make_service()
        result = svc.embed_batch(["only one"])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), EMBEDDING_DIM)

    def test_embed_batch_empty_list_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.embed_batch([])

    def test_embed_batch_empty_text_in_list_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.embed_batch(["valid text", ""])

    def test_embed_batch_whitespace_text_raises(self):
        svc = self._make_service()
        with self.assertRaises(ValueError):
            svc.embed_batch(["valid", "   "])

    def test_embed_batch_calls_model_once(self):
        """Batch should call model.encode once, not once per text."""
        svc = self._make_service()
        svc.embed_batch(["a", "b", "c"])
        self.assertEqual(EmbeddingService._cached_model.encode.call_count, 1)

    # --- embed_chunks ---

    def test_embed_chunks_attaches_embedding_key(self):
        svc = self._make_service()
        chunks = [
            {"text": "chunk one", "chunk_index": 0},
            {"text": "chunk two", "chunk_index": 1},
        ]
        result = svc.embed_chunks(chunks)
        self.assertEqual(len(result), 2)
        for item in result:
            self.assertIn("embedding", item)
            self.assertEqual(len(item["embedding"]), EMBEDDING_DIM)

    def test_embed_chunks_does_not_mutate_input(self):
        svc = self._make_service()
        original = {"text": "some text", "chunk_index": 0}
        chunks = [original]
        result = svc.embed_chunks(chunks)
        self.assertNotIn("embedding", original)       # original unchanged
        self.assertIn("embedding", result[0])         # copy has embedding

    def test_embed_chunks_preserves_other_keys(self):
        svc = self._make_service()
        chunks = [{"text": "hello", "page_number": 3, "chunk_index": 0}]
        result = svc.embed_chunks(chunks)
        self.assertEqual(result[0]["page_number"], 3)
        self.assertEqual(result[0]["chunk_index"], 0)

    def test_embed_chunks_missing_text_key_raises(self):
        svc = self._make_service()
        with self.assertRaises(KeyError):
            svc.embed_chunks([{"content": "wrong key"}])

    def test_embed_chunks_custom_text_key(self):
        svc = self._make_service()
        chunks = [{"body": "some content"}]
        result = svc.embed_chunks(chunks, text_key="body")
        self.assertIn("embedding", result[0])

    def test_embed_chunks_empty_list_returns_empty(self):
        svc = self._make_service()
        result = svc.embed_chunks([])
        self.assertEqual(result, [])

    # --- model caching ---

    def test_model_loaded_lazily(self):
        """Model should not be loaded until embed_one/batch is called."""
        EmbeddingService._cached_model = None
        with patch("embeddings.service.SentenceTransformer") as MockST:
            MockST.return_value = _fake_model()
            svc = EmbeddingService()
            MockST.assert_not_called()     # not loaded at construction
            svc.embed_one("text")
            MockST.assert_called_once()    # loaded on first call

    def test_model_loaded_only_once(self):
        """Multiple calls should reuse the same model instance."""
        EmbeddingService._cached_model = None
        with patch("embeddings.service.SentenceTransformer") as MockST:
            MockST.return_value = _fake_model()
            svc = EmbeddingService()
            svc.embed_one("text 1")
            svc.embed_one("text 2")
            svc.embed_batch(["text 3", "text 4"])
            self.assertEqual(MockST.call_count, 1)  # loaded once total


# ---------------------------------------------------------------------------
# DB-persistence tests: Vector(384) round-trips via SQLite
# ---------------------------------------------------------------------------
# SQLite doesn't support the pgvector Vector type natively, so we use a
# TypeDecorator that serialises the vector as a JSON string for SQLite only.
# This validates that the ORM layer correctly stores and retrieves embeddings.
# ---------------------------------------------------------------------------

class TestVectorPersistence(unittest.TestCase):
    """Test that embeddings survive a session flush/reload round-trip."""

    @classmethod
    def setUpClass(cls):
        # Build a test-only SQLite engine with a JSON-based vector shim.
        import json
        from sqlalchemy import create_engine, event, types
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import StaticPool
        from pgvector.sqlalchemy import Vector

        # Shim: store vector as JSON text in SQLite.
        class VectorAsJSON(types.TypeDecorator):
            impl = types.Text
            cache_ok = True

            def process_bind_param(self, value, dialect):
                if value is None:
                    return None
                return json.dumps(value if isinstance(value, list) else list(value))

            def process_result_value(self, value, dialect):
                if value is None:
                    return None
                return json.loads(value)

        # Monkey-patch Vector so SQLite receives VectorAsJSON instead.
        # We only do this for the test engine; production uses psycopg2.
        from pgvector import sqlalchemy as pv_sa
        cls._orig_vector_class = pv_sa.Vector

        class PatchedVector(VectorAsJSON):
            def __init__(self, dim=None):
                super().__init__()
                self.dim = dim

        pv_sa.Vector = PatchedVector

        # Rebuild Base/models with the patched type active.
        import importlib
        import database.models as dm
        importlib.reload(dm)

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
        cls._pv_sa = pv_sa

    @classmethod
    def tearDownClass(cls):
        # Restore original Vector class.
        cls._pv_sa.Vector = cls._orig_vector_class
        import importlib
        import database.models as dm
        importlib.reload(dm)
        cls.engine.dispose()

    def setUp(self):
        self.session = self.Session()

    def tearDown(self):
        self.session.rollback()
        self.session.close()

    def _make_doc(self):
        from database.crud import create_document
        doc = create_document(self.session, filename="test.pdf")
        self.session.flush()
        return doc

    def test_chunk_saved_with_embedding(self):
        """A chunk created with an embedding should round-trip correctly."""
        from database.crud import create_chunk, get_chunk
        doc = self._make_doc()
        vec = [float(i) / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]
        chunk = create_chunk(
            self.session,
            document_id=doc.id,
            text="Neural networks introduction.",
            chunk_index=0,
            page_number=1,
            embedding=vec,
        )
        self.session.flush()
        self.session.expire(chunk)
        reloaded = get_chunk(self.session, chunk.id)
        self.assertIsNotNone(reloaded.embedding)
        self.assertEqual(len(reloaded.embedding), EMBEDDING_DIM)
        self.assertAlmostEqual(reloaded.embedding[0], vec[0], places=5)

    def test_chunk_saved_without_embedding_is_none(self):
        """A chunk created without an embedding should have None."""
        from database.crud import create_chunk, get_chunk
        doc = self._make_doc()
        chunk = create_chunk(self.session, document_id=doc.id, text="text")
        self.session.flush()
        self.session.expire(chunk)
        reloaded = get_chunk(self.session, chunk.id)
        self.assertIsNone(reloaded.embedding)

    def test_set_chunk_embedding(self):
        """set_chunk_embedding should update an existing None embedding."""
        from database.crud import create_chunk, get_chunk, set_chunk_embedding
        doc = self._make_doc()
        chunk = create_chunk(self.session, document_id=doc.id, text="some text")
        self.session.flush()

        vec = [0.1] * EMBEDDING_DIM
        result = set_chunk_embedding(self.session, chunk.id, vec)
        self.session.flush()

        self.assertTrue(result)
        self.session.expire(chunk)
        reloaded = get_chunk(self.session, chunk.id)
        self.assertEqual(len(reloaded.embedding), EMBEDDING_DIM)

    def test_set_chunk_embedding_nonexistent_returns_false(self):
        """set_chunk_embedding on a missing chunk returns False."""
        from database.crud import set_chunk_embedding
        result = set_chunk_embedding(self.session, uuid.uuid4(), [0.0] * EMBEDDING_DIM)
        self.assertFalse(result)

    def test_all_chunk_fields_preserved(self):
        """document_id, chunk_index, page_number, text all survive a flush."""
        from database.crud import create_chunk, get_chunk
        doc = self._make_doc()
        vec = [0.5] * EMBEDDING_DIM
        chunk = create_chunk(
            self.session,
            document_id=doc.id,
            text="Important paragraph.",
            chunk_index=2,
            page_number=5,
            chunk_metadata={"section": "intro"},
            embedding=vec,
        )
        self.session.flush()
        self.session.expire(chunk)
        c = get_chunk(self.session, chunk.id)
        self.assertEqual(c.document_id, doc.id)
        self.assertEqual(c.chunk_index, 2)
        self.assertEqual(c.page_number, 5)
        self.assertEqual(c.text, "Important paragraph.")
        self.assertEqual(c.chunk_metadata["section"], "intro")
        self.assertEqual(len(c.embedding), EMBEDDING_DIM)

    def test_batch_embed_and_save(self):
        """embed_chunks + bulk create_chunk round-trip."""
        from database.crud import create_chunk, list_chunks_for_document

        # Mock the model so we don't need weights.
        EmbeddingService._cached_model = _fake_model()
        svc = EmbeddingService()

        doc = self._make_doc()
        raw_chunks = [
            {"text": "Introduction text.", "chunk_index": 0, "page_number": 1},
            {"text": "Methods section.",   "chunk_index": 1, "page_number": 2},
            {"text": "Results section.",   "chunk_index": 2, "page_number": 3},
        ]
        embedded = svc.embed_chunks(raw_chunks)

        for item in embedded:
            create_chunk(
                self.session,
                document_id=doc.id,
                text=item["text"],
                chunk_index=item["chunk_index"],
                page_number=item["page_number"],
                embedding=item["embedding"],
            )
        self.session.flush()

        saved = list_chunks_for_document(self.session, doc.id)
        self.assertEqual(len(saved), 3)
        for chunk in saved:
            self.assertIsNotNone(chunk.embedding)
            self.assertEqual(len(chunk.embedding), EMBEDDING_DIM)

        EmbeddingService._cached_model = None


# ---------------------------------------------------------------------------
# Real model integration tests  (slow — requires RUN_EMBED_TESTS=1)
# ---------------------------------------------------------------------------

@skip_no_embed
class TestEmbeddingServiceReal(unittest.TestCase):
    """Tests that load the actual sentence-transformer model."""

    @classmethod
    def setUpClass(cls):
        EmbeddingService._cached_model = None
        cls.svc = EmbeddingService()

    def test_real_embed_one_dimension(self):
        vec = self.svc.embed_one("The quick brown fox jumps over the lazy dog.")
        self.assertEqual(len(vec), EMBEDDING_DIM)

    def test_real_embed_one_values_are_floats(self):
        vec = self.svc.embed_one("test sentence")
        self.assertTrue(all(isinstance(v, float) for v in vec))

    def test_real_embed_one_nonzero(self):
        vec = self.svc.embed_one("machine learning")
        self.assertGreater(sum(abs(v) for v in vec), 0)

    def test_real_embed_batch_consistent_dim(self):
        texts = ["sentence one", "sentence two", "sentence three"]
        vecs = self.svc.embed_batch(texts)
        self.assertEqual(len(vecs), 3)
        for v in vecs:
            self.assertEqual(len(v), EMBEDDING_DIM)

    def test_real_similar_texts_closer_than_dissimilar(self):
        """Semantically similar texts should produce more similar vectors."""
        import math

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            return dot / (na * nb) if na and nb else 0.0

        v1 = self.svc.embed_one("The dog sat on the mat.")
        v2 = self.svc.embed_one("A dog was sitting on a mat.")   # similar
        v3 = self.svc.embed_one("Quantum field theory equations.")  # dissimilar

        self.assertGreater(cosine(v1, v2), cosine(v1, v3))
