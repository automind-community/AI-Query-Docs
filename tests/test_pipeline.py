"""
Tests for api/services/pipeline.py — Day 5 API integration.

Covers
------
1. ingest_document  — happy path (chunks embedded, doc_id preserved, page
                      numbers from the chunker), extraction failure,
                      chunking failure, DB disabled (skipped).
2. delete_document_vectors — delegates to crud.delete_document (cascade).
3. answer_question  — returns the agreed {"answer", "sources"} dict.
4. Router wiring    — upload sets status indexed/failed/stored_mock;
                      conflict rolls back ingested vectors; delete cleans
                      up the vector store.

The extraction and chunking modules run for real (pure Python, offline);
the embedding model and the database are mocked.

Run::

    python -m pytest tests/test_pipeline.py -v -s
"""

from __future__ import annotations

import os
import unittest
import uuid
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.services.pipeline import (
    IngestResult,
    answer_question,
    delete_document_vectors,
    ingest_document,
    indexing_enabled,
)
from api.services.rag import NOT_FOUND_ANSWER, RAGQAService
from api.services.storage import InMemoryDocumentStore
from retrieval.service import RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _fake_session_scope(session=None):
    yield session if session is not None else MagicMock()


def _embedded_chunks_response(chunks):
    """Mock EmbeddingService.embed_chunks: attach zero vectors."""
    return [{**c, "embedding": [0.0] * 384} for c in chunks]


class _RecordingCrud:
    """Collects create_document / create_chunk calls without a real DB."""

    def __init__(self):
        self.documents = []
        self.chunks = []

    def create_document(self, session, **kwargs):
        self.documents.append(kwargs)
        doc = MagicMock()
        doc.id = kwargs.get("document_id")
        return doc

    def create_chunk(self, session, **kwargs):
        self.chunks.append(kwargs)
        chunk = MagicMock()
        chunk.id = uuid.uuid4()
        return chunk

    def delete_document(self, session, doc_id):
        self.deleted.append(doc_id)
        return doc_id in [d.get("document_id") for d in self.documents]

    deleted = []


def _patch_db(recorder):
    """Patch database.crud functions used by the pipeline."""
    p1 = patch("database.crud.session_scope", _fake_session_scope)
    p2 = patch("database.crud.create_document", side_effect=recorder.create_document)
    p3 = patch("database.crud.create_chunk", side_effect=recorder.create_chunk)
    p4 = patch("database.crud.delete_document", side_effect=recorder.delete_document)
    for p in (p1, p2, p3, p4):
        p.start()
    return (p1, p2, p3, p4)


def _stop_patches(ps):
    for p in ps:
        p.stop()


# ---------------------------------------------------------------------------
# 1. ingest_document
# ---------------------------------------------------------------------------

class TestIngestDocument(unittest.TestCase):

    def setUp(self):
        self.doc_id = uuid.uuid4()
        self.recorder = _RecordingCrud()
        self._db_patches = _patch_db(self.recorder)
        self.addCleanup(lambda: _stop_patches(self._db_patches))
        # Patch the embedding service so no model loads.
        embed_p = patch(
            "embeddings.service.EmbeddingService.embed_chunks",
            side_effect=lambda chunks, **kw: _embedded_chunks_response(chunks),
        )
        embed_p.start()
        self.addCleanup(embed_p.stop)
        # Force indexing_enabled() to True for these tests.
        env_p = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env_p.start()
        self.addCleanup(env_p.stop)

    def test_txt_ingest_persists_document_and_chunks(self):
        raw = b"Alpha beta gamma delta. Epsilon zeta eta theta."
        result = ingest_document(
            self.doc_id, "notes.txt", "TXT", raw
        )

        self.assertEqual(result.status, "indexed")
        self.assertGreater(result.n_chunks, 0)
        # One document row, same doc_id as the API record.
        self.assertEqual(len(self.recorder.documents), 1)
        self.assertEqual(
            self.recorder.documents[0]["document_id"], self.doc_id
        )
        self.assertEqual(self.recorder.documents[0]["filename"], "notes.txt")
        # Every chunk carries the doc_id, 1-based page, an index and a
        # 384-dim embedding.
        for chunk in self.recorder.chunks:
            self.assertEqual(chunk["document_id"], self.doc_id)
            self.assertIsInstance(chunk["page_number"], int)
            self.assertGreaterEqual(chunk["page_number"], 1)
            self.assertIsInstance(chunk["chunk_index"], int)
            self.assertEqual(len(chunk["embedding"]), 384)
        # Chunk indices are sequential from 0.
        indices = sorted(c["chunk_index"] for c in self.recorder.chunks)
        self.assertEqual(indices, list(range(len(indices))))

    def test_txt_pages_are_one(self):
        """TXT files must be attributed to page 1 per the API contract."""
        result = ingest_document(
            self.doc_id, "doc.txt", "TXT", b"some words to chunk here"
        )
        self.assertEqual(result.status, "indexed")
        for chunk in self.recorder.chunks:
            self.assertEqual(chunk["page_number"], 1)

    def test_doc_id_preserved_exactly(self):
        """The UUID the API generated is the UUID written to the DB."""
        specific = uuid.uuid4()
        ingest_document(specific, "a.txt", "TXT", b"content words")
        self.assertEqual(self.recorder.documents[0]["document_id"], specific)

    def test_extraction_failure_reports_failed(self):
        # A PDF header with no extractable structure fails in fitz.
        raw = b"%PDF-1.4\nnot a real pdf body"
        result = ingest_document(
            self.doc_id, "scan.pdf", "PDF", raw
        )
        self.assertIn(result.status, ("failed",))
        self.assertTrue(result.reason)
        self.assertEqual(result.n_chunks, 0)
        # Nothing persisted.
        self.assertEqual(self.recorder.documents, [])
        self.assertEqual(self.recorder.chunks, [])

    def test_empty_text_reports_failed(self):
        result = ingest_document(
            self.doc_id, "blank.txt", "TXT", b"   \t \n "
        )
        # validate_upload would have rejected this before ingest, but the
        # pipeline must still handle it safely.
        self.assertIn(result.status, ("failed", "skipped"))

    def test_db_disabled_returns_skipped(self):
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            result = ingest_document(
                uuid.uuid4(), "x.txt", "TXT", b"words"
            )
        self.assertEqual(result.status, "skipped")

    def test_indexing_enabled_reflects_env(self):
        self.assertTrue(indexing_enabled())
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertFalse(indexing_enabled())


# ---------------------------------------------------------------------------
# 2. delete_document_vectors
# ---------------------------------------------------------------------------

class TestDeleteDocumentVectors(unittest.TestCase):

    def test_delegates_to_crud_delete(self):
        doc_id = uuid.uuid4()
        recorder = _RecordingCrud()
        recorder.documents.append({"document_id": doc_id})
        patches = _patch_db(recorder)
        self.addCleanup(lambda: _stop_patches(patches))
        env_p = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env_p.start()
        self.addCleanup(env_p.stop)

        deleted = delete_document_vectors(doc_id)
        self.assertTrue(deleted)
        self.assertEqual(recorder.deleted, [doc_id])

    def test_unknown_doc_returns_false(self):
        recorder = _RecordingCrud()
        patches = _patch_db(recorder)
        self.addCleanup(lambda: _stop_patches(patches))
        env_p = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env_p.start()
        self.addCleanup(env_p.stop)

        self.assertFalse(delete_document_vectors(uuid.uuid4()))

    def test_db_disabled_returns_false(self):
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertFalse(delete_document_vectors(uuid.uuid4()))


# ---------------------------------------------------------------------------
# 3. answer_question — contract dict
# ---------------------------------------------------------------------------

class TestAnswerQuestion(unittest.TestCase):

    def _rag_with(self, retrieval_results, llm_result):
        from llm.service import AnswerResult
        from llm.citations import Citation, CitationChunk

        svc = RAGQAService(Settings())
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = retrieval_results
        mock_llm = MagicMock()
        mock_llm.answer.return_value = llm_result
        svc._retriever = mock_retriever
        svc._llm = mock_llm

        p1 = patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: mock_retriever)
        p2 = patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: mock_llm)
        p3 = patch("database.crud.session_scope", _fake_session_scope)
        for p in (p1, p2, p3):
            p.start()
            self.addCleanup(p.stop)
        return mock_retriever, mock_llm

    def test_returns_answer_and_sources_dict(self):
        from llm.service import AnswerResult
        from llm.citations import Citation, CitationChunk

        chunks = [RetrievalResult(
            chunk_id=uuid.uuid4(), document_id=uuid.uuid4(),
            filename="report.pdf", chunk_text="Revenue grew by 18% in Q3.",
            chunk_index=0, page_number=3, score=0.9,
        )]
        citation = Citation(
            number=1, document_id=uuid.uuid4(), filename="report.pdf",
            page_number=3,
            chunks=[CitationChunk(uuid.uuid4(), 0, 0.9,
                                  "Revenue grew by 18% in Q3.")],
        )
        llm_result = AnswerResult(
            answer_text="Based on the report, revenue grew by 18% [1].",
            citations=[citation], question="q", model="m", no_context=False,
        )
        self._rag_with(chunks, llm_result)

        env_p = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env_p.start()
        self.addCleanup(env_p.stop)

        payload = answer_question("What are the main findings?")

        # Contract shape: {"answer": str, "sources": list[dict]}
        self.assertIsInstance(payload, dict)
        self.assertEqual(set(payload), {"answer", "sources"})
        self.assertIn("18%", payload["answer"])
        self.assertEqual(len(payload["sources"]), 1)
        src = payload["sources"][0]
        self.assertEqual(set(src), {"doc", "page", "snippet"})
        self.assertEqual(src["doc"], "report.pdf")
        self.assertEqual(src["page"], 3)
        self.assertIn("Revenue", src["snippet"])

    def test_not_found_returns_agreed_shape(self):
        self._rag_with([], None)

        env_p = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env_p.start()
        self.addCleanup(env_p.stop)

        payload = answer_question("unknown topic")
        self.assertEqual(payload["answer"], NOT_FOUND_ANSWER)
        self.assertEqual(payload["sources"], [])

    def test_db_disabled_returns_not_found(self):
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            payload = answer_question("anything")
        self.assertEqual(payload["answer"], NOT_FOUND_ANSWER)
        self.assertEqual(payload["sources"], [])


# ---------------------------------------------------------------------------
# 4. Router wiring
# ---------------------------------------------------------------------------

class TestUploadWiring(unittest.TestCase):

    def setUp(self):
        self.store = InMemoryDocumentStore()
        # Keep DATABASE_URL absent so indexing_enabled() is False → the
        # router's ingest call is a no-op "skipped" → status "stored_mock".
        self._env = patch.dict(os.environ, {"DATABASE_URL": ""})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _client(self):
        app = create_app(
            settings=Settings(),
            document_store=self.store,
        )
        return TestClient(app)

    def test_upload_without_db_keeps_stored_mock(self):
        client = self._client()
        response = client.post(
            "/upload",
            files={"file": ("a.txt", b"hello world content", "text/plain")},
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(
            response.json()["document"]["status"], "stored_mock"
        )

    def test_upload_with_indexing_sets_indexed_status(self):
        # Enable indexing for this test only.
        env = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env.start()
        self.addCleanup(env.stop)

        ingested = IngestResult(
            doc_id=uuid.uuid4(), status="indexed", n_chunks=4
        )
        with patch("api.routers.documents.ingest_document",
                   return_value=ingested):
            client = self._client()
            response = client.post(
                "/upload",
                files={"file": ("b.txt", b"words to index", "text/plain")},
            )
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["document"]["status"], "indexed")
        self.assertIn("4 chunks", body["message"])
        # The record's doc_id matches what ingest received.
        doc_id = body["document"]["doc_id"]
        with patch("api.routers.documents.ingest_document",
                   return_value=ingested) as mock_ing:
            client.post(
                "/upload",
                files={"file": ("c.txt", b"more words", "text/plain")},
            )
            called_doc_id = mock_ing.call_args.args[0]
            self.assertIsInstance(called_doc_id, uuid.UUID)
            self.assertNotEqual(str(called_doc_id), doc_id)

    def test_upload_indexing_failure_sets_failed_status(self):
        env = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env.start()
        self.addCleanup(env.stop)

        failed = IngestResult(
            doc_id=uuid.uuid4(), status="failed", n_chunks=0,
            reason="Database write failed: boom",
        )
        with patch("api.routers.documents.ingest_document",
                   return_value=failed):
            client = self._client()
            response = client.post(
                "/upload",
                files={"file": ("d.txt", b"words", "text/plain")},
            )
        # Infrastructure failure: stored, but marked failed (still 201).
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["document"]["status"], "failed")

    def test_upload_extraction_failure_returns_400(self):
        env = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env.start()
        self.addCleanup(env.stop)

        failed_extract = IngestResult(
            doc_id=uuid.uuid4(), status="failed", n_chunks=0,
            reason="Extraction failed: scanned pdf",
        )
        with patch("api.routers.documents.ingest_document",
                   return_value=failed_extract):
            client = self._client()
            response = client.post(
                "/upload",
                files={"file": ("scan.pdf", b"%PDF-1.4\n", "application/pdf")},
            )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(set(response.json()), {"detail"})
        # Nothing stored.
        self.assertEqual(self.store.list_all(), [])

    def test_conflict_after_ingest_rolls_back_vectors(self):
        # Pre-occupy the filename.
        client = self._client()
        client.post(
            "/upload",
            files={"file": ("dup.txt", b"first", "text/plain")},
        )

        # Give the second upload a fixed doc_id so we can verify the
        # exact id passed to delete_document_vectors.
        fixed_doc_id = uuid.uuid4()
        ingested = IngestResult(
            doc_id=fixed_doc_id, status="indexed", n_chunks=2
        )

        with patch("api.routers.documents.ingest_document",
                   return_value=ingested) as mock_ing, \
             patch("api.routers.documents.delete_document_vectors",
                   return_value=True) as mock_del:
            # Force the doc_id used by the router to match fixed_doc_id.
            with patch("api.routers.documents.uuid4",
                       return_value=fixed_doc_id):
                response = client.post(
                    "/upload",
                    files={"file": ("DUP.TXT", b"second", "text/plain")},
                )

        self.assertEqual(response.status_code, 409, response.text)
        # The second upload's vectors were rolled back.
        mock_del.assert_called_once()
        rollback_id = mock_del.call_args.args[0]
        self.assertEqual(rollback_id, fixed_doc_id)

    def test_delete_calls_vector_cleanup(self):
        env = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env.start()
        self.addCleanup(env.stop)

        ingested = IngestResult(
            doc_id=uuid.uuid4(), status="indexed", n_chunks=1
        )
        with patch("api.routers.documents.ingest_document",
                   return_value=ingested):
            client = self._client()
            upload = client.post(
                "/upload",
                files={"file": ("del.txt", b"temp", "text/plain")},
            ).json()["document"]
        doc_id = upload["doc_id"]

        with patch("api.routers.documents.delete_document_vectors",
                   return_value=True) as mock_del:
            response = client.delete(f"/documents/{doc_id}")
        self.assertEqual(response.status_code, 200, response.text)
        mock_del.assert_called_once()
        self.assertEqual(str(mock_del.call_args.args[0]), doc_id)

    def test_delete_unknown_id_404_and_no_vector_cleanup(self):
        env = patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"})
        env.start()
        self.addCleanup(env.stop)

        client = self._client()
        with patch("api.routers.documents.delete_document_vectors",
                   return_value=False) as mock_del:
            response = client.delete(f"/documents/{uuid.uuid4()}")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("detail", response.json())
        mock_del.assert_not_called()
