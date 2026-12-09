"""
Tests for Day 5 "Not found in documents" handling.

Covers
------
1. RetrievalService min_score filtering (retrieval/service.py)
2. RAGQAService not-found / happy path (api/services/rag.py)
3. API-level /ask not-found response shape
4. Citation mapping (page numbers from DB, never from the LLM)

No test loads the real embedding model or calls the real Groq API.
Run::

    python -m pytest tests/test_rag.py -v -s
"""

from __future__ import annotations

import unittest
import uuid
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.schemas import AskResponse, SourceItem
from api.services.rag import NOT_FOUND_ANSWER, RAGQAService
from api.services.storage import InMemoryDocumentStore
from llm.citations import Citation, CitationChunk
from llm.service import AnswerResult
from retrieval.service import RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rr(filename="doc.pdf", page=1, score=0.85, text="relevant text",
        chunk_index=0, document_id=None):
    return RetrievalResult(
        chunk_id=uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        filename=filename,
        chunk_text=text,
        chunk_index=chunk_index,
        page_number=page,
        score=score,
    )


def _make_citation(filename="report.pdf", page=3, n_chunks=1, best=0.9):
    chunks = [
        CitationChunk(uuid.uuid4(), i, best - i * 0.05, f"chunk {i} text")
        for i in range(n_chunks)
    ]
    return Citation(
        number=1,
        document_id=uuid.uuid4(),
        filename=filename,
        page_number=page,
        chunks=chunks,
    )


@contextmanager
def _fake_session_scope(session=None):
    """Stand-in for database.crud.session_scope (no real DB)."""
    yield session if session is not None else MagicMock()


def _make_rag_service(retrieval_results, llm_result=None, settings=None,
                      retrieval_exc=None, llm_exc=None):
    """Build a RAGQAService with mocked retriever and LLM."""
    settings = settings or Settings()
    svc = RAGQAService(settings)

    mock_retriever = MagicMock()
    if retrieval_exc is not None:
        mock_retriever.retrieve.side_effect = retrieval_exc
    else:
        mock_retriever.retrieve.return_value = retrieval_results

    mock_llm = MagicMock()
    if llm_exc is not None:
        mock_llm.answer.side_effect = llm_exc
    else:
        mock_llm.answer.return_value = llm_result

    # Bypass lazy init with the mocks.
    svc._retriever = mock_retriever
    svc._llm = mock_llm

    # Patch session_scope inside the answer() method's local import.
    return svc, mock_retriever, mock_llm


# ---------------------------------------------------------------------------
# 1. RetrievalService min_score filtering
# ---------------------------------------------------------------------------

class TestRetrievalMinScore(unittest.TestCase):

    def setUp(self):
        from retrieval.service import RetrievalService
        self.svc = RetrievalService(default_top_k=5)
        # Mock embedder so the model never loads.
        self.svc._embedder = MagicMock()
        self.svc._embedder.embed_one.return_value = [0.0] * 384

    def _patch_hits(self, results_or_raw_hits):
        """
        Mock search_similar_chunks to return (chunk_mock, score) pairs.

        ``retrieve()`` builds RetrievalResult objects from the raw ORM chunk
        returned by search_similar_chunks, so we give it MagicMocks that
        look like Chunk ORM objects.  The min_score filter runs on the score
        from these tuples, then the enrichment loop accesses chunk.id,
        chunk.document_id, etc.
        """
        def _to_orm_pair(item):
            # item may be (RetrievalResult, score) or an already-valid
            # (orm_like_mock, score) tuple.
            candidate = item[0] if isinstance(item, tuple) else item
            if isinstance(candidate, RetrievalResult):
                rr = candidate
                score = item[1] if isinstance(item, tuple) else rr.score
                chunk_mock = MagicMock()
                chunk_mock.id = rr.chunk_id
                chunk_mock.document_id = rr.document_id
                chunk_mock.text = rr.chunk_text
                chunk_mock.chunk_index = rr.chunk_index
                chunk_mock.page_number = rr.page_number
                return (chunk_mock, score)
            return item

        raw = [_to_orm_pair(x) for x in results_or_raw_hits]

        # Also mock get_document so the enrichment step gets a document.
        def fake_get_doc(session, doc_id):
            d = MagicMock()
            d.filename = "doc.pdf"
            d.doc_metadata = {}
            return d

        p1 = patch("retrieval.service.search_similar_chunks", return_value=raw)
        p2 = patch("retrieval.service.get_document", side_effect=fake_get_doc)
        p1.start(); p2.start()
        self.addCleanup(p1.stop); self.addCleanup(p2.stop)
        # Callers use ``with self._patch_hits(...)``; patches are already
        # active, so yield a no-op context.
        from contextlib import nullcontext
        return nullcontext()

    def test_low_score_chunks_filtered_out(self):
        hits = [(_rr(), 0.9), (_rr(), 0.10), (_rr(), 0.20)]
        with self._patch_hits(hits):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.30)
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0].score, 0.9)

    def test_all_below_threshold_returns_empty(self):
        hits = [(_rr(), 0.05), (_rr(), 0.10)]
        with self._patch_hits(hits):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.30)
        self.assertEqual(results, [])

    def test_threshold_zero_keeps_everything(self):
        hits = [(_rr(), 0.01), (_rr(), 0.9)]
        with self._patch_hits(hits):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.0)
        self.assertEqual(len(results), 2)

    def test_boundary_score_inclusive(self):
        hits = [(_rr(), 0.30)]
        with self._patch_hits(hits):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.30)
        self.assertEqual(len(results), 1)

    def test_invalid_min_score_raises(self):
        for bad in (-0.1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.svc.retrieve("q", MagicMock(), min_score=bad)

    def test_empty_hits_returns_empty(self):
        with self._patch_hits([]):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.30)
        self.assertEqual(results, [])

    def test_order_preserved_after_filter(self):
        hits = [(_rr(), 0.95), (_rr(), 0.05), (_rr(), 0.85)]
        with self._patch_hits(hits):
            results = self.svc.retrieve("q", MagicMock(), min_score=0.30)
        scores = [r.score for r in results]
        self.assertEqual(scores, [0.95, 0.85])


# ---------------------------------------------------------------------------
# 2. RAGQAService — not-found paths
# ---------------------------------------------------------------------------

class TestRAGQANotFound(unittest.TestCase):

    def _service(self, results):
        svc, retriever, llm = _make_rag_service(results)
        # Patch the session scope used inside answer().
        patcher = patch("database.crud.session_scope", _fake_session_scope)
        patcher.start()
        self.addCleanup(patcher.stop)
        return svc, retriever, llm

    def test_no_relevant_chunks_returns_not_found(self):
        svc, retriever, llm = self._service([])
        with patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever), \
             patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm):
            response = svc.answer("What is quantum computing?")
        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        self.assertEqual(response.sources, [])
        # The LLM must NEVER be called when no relevant chunks exist.
        llm.answer.assert_not_called()

    def test_empty_question_returns_not_found(self):
        svc, retriever, llm = self._service([_rr()])
        with patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever), \
             patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm):
            response = svc.answer("   ")
        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        retriever.retrieve.assert_not_called()
        llm.answer.assert_not_called()

    def test_not_found_answer_mentions_documents(self):
        svc, *_ = self._service([])
        self.assertIn("not", NOT_FOUND_ANSWER.lower())
        self.assertIn("documents", NOT_FOUND_ANSWER.lower())

    def test_min_score_passed_to_retriever(self):
        svc, retriever, llm = self._service([])
        with patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever), \
             patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm):
            svc.answer("question")
        kwargs = retriever.retrieve.call_args.kwargs
        self.assertEqual(kwargs.get("min_score"), Settings().RETRIEVAL_MIN_SCORE)
        self.assertEqual(kwargs.get("top_k"), Settings().RETRIEVAL_TOP_K)


# ---------------------------------------------------------------------------
# 3. RAGQAService — happy path (relevant chunks exist)
# ---------------------------------------------------------------------------

class TestRAGQAHappyPath(unittest.TestCase):

    def _run(self, results, llm_result, question="What is backpropagation?"):
        svc, retriever, llm = _make_rag_service(results, llm_result)
        patcher = patch("database.crud.session_scope", _fake_session_scope)
        patcher.start()
        self.addCleanup(patcher.stop)
        with patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever), \
             patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm):
            return svc.answer(question), retriever, llm

    def test_relevant_chunks_produce_answer(self):
        chunks = [_rr(score=0.9), _rr(score=0.7)]
        llm_result = AnswerResult(
            answer_text="Backpropagation computes gradients layer by layer.",
            citations=[_make_citation("ml.pdf", page=4)],
            question="q", model="openai/gpt-oss-120b", no_context=False,
        )
        response, retriever, llm = self._run(chunks, llm_result)
        self.assertNotEqual(response.answer, NOT_FOUND_ANSWER)
        llm.answer.assert_called_once()

    def test_sources_mapped_from_citations(self):
        chunks = [_rr(filename="report.pdf", page=3)]
        citation = _make_citation("report.pdf", page=3)
        llm_result = AnswerResult(
            answer_text="An answer.",
            citations=[citation],
            question="q", model="m", no_context=False,
        )
        response, _, _ = self._run(chunks, llm_result)
        self.assertEqual(len(response.sources), 1)
        src = response.sources[0]
        self.assertEqual(src.doc, "report.pdf")
        self.assertEqual(src.page, 3)
        self.assertTrue(src.snippet)

    def test_page_number_comes_from_db_not_llm(self):
        """LLM text mentions page 99; the citation (DB) says 5."""
        chunks = [_rr(filename="real.pdf", page=5)]
        citation = _make_citation("real.pdf", page=5)
        llm_result = AnswerResult(
            answer_text="See the diagram on page 99 for details.",
            citations=[citation],
            question="q", model="m", no_context=False,
        )
        response, _, _ = self._run(chunks, llm_result)
        self.assertEqual(response.sources[0].page, 5)

    def test_citation_without_page_is_skipped_not_invented(self):
        chunks = [_rr(page=None)]
        citation = _make_citation("no_page.pdf", page=None)
        llm_result = AnswerResult(
            answer_text="An answer without page info.",
            citations=[citation],
            question="q", model="m", no_context=False,
        )
        response, _, _ = self._run(chunks, llm_result)
        # Citation dropped rather than fabricating page=1.
        self.assertEqual(response.sources, [])

    def test_empty_llm_answer_returns_not_found(self):
        chunks = [_rr(score=0.9)]
        llm_result = AnswerResult(
            answer_text="   ",
            citations=[_make_citation()],
            question="q", model="m", no_context=False,
        )
        response, _, _ = self._run(chunks, llm_result)
        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        self.assertEqual(response.sources, [])

    def test_multiple_citations_preserve_order(self):
        chunks = [_rr("a.pdf", 1, 0.9), _rr("b.pdf", 2, 0.8)]
        c1 = _make_citation("a.pdf", page=1)
        c1.number = 1
        c2 = _make_citation("b.pdf", page=2)
        c2.number = 2
        llm_result = AnswerResult(
            answer_text="Answer [1] [2].",
            citations=[c1, c2],
            question="q", model="m", no_context=False,
        )
        response, _, _ = self._run(chunks, llm_result)
        self.assertEqual(
            [s.doc for s in response.sources], ["a.pdf", "b.pdf"]
        )

    def test_retriever_receives_stripped_question(self):
        chunks = [_rr()]
        llm_result = AnswerResult(
            answer_text="A.", citations=[_make_citation()],
            question="q", model="m", no_context=False,
        )
        _, retriever, _ = self._run(chunks, llm_result, question="  real q  ")
        self.assertEqual(retriever.retrieve.call_args.args[0], "real q")


# ---------------------------------------------------------------------------
# 4. RAGQAService — configuration
# ---------------------------------------------------------------------------

class TestRAGConfiguration(unittest.TestCase):

    def test_default_min_score_is_030(self):
        self.assertAlmostEqual(Settings().RETRIEVAL_MIN_SCORE, 0.30)

    def test_default_top_k_is_5(self):
        self.assertEqual(Settings().RETRIEVAL_TOP_K, 5)

    def test_min_score_env_override(self):
        s = Settings(RETRIEVAL_MIN_SCORE=0.45)
        self.assertAlmostEqual(s.RETRIEVAL_MIN_SCORE, 0.45)

    def test_top_k_env_override(self):
        s = Settings(RETRIEVAL_TOP_K=8)
        self.assertEqual(s.RETRIEVAL_TOP_K, 8)

    def test_min_score_bounds_validated(self):
        with self.assertRaises(Exception):
            Settings(RETRIEVAL_MIN_SCORE=1.5)

    def test_qa_mode_default_auto(self):
        self.assertEqual(Settings().QA_MODE, "auto")

    def test_qa_mode_invalid_rejected_by_service_selector(self):
        from api.main import _select_qa_service
        with self.assertRaises(ValueError):
            _select_qa_service(Settings(QA_MODE="bogus"))


# ---------------------------------------------------------------------------
# 5. API-level /ask with the RAG service
# ---------------------------------------------------------------------------

class TestAskEndpointRAG(unittest.TestCase):

    def _client(self, svc):
        app = create_app(
            settings=Settings(),
            document_store=InMemoryDocumentStore(),
            qa_service=svc,
        )
        return TestClient(app)

    def _patched_rag(self, results, llm_result=None):
        svc, retriever, llm = _make_rag_service(results, llm_result)
        orig_get_retriever = RAGQAService._get_retriever
        orig_get_llm = RAGQAService._get_llm
        p1 = patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever)
        p2 = patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm)
        p3 = patch("database.crud.session_scope", _fake_session_scope)
        p1.start(); p2.start(); p3.start()
        self.addCleanup(p1.stop); self.addCleanup(p2.stop); self.addCleanup(p3.stop)
        return svc, llm

    def test_not_found_response_over_http(self):
        svc, llm = self._patched_rag([])
        client = self._client(svc)
        response = client.post("/ask", json={"question": "irrelevant thing"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["answer"], NOT_FOUND_ANSWER)
        self.assertEqual(body["sources"], [])
        llm.answer.assert_not_called()

    def test_answer_with_sources_over_http(self):
        chunks = [_rr("guide.pdf", page=2)]
        llm_result = AnswerResult(
            answer_text="The guide explains it on the cited page.",
            citations=[_make_citation("guide.pdf", page=2)],
            question="q", model="m", no_context=False,
        )
        svc, llm = self._patched_rag(chunks, llm_result)
        client = self._client(svc)
        response = client.post("/ask", json={"question": "explain the process"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertNotEqual(body["answer"], NOT_FOUND_ANSWER)
        self.assertEqual(len(body["sources"]), 1)
        self.assertEqual(body["sources"][0]["doc"], "guide.pdf")
        self.assertEqual(body["sources"][0]["page"], 2)
        llm.answer.assert_called_once()

    def test_response_shape_matches_contract(self):
        """Not-found responses must keep the exact AskResponse structure."""
        svc, _ = self._patched_rag([])
        client = self._client(svc)
        response = client.post("/ask", json={"question": "anything"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"answer", "sources"})
        # The OpenAPI schema is unchanged.
        spec = client.get("/openapi.json").json()
        ask = spec["paths"]["/ask"]["post"]["responses"]["200"]["content"]
        self.assertIn("application/json", ask)

    def test_empty_question_rejected_by_schema(self):
        svc, _ = self._patched_rag([])
        client = self._client(svc)
        response = client.post("/ask", json={"question": "  "})
        self.assertEqual(response.status_code, 422)

# ---------------------------------------------------------------------------
# 6. End-to-end: real RetrievalService threshold inside RAGQAService
#    (the retriever is REAL — only search_similar_chunks and the embedder
#     are mocked — so the "irrelevant chunks" path is genuinely exercised)
# ---------------------------------------------------------------------------

class TestNotFoundEndToEnd(unittest.TestCase):
    """
    The full chain: search returns chunks → RetrievalService filters by
    min_score → RAGQAService decides not-found → LLM never called.

    Unlike TestRAGQANotFound (where the retriever's output was pre-mocked
    as []), here the REAL RetrievalService runs with the real threshold so
    the filtering itself is under test.
    """

    def _real_retriever(self, hits):
        """Build a genuine RetrievalService with mocked embedder + search."""
        from retrieval.service import RetrievalService
        svc = RetrievalService(default_top_k=5)
        svc._embedder = MagicMock()
        svc._embedder.embed_one.return_value = [0.0] * 384

        def fake_get_doc(session, doc_id):
            d = MagicMock()
            d.filename = "doc.pdf"
            d.doc_metadata = {}
            return d

        p1 = patch("retrieval.service.search_similar_chunks", return_value=hits)
        p2 = patch("retrieval.service.get_document", side_effect=fake_get_doc)
        p1.start(); p2.start()
        self.addCleanup(p1.stop); self.addCleanup(p2.stop)
        return svc

    def _orm_chunk(self, rr, score):
        m = MagicMock()
        m.id = rr.chunk_id
        m.document_id = rr.document_id
        m.text = rr.chunk_text
        m.chunk_index = rr.chunk_index
        m.page_number = rr.page_number
        return (m, score)

    def _rag_with(self, retriever, llm_result=None):
        """RAGQAService with a REAL retriever and a mocked LLM."""
        svc = RAGQAService(Settings())
        svc._retriever = retriever
        mock_llm = MagicMock()
        if llm_result is not None:
            mock_llm.answer.return_value = llm_result
        svc._llm = mock_llm
        p = patch("database.crud.session_scope", _fake_session_scope)
        p.start()
        self.addCleanup(p.stop)
        return svc, mock_llm

    # -- Case 3: retrieved chunks are genuinely irrelevant --

    def test_irrelevant_chunks_lead_to_not_found_and_no_llm_call(self):
        """All search hits score below 0.30 → not-found, LLM untouched."""
        hits = [
            self._orm_chunk(_rr(text="irrelevant a"), 0.08),
            self._orm_chunk(_rr(text="irrelevant b"), 0.18),
            self._orm_chunk(_rr(text="irrelevant c"), 0.24),
        ]
        retriever = self._real_retriever(hits)
        svc, llm = self._rag_with(retriever)
        response = svc.answer("What is the fiscal year?")

        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        self.assertEqual(response.sources, [])
        llm.answer.assert_not_called()

    def test_mixed_relevance_passes_only_relevant_chunks_to_llm(self):
        """
        One relevant (0.9) + two irrelevant (0.1, 0.2) hits: the LLM
        receives ONLY the relevant chunk, and the answer is generated.
        """
        relevant = _rr(text="The fiscal year runs April to March.", score=0.9)
        hits = [
            self._orm_chunk(relevant, 0.90),
            self._orm_chunk(_rr(text="irrelevant b"), 0.10),
            self._orm_chunk(_rr(text="irrelevant c"), 0.20),
        ]
        retriever = self._real_retriever(hits)
        llm_result = AnswerResult(
            answer_text="The fiscal year runs April to March.",
            citations=[_make_citation("doc.pdf", page=1)],
            question="q", model="m", no_context=False,
        )
        svc, llm = self._rag_with(retriever, llm_result)
        response = svc.answer("When does the fiscal year end?")

        self.assertNotEqual(response.answer, NOT_FOUND_ANSWER)
        llm.answer.assert_called_once()
        chunks_passed = llm.answer.call_args.args[1]
        self.assertEqual(len(chunks_passed), 1)
        self.assertAlmostEqual(chunks_passed[0].score, 0.90)
        self.assertIn("fiscal year", chunks_passed[0].chunk_text)

    # -- Case 4: a CONFIGURED threshold override is respected --

    def test_configured_higher_threshold_filters_marginal_chunks(self):
        """
        With RETRIEVAL_MIN_SCORE=0.45 a 0.35 chunk (normally relevant)
        becomes irrelevant → not-found.
        """
        hits = [self._orm_chunk(_rr(text="marginal match"), 0.35)]
        from api.config import Settings as APISettings
        high = APISettings(RETRIEVAL_MIN_SCORE=0.45)
        svc = RAGQAService(high)
        svc._retriever = self._real_retriever(hits)
        mock_llm = MagicMock()
        svc._llm = mock_llm
        with patch("database.crud.session_scope", _fake_session_scope):
            response = svc.answer("question")

        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        mock_llm.answer.assert_not_called()

    def test_configured_lower_threshold_admits_marginal_chunks(self):
        """
        With RETRIEVAL_MIN_SCORE=0.15 the same 0.35 chunk counts as
        relevant → the LLM is called.
        """
        hits = [self._orm_chunk(_rr(text="marginal match"), 0.35)]
        llm_result = AnswerResult(
            answer_text="An answer from a marginal chunk.",
            citations=[_make_citation("doc.pdf", page=1)],
            question="q", model="m", no_context=False,
        )
        from api.config import Settings as APISettings
        svc = RAGQAService(APISettings(RETRIEVAL_MIN_SCORE=0.15))
        svc._retriever = self._real_retriever(hits)
        mock_llm = MagicMock()
        mock_llm.answer.return_value = llm_result
        svc._llm = mock_llm
        with patch("database.crud.session_scope", _fake_session_scope):
            response = svc.answer("question")

        self.assertNotEqual(response.answer, NOT_FOUND_ANSWER)
        mock_llm.answer.assert_called_once()

    # -- Case 2 variant: search returns nothing at all --

    def test_empty_search_results_end_to_end(self):
        retriever = self._real_retriever([])
        svc, llm = self._rag_with(retriever)
        response = svc.answer("anything")
        self.assertEqual(response.answer, NOT_FOUND_ANSWER)
        self.assertEqual(response.sources, [])
        llm.answer.assert_not_called()


# ---------------------------------------------------------------------------
# 7. LLM integrity — unsupported information cannot leak into citations
# ---------------------------------------------------------------------------

class TestLLMIntegrity(unittest.TestCase):
    """
    Case 8: the LLM may generate the answer prose, but every source in the
    response must correspond to a real, database-backed citation.  Anything
    the LLM merely *mentions* in its text must never become a source.
    """

    def _run(self, chunks, citations, answer_text):
        llm_result = AnswerResult(
            answer_text=answer_text,
            citations=citations,
            question="q", model="m", no_context=False,
        )
        svc, retriever, llm = _make_rag_service(chunks, llm_result)
        p = patch("database.crud.session_scope", _fake_session_scope)
        p.start()
        self.addCleanup(p.stop)
        with patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever), \
             patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm):
            return svc.answer("question")

    def test_llm_mentioned_document_never_becomes_a_source(self):
        """The LLM text cites 'mystery.pdf page 42'; only the real
        citation's document may appear in sources."""
        chunks = [_rr(filename="real.pdf", page=7, score=0.88)]
        citations = [_make_citation("real.pdf", page=7)]
        response = self._run(
            chunks, citations,
            answer_text="As shown in mystery.pdf page 42, the answer is 42.",
        )
        docs = [s.doc for s in response.sources]
        self.assertEqual(docs, ["real.pdf"])
        self.assertNotIn("mystery.pdf", docs)
        self.assertEqual(response.sources[0].page, 7)

    def test_sources_correspond_one_to_one_with_citations(self):
        """No source may exist without a matching citation."""
        chunks = [_rr("a.pdf", 1), _rr("b.pdf", 2), _rr("c.pdf", 3)]
        citations = [
            _make_citation("a.pdf", page=1),
            _make_citation("b.pdf", page=2),
        ]   # NOTE: only two citations — c.pdf has no backing
        response = self._run(chunks, citations, answer_text="Answer [1] [2].")
        self.assertEqual(len(response.sources), 2)
        self.assertEqual({s.doc for s in response.sources}, {"a.pdf", "b.pdf"})

    def test_retrieved_chunks_without_citation_do_not_appear(self):
        """A retrieved chunk the LLM did not ground its answer in is not
        listed as a source."""
        chunks = [
            _rr("grounded.pdf", 1, 0.9),
            _rr("ungrounded.pdf", 4, 0.5),   # retrieved but not cited
        ]
        citations = [_make_citation("grounded.pdf", page=1)]
        response = self._run(chunks, citations, answer_text="Grounded answer.")
        docs = [s.doc for s in response.sources]
        self.assertEqual(docs, ["grounded.pdf"])
        self.assertNotIn("ungrounded.pdf", docs)

    def test_no_citations_means_no_sources(self):
        """LLM answers but produces no citations → no fabricated sources."""
        chunks = [_rr("a.pdf", 1)]
        response = self._run(chunks, citations=[], answer_text="An answer.")
        self.assertEqual(response.sources, [])

    def test_pages_match_citation_records_exactly(self):
        """Each source's page equals the citation's DB page, not any page
        the answer text mentions."""
        chunks = [_rr("doc.pdf", 3), _rr("doc.pdf", 9)]
        citations = [
            _make_citation("doc.pdf", page=3),
            _make_citation("doc.pdf", page=9),
        ]
        response = self._run(
            chunks, citations,
            answer_text="See pages 100 and 200 for details [1] [2].",
        )
        self.assertEqual([s.page for s in response.sources], [3, 9])

    def test_snippet_derived_from_chunk_text(self):
        """Source snippets come from the citation's chunk content."""
        chunks = [_rr("doc.pdf", 2, 0.9, text="The capital of France is Paris.")]
        citation = Citation(
            number=1,
            document_id=uuid.uuid4(),
            filename="doc.pdf",
            page_number=2,
            chunks=[CitationChunk(
                chunk_id=uuid.uuid4(),
                chunk_index=0,
                score=0.9,
                snippet="The capital of France is Paris.",
            )],
        )
        response = self._run(
            chunks, [citation], answer_text="The capital is Paris."
        )
        self.assertIn("Paris", response.sources[0].snippet)


# ---------------------------------------------------------------------------
# 8. API schema conformance (Case 6, strengthened)
# ---------------------------------------------------------------------------

class TestNotFoundSchemaConformance(unittest.TestCase):

    def _client_with(self, svc):
        app = create_app(
            settings=Settings(),
            document_store=InMemoryDocumentStore(),
            qa_service=svc,
        )
        return TestClient(app)

    def _not_found_service(self):
        svc, retriever, llm = _make_rag_service([])
        p1 = patch("api.services.rag.RAGQAService._get_retriever",
                   lambda self: retriever)
        p2 = patch("api.services.rag.RAGQAService._get_llm",
                   lambda self: llm)
        p3 = patch("database.crud.session_scope", _fake_session_scope)
        for p in (p1, p2, p3):
            p.start()
            self.addCleanup(p.stop)
        return svc

    def test_not_found_body_validates_against_ask_response_model(self):
        svc = self._not_found_service()
        client = self._client_with(svc)
        response = client.post("/ask", json={"question": "unknown topic"})
        self.assertEqual(response.status_code, 200)
        # The payload must validate against the published schema model.
        model = AskResponse.model_validate(response.json())
        self.assertEqual(model.answer, NOT_FOUND_ANSWER)
        self.assertEqual(model.sources, [])
        self.assertIsInstance(model.sources, list)

    def test_not_found_sources_is_empty_array_not_null(self):
        svc = self._not_found_service()
        client = self._client_with(svc)
        body = client.post("/ask", json={"question": "x"}).json()
        self.assertIn("sources", body)
        self.assertIsNotNone(body["sources"])
        self.assertEqual(body["sources"], [])

    def test_not_found_answer_is_non_empty_string(self):
        svc = self._not_found_service()
        client = self._client_with(svc)
        body = client.post("/ask", json={"question": "x"}).json()
        self.assertIsInstance(body["answer"], str)
        self.assertTrue(body["answer"].strip())

    def test_not_found_openapi_schema_unchanged(self):
        """The 200 response for /ask still references AskResponse."""
        svc = self._not_found_service()
        client = self._client_with(svc)
        spec = client.get("/openapi.json").json()
        schema = spec["paths"]["/ask"]["post"]["responses"]["200"]
        ref = schema["content"]["application/json"]["schema"]
        self.assertEqual(ref.get("$ref"), "#/components/schemas/AskResponse")
