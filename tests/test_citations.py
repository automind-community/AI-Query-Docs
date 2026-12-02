"""
Tests for llm/citations.py — citation generation and source mapping.

Test layers
-----------
1. TestCitationChunk         — dataclass, to_dict().
2. TestCitation              — dataclass, best_score, combined_snippet, to_dict().
3. TestCitationBuilderCore   — empty input, single chunk, deduplication rules,
                               ordering, numbering.
4. TestCitationBuilderMultiDoc   — multiple documents, multiple pages.
5. TestCitationBuilderDedup      — same doc + same page, same doc + diff pages,
                                   diff docs + same page, None page handling.
6. TestCitationBuilderTraceability — chunk IDs survive into citations; no data
                                      is invented.
7. TestToInlineMap           — inline citation map helper.
8. TestAnswerServiceCitationIntegration — AnswerResult.citations is populated
                                          by AnswerService.answer() end-to-end
                                          (Groq client mocked).

CRITICAL RULE verified throughout:
    Page numbers, document IDs and filenames in every Citation come from the
    RetrievalResult fields (i.e. from the database), never from LLM output.

Run::

    python -m pytest tests/test_citations.py -v -s
"""

from __future__ import annotations

import unittest
import uuid
from unittest.mock import MagicMock

from llm.citations import Citation, CitationBuilder, CitationChunk
from llm.service import AnswerResult, AnswerService
from retrieval.service import RetrievalResult
from embeddings.service import EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _rr(
    filename: str = "doc.pdf",
    page_number: int | None = 1,
    chunk_text: str = "Some text.",
    chunk_index: int = 0,
    score: float = 0.90,
    document_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
) -> RetrievalResult:
    """Convenience factory for RetrievalResult test fixtures."""
    return RetrievalResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        filename=filename,
        chunk_text=chunk_text,
        chunk_index=chunk_index,
        page_number=page_number,
        score=score,
    )


def _mock_groq_response(content: str = "Answer.") -> MagicMock:
    r = MagicMock()
    r.choices = [MagicMock()]
    r.choices[0].message.content = content
    return r


def _patched_answer_service(content: str = "Answer.") -> AnswerService:
    svc = AnswerService(model="openai/gpt-oss-120b")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_groq_response(content)
    svc._client = mock_client
    return svc


# ---------------------------------------------------------------------------
# 1. CitationChunk
# ---------------------------------------------------------------------------

class TestCitationChunk(unittest.TestCase):

    def test_construction(self):
        cid = uuid.uuid4()
        c = CitationChunk(chunk_id=cid, chunk_index=2, score=0.88, snippet="hello")
        self.assertEqual(c.chunk_id, cid)
        self.assertEqual(c.chunk_index, 2)
        self.assertAlmostEqual(c.score, 0.88)
        self.assertEqual(c.snippet, "hello")

    def test_frozen(self):
        c = CitationChunk(uuid.uuid4(), 0, 0.5, "text")
        with self.assertRaises((AttributeError, TypeError)):
            c.score = 0.0  # type: ignore[misc]

    def test_to_dict_keys(self):
        c = CitationChunk(uuid.uuid4(), 1, 0.7, "snippet text")
        d = c.to_dict()
        self.assertEqual(set(d.keys()), {"chunk_id", "chunk_index", "score", "snippet"})

    def test_to_dict_chunk_id_is_string(self):
        c = CitationChunk(uuid.uuid4(), 0, 0.5, "text")
        self.assertIsInstance(c.to_dict()["chunk_id"], str)

    def test_chunk_index_none_allowed(self):
        c = CitationChunk(uuid.uuid4(), None, 0.5, "text")
        self.assertIsNone(c.chunk_index)
        self.assertIsNone(c.to_dict()["chunk_index"])


# ---------------------------------------------------------------------------
# 2. Citation
# ---------------------------------------------------------------------------

class TestCitation(unittest.TestCase):

    def _make(self, **kwargs) -> Citation:
        defaults = dict(
            number=1,
            document_id=uuid.uuid4(),
            filename="report.pdf",
            page_number=3,
            chunks=[],
        )
        defaults.update(kwargs)
        return Citation(**defaults)

    def test_construction(self):
        c = self._make()
        self.assertEqual(c.filename, "report.pdf")
        self.assertEqual(c.page_number, 3)

    def test_best_score_no_chunks(self):
        c = self._make(chunks=[])
        self.assertEqual(c.best_score, 0.0)

    def test_best_score_single_chunk(self):
        chunk = CitationChunk(uuid.uuid4(), 0, 0.75, "text")
        c = self._make(chunks=[chunk])
        self.assertAlmostEqual(c.best_score, 0.75)

    def test_best_score_multiple_chunks(self):
        chunks = [
            CitationChunk(uuid.uuid4(), 0, 0.60, "a"),
            CitationChunk(uuid.uuid4(), 1, 0.90, "b"),
            CitationChunk(uuid.uuid4(), 2, 0.75, "c"),
        ]
        c = self._make(chunks=chunks)
        self.assertAlmostEqual(c.best_score, 0.90)

    def test_combined_snippet_single(self):
        chunk = CitationChunk(uuid.uuid4(), 0, 0.8, "hello world")
        c = self._make(chunks=[chunk])
        self.assertEqual(c.combined_snippet, "hello world")

    def test_combined_snippet_multiple_joined(self):
        chunks = [
            CitationChunk(uuid.uuid4(), 0, 0.8, "first part"),
            CitationChunk(uuid.uuid4(), 1, 0.7, "second part"),
        ]
        c = self._make(chunks=chunks)
        self.assertIn("first part", c.combined_snippet)
        self.assertIn("second part", c.combined_snippet)
        self.assertIn("…", c.combined_snippet)

    def test_combined_snippet_empty_chunks(self):
        c = self._make(chunks=[])
        self.assertEqual(c.combined_snippet, "")

    def test_to_dict_keys(self):
        c = self._make()
        d = c.to_dict()
        expected = {"number", "document_id", "filename", "page_number",
                    "best_score", "combined_snippet", "chunks"}
        self.assertEqual(set(d.keys()), expected)

    def test_to_dict_document_id_is_string(self):
        c = self._make()
        self.assertIsInstance(c.to_dict()["document_id"], str)

    def test_page_number_none_allowed(self):
        c = self._make(page_number=None)
        self.assertIsNone(c.page_number)
        self.assertIsNone(c.to_dict()["page_number"])

    def test_to_dict_json_serialisable(self):
        import json
        chunks = [CitationChunk(uuid.uuid4(), 0, 0.8, "text")]
        c = self._make(chunks=chunks)
        json.dumps(c.to_dict())  # must not raise


# ---------------------------------------------------------------------------
# 3. CitationBuilder — core behaviour
# ---------------------------------------------------------------------------

class TestCitationBuilderCore(unittest.TestCase):

    def setUp(self):
        self.builder = CitationBuilder()

    def test_empty_input_returns_empty(self):
        self.assertEqual(self.builder.build([]), [])

    def test_single_chunk_one_citation(self):
        results = self.builder.build([_rr()])
        self.assertEqual(len(results), 1)

    def test_citation_number_starts_at_one(self):
        results = self.builder.build([_rr()])
        self.assertEqual(results[0].number, 1)

    def test_citation_contains_correct_filename(self):
        results = self.builder.build([_rr(filename="thesis.pdf")])
        self.assertEqual(results[0].filename, "thesis.pdf")

    def test_citation_contains_correct_page(self):
        results = self.builder.build([_rr(page_number=7)])
        self.assertEqual(results[0].page_number, 7)

    def test_citation_document_id_matches_result(self):
        doc_id = uuid.uuid4()
        results = self.builder.build([_rr(document_id=doc_id)])
        self.assertEqual(results[0].document_id, doc_id)

    def test_citation_chunk_id_matches_result(self):
        chunk_id = uuid.uuid4()
        results = self.builder.build([_rr(chunk_id=chunk_id)])
        self.assertEqual(results[0].chunks[0].chunk_id, chunk_id)

    def test_page_number_comes_from_db_not_llm(self):
        """
        CRITICAL: page_number in the Citation must equal the value in the
        RetrievalResult (which came from the DB), not anything else.
        """
        db_page = 42
        result = _rr(page_number=db_page)
        citations = self.builder.build([result])
        self.assertEqual(citations[0].page_number, db_page)

    def test_snippet_truncated_to_300_chars(self):
        long_text = "x" * 500
        citations = self.builder.build([_rr(chunk_text=long_text)])
        self.assertLessEqual(len(citations[0].chunks[0].snippet), 300)

    def test_numbers_are_consecutive(self):
        doc_a = uuid.uuid4()
        doc_b = uuid.uuid4()
        results = [
            _rr(document_id=doc_a, page_number=1),
            _rr(document_id=doc_b, page_number=1),
        ]
        citations = self.builder.build(results)
        numbers = sorted(c.number for c in citations)
        self.assertEqual(numbers, list(range(1, len(citations) + 1)))


# ---------------------------------------------------------------------------
# 4. CitationBuilder — multiple documents and pages
# ---------------------------------------------------------------------------

class TestCitationBuilderMultiDoc(unittest.TestCase):

    def setUp(self):
        self.builder = CitationBuilder()

    def test_two_different_docs_two_citations(self):
        results = [
            _rr(document_id=uuid.uuid4(), filename="a.pdf", page_number=1),
            _rr(document_id=uuid.uuid4(), filename="b.pdf", page_number=1),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 2)

    def test_filenames_preserved_across_docs(self):
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()
        results = [
            _rr(document_id=doc_a, filename="alpha.pdf", page_number=1, score=0.9),
            _rr(document_id=doc_b, filename="beta.pdf",  page_number=1, score=0.8),
        ]
        citations = self.builder.build(results)
        filenames = {c.filename for c in citations}
        self.assertIn("alpha.pdf", filenames)
        self.assertIn("beta.pdf", filenames)

    def test_same_doc_different_pages_separate_citations(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, filename="doc.pdf", page_number=1),
            _rr(document_id=doc_id, filename="doc.pdf", page_number=5),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 2)
        pages = {c.page_number for c in citations}
        self.assertEqual(pages, {1, 5})

    def test_three_docs_three_pages_three_citations(self):
        results = [
            _rr(document_id=uuid.uuid4(), filename=f"doc{i}.pdf", page_number=i)
            for i in range(1, 4)
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 3)

    def test_ordered_by_best_score_descending(self):
        """Citation [1] must have the highest best_score."""
        doc_a, doc_b, doc_c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        results = [
            _rr(document_id=doc_a, filename="low.pdf",  page_number=1, score=0.50),
            _rr(document_id=doc_b, filename="high.pdf", page_number=1, score=0.95),
            _rr(document_id=doc_c, filename="mid.pdf",  page_number=1, score=0.75),
        ]
        citations = self.builder.build(results)
        self.assertEqual(citations[0].filename, "high.pdf")
        self.assertEqual(citations[0].number, 1)
        scores = [c.best_score for c in citations]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_multiple_pages_per_doc_all_captured(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, filename="book.pdf", page_number=p)
            for p in [1, 3, 5, 7]
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 4)
        cited_pages = {c.page_number for c in citations}
        self.assertEqual(cited_pages, {1, 3, 5, 7})


# ---------------------------------------------------------------------------
# 5. CitationBuilder — deduplication
# ---------------------------------------------------------------------------

class TestCitationBuilderDedup(unittest.TestCase):

    def setUp(self):
        self.builder = CitationBuilder()

    def test_same_doc_same_page_merges_into_one_citation(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, filename="doc.pdf", page_number=3,
                chunk_index=0, score=0.90, chunk_text="First chunk."),
            _rr(document_id=doc_id, filename="doc.pdf", page_number=3,
                chunk_index=1, score=0.85, chunk_text="Second chunk."),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 1)

    def test_merged_citation_contains_all_chunks(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=3, chunk_index=0, score=0.9),
            _rr(document_id=doc_id, page_number=3, chunk_index=1, score=0.8),
            _rr(document_id=doc_id, page_number=3, chunk_index=2, score=0.7),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations[0].chunks), 3)

    def test_merged_best_score_is_max(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=1, score=0.65),
            _rr(document_id=doc_id, page_number=1, score=0.95),
        ]
        citations = self.builder.build(results)
        self.assertAlmostEqual(citations[0].best_score, 0.95)

    def test_chunks_in_merged_citation_sorted_by_index(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=2, chunk_index=2, score=0.9),
            _rr(document_id=doc_id, page_number=2, chunk_index=0, score=0.7),
            _rr(document_id=doc_id, page_number=2, chunk_index=1, score=0.8),
        ]
        citations = self.builder.build(results)
        indices = [c.chunk_index for c in citations[0].chunks]
        self.assertEqual(indices, [0, 1, 2])

    def test_different_doc_same_page_not_merged(self):
        """Two different documents with the same page number → separate citations."""
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()
        results = [
            _rr(document_id=doc_a, filename="a.pdf", page_number=1),
            _rr(document_id=doc_b, filename="b.pdf", page_number=1),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 2)

    def test_same_doc_none_page_merges(self):
        """Two chunks from same doc with page_number=None → single citation."""
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=None, chunk_index=0),
            _rr(document_id=doc_id, page_number=None, chunk_index=1),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 1)
        self.assertIsNone(citations[0].page_number)

    def test_none_and_numbered_page_are_separate_keys(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=None),
            _rr(document_id=doc_id, page_number=1),
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 2)

    def test_five_chunks_two_pages_two_citations(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=1, chunk_index=i, score=0.9 - i * 0.05)
            for i in range(3)
        ] + [
            _rr(document_id=doc_id, page_number=2, chunk_index=i, score=0.7 - i * 0.05)
            for i in range(2)
        ]
        citations = self.builder.build(results)
        self.assertEqual(len(citations), 2)
        # Page-1 group has higher scores → should be citation [1]
        p1_citation = next(c for c in citations if c.page_number == 1)
        self.assertEqual(p1_citation.number, 1)
        self.assertEqual(len(p1_citation.chunks), 3)


# ---------------------------------------------------------------------------
# 6. CitationBuilder — traceability
# ---------------------------------------------------------------------------

class TestCitationBuilderTraceability(unittest.TestCase):

    def setUp(self):
        self.builder = CitationBuilder()

    def test_chunk_ids_preserved_exactly(self):
        """Chunk UUIDs must round-trip unchanged from RetrievalResult to CitationChunk."""
        cid1, cid2 = uuid.uuid4(), uuid.uuid4()
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, page_number=1, chunk_index=0,
                chunk_id=cid1, score=0.9),
            _rr(document_id=doc_id, page_number=1, chunk_index=1,
                chunk_id=cid2, score=0.8),
        ]
        citations = self.builder.build(results)
        found_ids = {c.chunk_id for c in citations[0].chunks}
        self.assertIn(cid1, found_ids)
        self.assertIn(cid2, found_ids)

    def test_document_id_never_changed(self):
        doc_id = uuid.uuid4()
        citations = self.builder.build([_rr(document_id=doc_id)])
        self.assertEqual(citations[0].document_id, doc_id)

    def test_page_number_not_derived_from_text(self):
        """
        CRITICAL: even if the chunk text mentions a different page number,
        the Citation must use the value from the database field.
        """
        # chunk_text mentions "page 99" but the DB page_number is 3
        result = _rr(
            page_number=3,
            chunk_text="See also the diagram on page 99 of this document.",
        )
        citations = self.builder.build([result])
        self.assertEqual(citations[0].page_number, 3)

    def test_no_additional_data_in_citation(self):
        """Citation must not carry data absent from the RetrievalResult."""
        result = _rr(filename="only_this.pdf", page_number=5)
        citations = self.builder.build([result])
        c = citations[0]
        self.assertEqual(c.filename, "only_this.pdf")
        self.assertEqual(c.page_number, 5)

    def test_score_in_chunk_matches_retrieval_score(self):
        result = _rr(score=0.777)
        citations = self.builder.build([result])
        self.assertAlmostEqual(citations[0].chunks[0].score, 0.777)


# ---------------------------------------------------------------------------
# 7. CitationBuilder.to_inline_map
# ---------------------------------------------------------------------------

class TestToInlineMap(unittest.TestCase):

    def setUp(self):
        self.builder = CitationBuilder()

    def test_empty_citations(self):
        self.assertEqual(CitationBuilder.to_inline_map([]), {})

    def test_single_citation_with_page(self):
        doc_id = uuid.uuid4()
        citations = self.builder.build([_rr(filename="r.pdf", page_number=3,
                                            document_id=doc_id)])
        m = CitationBuilder.to_inline_map(citations)
        self.assertIn("r.pdf:3", m)
        self.assertEqual(m["r.pdf:3"], 1)

    def test_single_citation_no_page(self):
        doc_id = uuid.uuid4()
        citations = self.builder.build([_rr(filename="r.pdf", page_number=None,
                                            document_id=doc_id)])
        m = CitationBuilder.to_inline_map(citations)
        self.assertIn("r.pdf", m)

    def test_multiple_docs_different_keys(self):
        results = [
            _rr(document_id=uuid.uuid4(), filename="a.pdf",
                page_number=1, score=0.9),
            _rr(document_id=uuid.uuid4(), filename="b.pdf",
                page_number=2, score=0.8),
        ]
        citations = self.builder.build(results)
        m = CitationBuilder.to_inline_map(citations)
        self.assertIn("a.pdf:1", m)
        self.assertIn("b.pdf:2", m)

    def test_citation_numbers_in_map_match_citation_numbers(self):
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()
        results = [
            _rr(document_id=doc_a, filename="high.pdf",
                page_number=1, score=0.95),
            _rr(document_id=doc_b, filename="low.pdf",
                page_number=1, score=0.50),
        ]
        citations = self.builder.build(results)
        m = CitationBuilder.to_inline_map(citations)
        # high.pdf should be [1], low.pdf should be [2]
        self.assertEqual(m["high.pdf:1"], 1)
        self.assertEqual(m["low.pdf:1"], 2)

    def test_same_doc_two_pages_two_map_entries(self):
        doc_id = uuid.uuid4()
        results = [
            _rr(document_id=doc_id, filename="book.pdf", page_number=1, score=0.9),
            _rr(document_id=doc_id, filename="book.pdf", page_number=5, score=0.8),
        ]
        citations = self.builder.build(results)
        m = CitationBuilder.to_inline_map(citations)
        self.assertIn("book.pdf:1", m)
        self.assertIn("book.pdf:5", m)
        self.assertNotEqual(m["book.pdf:1"], m["book.pdf:5"])


# ---------------------------------------------------------------------------
# 8. AnswerService citation integration
# ---------------------------------------------------------------------------

class TestAnswerServiceCitationIntegration(unittest.TestCase):
    """
    End-to-end tests verifying that AnswerResult.citations is populated
    correctly when AnswerService.answer() is called (Groq mocked).
    """

    def test_answer_result_has_citations_field(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [_rr()])
        self.assertTrue(hasattr(result, "citations"))

    def test_citations_is_list(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [_rr()])
        self.assertIsInstance(result.citations, list)

    def test_no_chunks_gives_empty_citations(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [])
        self.assertEqual(result.citations, [])

    def test_empty_question_gives_empty_citations(self):
        svc = _patched_answer_service()
        result = svc.answer("", [_rr()])
        self.assertEqual(result.citations, [])

    def test_single_chunk_one_citation(self):
        svc = _patched_answer_service()
        result = svc.answer("What is ML?", [_rr(filename="ml.pdf", page_number=2)])
        self.assertEqual(len(result.citations), 1)

    def test_citation_filename_from_db(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [_rr(filename="source.pdf")])
        self.assertEqual(result.citations[0].filename, "source.pdf")

    def test_citation_page_from_db_not_llm(self):
        """
        CRITICAL: page_number in citation must equal the database value,
        regardless of LLM output.
        """
        svc = _patched_answer_service(
            content="See results on page 99."  # LLM mentions wrong page
        )
        result = svc.answer("q", [_rr(page_number=5)])
        # Citation page must be 5 (from DB), not 99 (from LLM)
        self.assertEqual(result.citations[0].page_number, 5)

    def test_duplicate_chunks_merged(self):
        """Two chunks from same doc+page → one citation."""
        doc_id = uuid.uuid4()
        chunks = [
            _rr(document_id=doc_id, filename="d.pdf", page_number=1,
                chunk_index=0, score=0.9),
            _rr(document_id=doc_id, filename="d.pdf", page_number=1,
                chunk_index=1, score=0.8),
        ]
        svc = _patched_answer_service()
        result = svc.answer("q", chunks)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(len(result.citations[0].chunks), 2)

    def test_multiple_docs_multiple_citations(self):
        chunks = [
            _rr(document_id=uuid.uuid4(), filename="a.pdf",
                page_number=1, score=0.9),
            _rr(document_id=uuid.uuid4(), filename="b.pdf",
                page_number=2, score=0.7),
        ]
        svc = _patched_answer_service()
        result = svc.answer("q", chunks)
        self.assertEqual(len(result.citations), 2)
        filenames = {c.filename for c in result.citations}
        self.assertIn("a.pdf", filenames)
        self.assertIn("b.pdf", filenames)

    def test_citations_ordered_best_first(self):
        chunks = [
            _rr(document_id=uuid.uuid4(), filename="low.pdf",  page_number=1, score=0.4),
            _rr(document_id=uuid.uuid4(), filename="high.pdf", page_number=1, score=0.9),
        ]
        svc = _patched_answer_service()
        result = svc.answer("q", chunks)
        self.assertEqual(result.citations[0].filename, "high.pdf")
        self.assertEqual(result.citations[0].number, 1)

    def test_to_dict_includes_citations(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [_rr()])
        d = result.to_dict()
        self.assertIn("citations", d)
        self.assertIsInstance(d["citations"], list)

    def test_to_dict_citations_are_dicts(self):
        svc = _patched_answer_service()
        result = svc.answer("q", [_rr()])
        for c in result.to_dict()["citations"]:
            self.assertIsInstance(c, dict)

    def test_to_dict_fully_json_serialisable(self):
        import json
        chunks = [
            _rr(document_id=uuid.uuid4(), filename="a.pdf", page_number=1, score=0.9),
            _rr(document_id=uuid.uuid4(), filename="b.pdf", page_number=2, score=0.8),
        ]
        svc = _patched_answer_service()
        result = svc.answer("q", chunks)
        json.dumps(result.to_dict())  # must not raise

    def test_citations_capped_to_max_context_chunks(self):
        """AnswerService caps context to max_context_chunks before building citations."""
        svc = AnswerService(model="openai/gpt-oss-120b", max_context_chunks=2)
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_groq_response()
        svc._client = mock_client

        chunks = [
            _rr(document_id=uuid.uuid4(), filename=f"doc{i}.pdf",
                page_number=i, score=0.9 - i * 0.05)
            for i in range(5)
        ]
        result = svc.answer("q", chunks)
        # Only 2 chunks sent → at most 2 citations
        self.assertLessEqual(len(result.citations), 2)
