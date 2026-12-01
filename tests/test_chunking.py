"""
tests/test_chunking.py
======================
Pytest tests for chunking/chunker.py.

Coverage
--------
Output contract
  - Every chunk dict has exactly the keys "text", "page", "index"
  - "text" is a non-empty string
  - "index" is 0-based and sequential across all chunks
  - "page" is an int matching the page of the first word in that window

Happy-path chunking
  - Short document (< chunk_size words) → single chunk, index == 0
  - Long document → multiple chunks with correct count
  - Overlap: adjacent chunks share the expected words at their boundary
  - Page attribution follows the first word of each window
  - Multi-page input: page numbers change correctly as words cross pages

Edge cases
  - All pages whitespace → empty list returned (not an error)
  - Single word → one chunk containing that word
  - chunk_size == 1, overlap == 0 → one chunk per word

Validation errors (ChunkingError raised)
  - Empty pages list
  - chunk_size < 1
  - overlap < 0
  - overlap == chunk_size
  - overlap > chunk_size
  - Page dict missing "page" key
  - Page dict missing "text" key
  - Non-dict item in pages list

Integration with extraction output
  - chunk_pages accepts the exact dicts produced by extract_text (TXT)
  - Resulting chunks fit within the Chunk ORM model fields

No test here touches database/, crud.py, or any teammate's module.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from chunking import ChunkingError, chunk_pages
from chunking.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLES_DIR = Path(__file__).parent.parent / "samples"


def _pages(texts_by_page: dict[int, str]) -> list[dict]:
    """Build a pages list from {page_number: text} for concise test setup."""
    return [{"page": p, "text": t} for p, t in sorted(texts_by_page.items())]


def _word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Output contract tests
# ---------------------------------------------------------------------------

class TestOutputContract:

    def test_each_chunk_has_exactly_three_keys(self):
        pages = _pages({1: "word " * 10})
        chunks = chunk_pages(pages, chunk_size=5, overlap=0)
        for c in chunks:
            assert set(c.keys()) == {"text", "page", "index"}

    def test_text_is_string(self):
        pages = _pages({1: "hello world foo bar"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        for c in chunks:
            assert isinstance(c["text"], str)

    def test_page_is_int(self):
        pages = _pages({1: "hello world foo bar"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        for c in chunks:
            assert isinstance(c["page"], int)

    def test_index_is_int(self):
        pages = _pages({1: "a b c d e f g h"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        for c in chunks:
            assert isinstance(c["index"], int)

    def test_index_starts_at_zero(self):
        pages = _pages({1: "a b c d e f g h"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        assert chunks[0]["index"] == 0

    def test_index_is_sequential(self):
        pages = _pages({1: "word " * 50})
        chunks = chunk_pages(pages, chunk_size=10, overlap=2)
        indices = [c["index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_text_is_not_empty_for_non_empty_input(self):
        pages = _pages({1: "hello world"})
        chunks = chunk_pages(pages, chunk_size=5, overlap=0)
        for c in chunks:
            assert c["text"].strip() != ""


# ---------------------------------------------------------------------------
# Happy-path chunking
# ---------------------------------------------------------------------------

class TestChunkingHappyPath:

    def test_short_doc_produces_single_chunk(self):
        pages = _pages({1: "one two three"})   # 3 words < default chunk_size
        chunks = chunk_pages(pages)
        assert len(chunks) == 1
        assert chunks[0]["index"] == 0

    def test_short_doc_single_chunk_contains_all_words(self):
        pages = _pages({1: "one two three"})
        chunks = chunk_pages(pages)
        assert "one" in chunks[0]["text"]
        assert "three" in chunks[0]["text"]

    def test_exact_chunk_size_produces_one_chunk_no_overlap(self):
        words = " ".join(f"w{i}" for i in range(10))
        pages = _pages({1: words})
        chunks = chunk_pages(pages, chunk_size=10, overlap=0)
        assert len(chunks) == 1

    def test_long_doc_produces_multiple_chunks(self):
        words = " ".join(f"w{i}" for i in range(100))
        pages = _pages({1: words})
        chunks = chunk_pages(pages, chunk_size=10, overlap=0)
        assert len(chunks) == 10

    def test_chunk_word_count_does_not_exceed_chunk_size(self):
        words = " ".join(f"w{i}" for i in range(50))
        pages = _pages({1: words})
        chunks = chunk_pages(pages, chunk_size=10, overlap=3)
        for c in chunks:
            assert _word_count(c["text"]) <= 10

    def test_overlap_shared_words_at_boundary(self):
        """The last `overlap` words of chunk N must equal the first `overlap` words of chunk N+1."""
        words = [f"w{i}" for i in range(20)]
        pages = _pages({1: " ".join(words)})
        chunks = chunk_pages(pages, chunk_size=10, overlap=3)
        if len(chunks) < 2:
            pytest.skip("Not enough chunks to test overlap")
        tail = chunks[0]["text"].split()[-3:]
        head = chunks[1]["text"].split()[:3]
        assert tail == head

    def test_single_word_produces_one_chunk(self):
        pages = _pages({1: "onlyword"})
        chunks = chunk_pages(pages, chunk_size=5, overlap=0)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "onlyword"

    def test_chunk_size_one_no_overlap(self):
        pages = _pages({1: "a b c d e"})
        chunks = chunk_pages(pages, chunk_size=1, overlap=0)
        assert len(chunks) == 5
        texts = [c["text"] for c in chunks]
        assert texts == ["a", "b", "c", "d", "e"]

    def test_all_words_appear_in_some_chunk(self):
        """Every word in the source must appear in at least one chunk."""
        words = [f"unique{i}" for i in range(25)]
        pages = _pages({1: " ".join(words)})
        chunks = chunk_pages(pages, chunk_size=10, overlap=2)
        all_text = " ".join(c["text"] for c in chunks)
        for w in words:
            assert w in all_text

    def test_default_chunk_size_and_overlap_are_used(self):
        """When called with no size/overlap args, defaults apply."""
        words = " ".join(f"w{i}" for i in range(DEFAULT_CHUNK_SIZE + 10))
        pages = _pages({1: words})
        chunks = chunk_pages(pages)
        assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# Page attribution
# ---------------------------------------------------------------------------

class TestPageAttribution:

    def test_single_page_all_chunks_have_that_page(self):
        pages = _pages({1: "word " * 50})
        chunks = chunk_pages(pages, chunk_size=10, overlap=0)
        for c in chunks:
            assert c["page"] == 1

    def test_first_chunk_page_matches_first_word_page(self):
        pages = _pages({1: "aaa bbb ccc", 2: "ddd eee fff"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        assert chunks[0]["page"] == 1

    def test_page_changes_when_window_crosses_to_next_page(self):
        """
        Page 1 has 3 words, page 2 has 10 words.
        With chunk_size=4, overlap=0:
          chunk 0: words 0-3  → first word on page 1 → page=1
          chunk 1: words 4-7  → first word on page 2 → page=2
        """
        pages = _pages({1: "a b c", 2: "d e f g h i j k l m"})
        chunks = chunk_pages(pages, chunk_size=4, overlap=0)
        # chunk 0 starts with "a" (page 1)
        assert chunks[0]["page"] == 1
        # chunk 1 starts with "d" (page 2)
        assert chunks[1]["page"] == 2

    def test_multi_page_pages_are_non_decreasing(self):
        pages = _pages({1: "word " * 20, 2: "word " * 20, 3: "word " * 20})
        chunks = chunk_pages(pages, chunk_size=10, overlap=2)
        page_nums = [c["page"] for c in chunks]
        for a, b in zip(page_nums, page_nums[1:]):
            assert a <= b, f"Page numbers must not decrease: {a} → {b}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_all_pages_whitespace_returns_empty_list(self):
        pages = [
            {"page": 1, "text": "   "},
            {"page": 2, "text": "\t\n"},
        ]
        result = chunk_pages(pages, chunk_size=10, overlap=0)
        assert result == []

    def test_mixed_empty_and_nonempty_pages(self):
        pages = [
            {"page": 1, "text": ""},
            {"page": 2, "text": "real content here"},
            {"page": 3, "text": ""},
        ]
        chunks = chunk_pages(pages, chunk_size=10, overlap=0)
        assert len(chunks) == 1
        assert chunks[0]["page"] == 2
        assert "real content here" in chunks[0]["text"]

    def test_two_pages_no_overlap(self):
        pages = _pages({1: "a b c d e", 2: "f g h i j"})
        chunks = chunk_pages(pages, chunk_size=10, overlap=0)
        assert len(chunks) == 1
        assert "a" in chunks[0]["text"]
        assert "j" in chunks[0]["text"]


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

class TestValidationErrors:

    def test_empty_pages_list_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([])
        assert "empty" in str(exc_info.value).lower()

    def test_chunk_size_zero_raises(self):
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": 1, "text": "hello"}], chunk_size=0)

    def test_chunk_size_negative_raises(self):
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": 1, "text": "hello"}], chunk_size=-5)

    def test_overlap_negative_raises(self):
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": 1, "text": "hello"}], chunk_size=10, overlap=-1)

    def test_overlap_equal_to_chunk_size_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=5, overlap=5)
        assert "overlap" in str(exc_info.value).lower()

    def test_overlap_greater_than_chunk_size_raises(self):
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=5, overlap=10)

    def test_missing_page_key_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"text": "hello"}])
        assert "page" in str(exc_info.value).lower()

    def test_missing_text_key_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1}])
        assert "text" in str(exc_info.value).lower()

    def test_non_dict_item_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages(["not a dict"])  # type: ignore[list-item]
        assert "dict" in str(exc_info.value).lower()

    def test_chunking_error_is_exception_subclass(self):
        with pytest.raises(ChunkingError):
            chunk_pages([])


# ---------------------------------------------------------------------------
# Pipeline integration tests  (extract_text → chunk_pages)
# These tests verify that chunk_pages accepts the exact dicts produced by
# extract_text and that the resulting chunks have the correct shape and types.
# They do NOT instantiate ORM models or touch the database layer.
# ---------------------------------------------------------------------------

class TestPipelineIntegration:

    def test_chunk_pages_accepts_extract_text_output(self, tmp_path):
        """extract_text → chunk_pages pipeline produces valid chunk dicts."""
        from extraction import extract_text

        p = tmp_path / "doc.txt"
        p.write_text("word " * 500, encoding="utf-8")
        pages = extract_text(p)
        chunks = chunk_pages(pages)

        assert len(chunks) > 0
        for c in chunks:
            assert set(c.keys()) == {"text", "page", "index"}
            assert isinstance(c["text"], str)
            assert isinstance(c["page"], int)
            assert isinstance(c["index"], int)

    def test_chunk_index_is_int_and_non_negative(self, tmp_path):
        """chunk['index'] must be a non-negative int usable as Chunk.chunk_index."""
        from extraction import extract_text

        p = tmp_path / "doc.txt"
        p.write_text("alpha beta gamma delta epsilon " * 20, encoding="utf-8")
        pages = extract_text(p)
        chunks = chunk_pages(pages, chunk_size=10, overlap=2)

        for c in chunks:
            assert isinstance(c["index"], int)
            assert c["index"] >= 0

    def test_chunk_page_is_int_and_one_based(self, tmp_path):
        """chunk['page'] must be a positive int usable as Chunk.page_number."""
        from extraction import extract_text

        p = tmp_path / "doc.txt"
        p.write_text("hello world " * 50, encoding="utf-8")
        pages = extract_text(p)
        chunks = chunk_pages(pages, chunk_size=20, overlap=5)

        for c in chunks:
            assert isinstance(c["page"], int)
            assert c["page"] >= 1

    def test_sample_short_txt_full_pipeline(self):
        """End-to-end pipeline on sample_short.txt (must be in samples/)."""
        p = SAMPLES_DIR / "sample_short.txt"
        if not p.exists():
            pytest.skip("sample_short.txt not found in samples/")
        from extraction import extract_text
        pages = extract_text(p)
        chunks = chunk_pages(pages, chunk_size=50, overlap=10)
        assert len(chunks) >= 1
        all_indices = [c["index"] for c in chunks]
        assert all_indices == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Type validation  (new checks added to chunker.py)
# ---------------------------------------------------------------------------

class TestTypeValidation:
    """
    Verifies that chunk_size, overlap, page numbers, and text values
    are all rejected with ChunkingError when given the wrong type.
    """

    # chunk_size type ---------------------------------------------------------

    def test_chunk_size_float_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10.0, overlap=0)
        msg = str(exc_info.value).lower()
        assert "chunk_size" in msg
        assert "int" in msg

    def test_chunk_size_string_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size="10", overlap=0)
        msg = str(exc_info.value).lower()
        assert "chunk_size" in msg
        assert "int" in msg

    def test_chunk_size_none_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=None, overlap=0)
        msg = str(exc_info.value).lower()
        assert "chunk_size" in msg

    # overlap type ------------------------------------------------------------

    def test_overlap_float_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10, overlap=2.0)
        msg = str(exc_info.value).lower()
        assert "overlap" in msg
        assert "int" in msg

    def test_overlap_string_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10, overlap="2")
        msg = str(exc_info.value).lower()
        assert "overlap" in msg
        assert "int" in msg

    def test_overlap_none_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10, overlap=None)
        msg = str(exc_info.value).lower()
        assert "overlap" in msg

    # page number type --------------------------------------------------------

    def test_page_number_string_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": "1", "text": "hello world"}])
        msg = str(exc_info.value).lower()
        assert "page" in msg
        assert "int" in msg

    def test_page_number_float_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1.0, "text": "hello world"}])
        msg = str(exc_info.value).lower()
        assert "page" in msg
        assert "int" in msg

    def test_page_number_none_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": None, "text": "hello world"}])
        msg = str(exc_info.value).lower()
        assert "page" in msg

    def test_second_page_bad_type_raises(self):
        """Type check must run on every page item, not just the first."""
        pages = [
            {"page": 1, "text": "good page"},
            {"page": "2", "text": "bad page number"},
        ]
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages(pages)
        assert "page" in str(exc_info.value).lower()

    # text type ---------------------------------------------------------------

    def test_text_int_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": 42}])
        msg = str(exc_info.value).lower()
        assert "text" in msg
        assert "str" in msg

    def test_text_none_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": None}])
        msg = str(exc_info.value).lower()
        assert "text" in msg

    def test_text_list_raises(self):
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": ["word1", "word2"]}])
        msg = str(exc_info.value).lower()
        assert "text" in msg
        assert "str" in msg

    def test_second_page_bad_text_type_raises(self):
        """Type check must run on every page item, not just the first."""
        pages = [
            {"page": 1, "text": "good text"},
            {"page": 2, "text": 999},
        ]
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages(pages)
        assert "text" in str(exc_info.value).lower()

    # bool edge case ----------------------------------------------------------

    def test_chunk_size_bool_raises(self):
        """
        bool is a subclass of int in Python (True == 1, False == 0).
        A chunk_size of True (== 1) is technically valid as int, but
        False (== 0) must be caught by the >= 1 value check.
        This test confirms False is rejected.
        """
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=False, overlap=0)

    def test_chunk_size_true_raises(self):
        """True is bool, not a plain int – must be rejected regardless of its value."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=True, overlap=0)
        assert "chunk_size" in str(exc_info.value).lower()

    def test_overlap_true_raises(self):
        """overlap=True is bool – must be rejected."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10, overlap=True)
        assert "overlap" in str(exc_info.value).lower()

    def test_overlap_false_raises(self):
        """overlap=False is bool – must be rejected even though False == 0."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=10, overlap=False)
        assert "overlap" in str(exc_info.value).lower()

    def test_page_number_true_raises(self):
        """page=True is bool – must be rejected."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": True, "text": "hello world"}])
        assert "page" in str(exc_info.value).lower()

    def test_page_number_false_raises(self):
        """page=False is bool – must be rejected."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": False, "text": "hello world"}])
        assert "page" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Page number value validation  (page must be a positive int >= 1)
# ---------------------------------------------------------------------------

class TestPageNumberValueValidation:

    def test_page_zero_raises(self):
        """Page numbers are 1-based; 0 is not valid."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": 0, "text": "some text"}])
        msg = str(exc_info.value).lower()
        assert "page" in msg

    def test_page_negative_raises(self):
        """Negative page numbers must be rejected."""
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages([{"page": -1, "text": "some text"}])
        msg = str(exc_info.value).lower()
        assert "page" in msg

    def test_page_negative_large_raises(self):
        with pytest.raises(ChunkingError):
            chunk_pages([{"page": -100, "text": "text"}])

    def test_second_page_zero_raises(self):
        """The page-value check must run on every item, not just the first."""
        pages = [
            {"page": 1, "text": "valid"},
            {"page": 0, "text": "invalid page number"},
        ]
        with pytest.raises(ChunkingError) as exc_info:
            chunk_pages(pages)
        assert "page" in str(exc_info.value).lower()

    def test_page_one_is_valid(self):
        """Page 1 must succeed – it is the minimum valid value."""
        chunks = chunk_pages([{"page": 1, "text": "hello world"}], chunk_size=5, overlap=0)
        assert len(chunks) == 1

    def test_high_page_number_is_valid(self):
        chunks = chunk_pages([{"page": 999, "text": "some content here"}], chunk_size=5, overlap=0)
        assert chunks[0]["page"] == 999


# ---------------------------------------------------------------------------
# No empty chunks
# ---------------------------------------------------------------------------

class TestNoEmptyChunks:
    """
    chunk_pages must never produce a chunk whose text is empty or whitespace.
    Empty pages are silently skipped at the word-stream level, so no empty
    chunk can appear even when mixed with pages that have real content.
    """

    def test_no_empty_text_chunks_single_page(self):
        pages = [{"page": 1, "text": "hello world foo bar baz"}]
        chunks = chunk_pages(pages, chunk_size=3, overlap=0)
        for c in chunks:
            assert c["text"].strip() != "", f"Empty chunk found at index {c['index']}"

    def test_no_empty_text_chunks_multi_page(self):
        pages = [
            {"page": 1, "text": "alpha beta gamma"},
            {"page": 2, "text": ""},          # blank page
            {"page": 3, "text": "delta epsilon zeta"},
        ]
        chunks = chunk_pages(pages, chunk_size=3, overlap=0)
        for c in chunks:
            assert c["text"].strip() != "", f"Empty chunk found at index {c['index']}"

    def test_no_empty_text_chunks_with_overlap(self):
        words = " ".join(f"w{i}" for i in range(30))
        pages = [{"page": 1, "text": words}]
        chunks = chunk_pages(pages, chunk_size=10, overlap=3)
        for c in chunks:
            assert c["text"].strip() != ""
