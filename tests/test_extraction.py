"""
tests/test_extraction.py
========================
Pytest tests for extraction/extractor.py.

Coverage
--------
TXT extraction
  - Short clean file  → returns [{"page": 1, "text": ...}]
  - Long multi-section file  → single item, text preserved
  - Unicode (Arabic, Urdu, Chinese, …) decoded without error
  - Whitespace-only file  → ExtractionError
  - Empty file (0 bytes)  → ExtractionError

PDF extraction  (requires PyMuPDF; skipped automatically if not installed)
  - Single-page PDF  → one dict, page == 1
  - Multi-page PDF  → page numbers 1-N preserved in order
  - Page with text + blank page  → blank page included, text pages correct
  - Scanned PDF (image-only)  → ExtractionError with OCR message
  - Corrupt / non-PDF file  → ExtractionError

Error handling (format-agnostic)
  - Missing file  → ExtractionError ("does not exist")
  - Directory path  → ExtractionError ("directory")
  - Unsupported extension (.docx)  → ExtractionError ("Unsupported")
  - File exceeds MAX_FILE_SIZE_BYTES  → ExtractionError ("too large")

Output contract
  - Every dict has exactly the keys "page" and "text"
  - "page" values are ints, 1-based, monotonically increasing for PDFs
  - "text" values are strings

No test here touches database/, crud.py, or any teammate's module.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Try to import fitz so PDF tests can be conditionally skipped.
# ---------------------------------------------------------------------------
try:
    import fitz as _fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

skip_no_fitz = pytest.mark.skipif(
    not HAS_FITZ,
    reason="PyMuPDF (fitz) is not installed – install it with: pip install PyMuPDF==1.24.14",
)

from extraction import ExtractionError, extract_text
import extraction.extractor as _extractor_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLES_DIR = Path(__file__).parent.parent / "samples"


def _make_txt(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def _make_empty_file(tmp_path: Path, suffix: str = ".txt") -> Path:
    p = tmp_path / f"empty{suffix}"
    p.write_bytes(b"")
    return p


def _make_whitespace_txt(tmp_path: Path) -> Path:
    p = tmp_path / "whitespace.txt"
    p.write_text("   \n\t\n   ", encoding="utf-8")
    return p


def _make_oversized_txt(tmp_path: Path) -> Path:
    """Create a file whose size is exactly MAX_FILE_SIZE_BYTES + 1."""
    p = tmp_path / "huge.txt"
    limit = _extractor_module.MAX_FILE_SIZE_BYTES
    # Write limit+1 bytes of 'a' characters.
    with p.open("wb") as f:
        f.write(b"a" * (limit + 1))
    return p


def _make_pdf_one_page(tmp_path: Path, text: str = "Hello PDF world") -> Path:
    """Create a minimal single-page searchable PDF via PyMuPDF."""
    doc = _fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 100), text, fontname="helv", fontsize=12)
    out = tmp_path / "one_page.pdf"
    doc.save(str(out))
    doc.close()
    return out


def _make_pdf_multi_page(tmp_path: Path) -> Path:
    """Create a 3-page PDF with distinct text per page."""
    doc = _fitz.open()
    for i in range(1, 4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), f"Page {i} content here.", fontname="helv", fontsize=12)
    out = tmp_path / "multi_page.pdf"
    doc.save(str(out))
    doc.close()
    return out


def _make_pdf_with_blank_page(tmp_path: Path) -> Path:
    """Create a 3-page PDF where page 2 is blank."""
    doc = _fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 100), "First page text.", fontname="helv", fontsize=12)
    doc.new_page(width=595, height=842)   # blank
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 100), "Third page text.", fontname="helv", fontsize=12)
    out = tmp_path / "blank_middle.pdf"
    doc.save(str(out))
    doc.close()
    return out


def _make_scanned_pdf(tmp_path: Path) -> Path:
    """
    Create a PDF whose pages contain only a raster image (no selectable text).
    We generate a valid 1×1 red PNG programmatically so PyMuPDF can embed it.
    """
    import struct, zlib

    def _png_1x1(r: int, g: int, b: int) -> bytes:
        """Build a valid 1×1 RGB PNG from scratch."""
        def chunk(tag: bytes, data: bytes) -> bytes:
            length = struct.pack(">I", len(data))
            crc = struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            return length + tag + data + crc

        ihdr = chunk(b"IHDR",
                     struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        # filter byte 0x00 (None) + RGB pixel
        raw_row = bytes([0, r, g, b])
        idat = chunk(b"IDAT", zlib.compress(raw_row))
        iend = chunk(b"IEND", b"")
        return b"\x89PNG\r\n\x1a\n" + ihdr + idat + iend

    png_bytes = _png_1x1(255, 0, 0)   # 1×1 red pixel

    doc = _fitz.open()
    page = doc.new_page(width=595, height=842)
    img_rect = _fitz.Rect(50, 50, 200, 200)
    page.insert_image(img_rect, stream=png_bytes)
    out = tmp_path / "scanned.pdf"
    doc.save(str(out))
    doc.close()
    return out


def _make_corrupt_pdf(tmp_path: Path) -> Path:
    """Write garbage bytes with a .pdf extension."""
    p = tmp_path / "corrupt.pdf"
    p.write_bytes(b"THIS IS NOT A PDF FILE\x00\x01\x02")
    return p


# ---------------------------------------------------------------------------
# TXT extraction tests
# ---------------------------------------------------------------------------

class TestTxtExtraction:

    def test_short_file_returns_one_page_dict(self, tmp_path):
        f = _make_txt(tmp_path, "short.txt", "Hello world.")
        result = extract_text(f)
        assert len(result) == 1
        assert result[0]["page"] == 1
        assert "Hello world." in result[0]["text"]

    def test_long_file_returns_one_page_dict(self):
        """sample_long.txt must be present in samples/ from Day 1."""
        p = SAMPLES_DIR / "sample_long.txt"
        if not p.exists():
            pytest.skip("sample_long.txt not found in samples/")
        result = extract_text(p)
        assert len(result) == 1
        assert result[0]["page"] == 1
        assert len(result[0]["text"]) > 100

    def test_unicode_file_decoded_correctly(self):
        p = SAMPLES_DIR / "sample_unicode.txt"
        if not p.exists():
            pytest.skip("sample_unicode.txt not found in samples/")
        result = extract_text(p)
        assert len(result) == 1
        text = result[0]["text"]
        # Verify exact known strings from the sample file.
        assert "مرحبا بالعالم" in text        # Arabic
        assert "دنیا میں خوش آمدید" in text   # Urdu
        assert "你好世界" in text               # Chinese

    def test_output_has_exactly_page_and_text_keys(self, tmp_path):
        f = _make_txt(tmp_path, "keys.txt", "Some content.")
        result = extract_text(f)
        assert set(result[0].keys()) == {"page", "text"}

    def test_page_value_is_int_one(self, tmp_path):
        f = _make_txt(tmp_path, "int.txt", "Content.")
        result = extract_text(f)
        assert isinstance(result[0]["page"], int)
        assert result[0]["page"] == 1

    def test_text_value_is_string(self, tmp_path):
        f = _make_txt(tmp_path, "str.txt", "Content.")
        result = extract_text(f)
        assert isinstance(result[0]["text"], str)

    def test_whitespace_only_raises(self, tmp_path):
        f = _make_whitespace_txt(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        assert "no readable text" in exc_info.value.reason.lower()

    def test_empty_file_raises(self, tmp_path):
        f = _make_empty_file(tmp_path, ".txt")
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        assert "empty" in exc_info.value.reason.lower()

    def test_oversized_file_raises_clear_error(self, tmp_path):
        f = _make_oversized_txt(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        reason = exc_info.value.reason.lower()
        assert "too large" in reason or "maximum" in reason

    def test_oversized_error_mentions_size_limit(self, tmp_path):
        f = _make_oversized_txt(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        # The reason must mention the MB limit so the caller knows the threshold.
        assert "mb" in exc_info.value.reason.lower() or "50" in exc_info.value.reason

    def test_extraction_error_has_file_path_attribute(self, tmp_path):
        f = _make_empty_file(tmp_path, ".txt")
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        assert exc_info.value.file_path == str(f)

    def test_multiline_text_preserved(self, tmp_path):
        content = "Line one.\nLine two.\nLine three."
        f = _make_txt(tmp_path, "multi.txt", content)
        result = extract_text(f)
        assert "Line one." in result[0]["text"]
        assert "Line three." in result[0]["text"]

    def test_utf8_bom_decoded_correctly(self, tmp_path):
        """Files saved with a UTF-8 BOM (common on Windows) must decode cleanly."""
        p = tmp_path / "bom.txt"
        # Write UTF-8 BOM followed by content.
        p.write_bytes(b"\xef\xbb\xbfHello BOM world.")
        result = extract_text(p)
        assert len(result) == 1
        # The BOM itself must not appear in the extracted text.
        assert "\ufeff" not in result[0]["text"]
        assert "Hello BOM world." in result[0]["text"]

    def test_utf8_bom_page_is_one(self, tmp_path):
        p = tmp_path / "bom2.txt"
        p.write_bytes(b"\xef\xbb\xbfContent after BOM.")
        result = extract_text(p)
        assert result[0]["page"] == 1

    def test_windows_1252_decoded_correctly(self, tmp_path):
        """Files encoded in Windows-1252 (cp1252) must decode without error."""
        p = tmp_path / "win1252.txt"
        # Write raw cp1252 bytes directly.
        # 0x92 is the right single quotation mark in cp1252 (not valid UTF-8).
        # 0x49 0x74 = "It", 0x73 = "s", etc.
        p.write_bytes(b"It\x92s a Windows file.")
        result = extract_text(p)
        assert len(result) == 1
        # Text decoded successfully – the word "Windows" must be present.
        assert "Windows file" in result[0]["text"]

    def test_windows_1252_page_is_one(self, tmp_path):
        p = tmp_path / "win1252b.txt"
        # 0xE9 is "é" in cp1252 — not valid UTF-8 as a standalone byte.
        p.write_bytes(b"Caf\xe9 au lait.")
        result = extract_text(p)
        assert result[0]["page"] == 1


# ---------------------------------------------------------------------------
# Format-agnostic error tests (file system / extension errors)
# ---------------------------------------------------------------------------

class TestFormatAgnosticErrors:

    def test_missing_file_raises(self, tmp_path):
        p = tmp_path / "does_not_exist.txt"
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(p)
        assert "does not exist" in exc_info.value.reason.lower()

    def test_directory_path_raises(self, tmp_path):
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(tmp_path)
        assert "directory" in exc_info.value.reason.lower()

    def test_unsupported_extension_raises(self, tmp_path):
        p = tmp_path / "file.docx"
        p.write_bytes(b"fake content")
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(p)
        assert "unsupported" in exc_info.value.reason.lower()

    def test_unsupported_extension_names_the_extension(self, tmp_path):
        p = tmp_path / "file.xlsx"
        p.write_bytes(b"fake content")
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(p)
        assert ".xlsx" in exc_info.value.reason

    def test_extraction_error_is_exception_subclass(self, tmp_path):
        p = tmp_path / "gone.txt"
        with pytest.raises(ExtractionError):
            extract_text(p)

    def test_extraction_error_str_contains_path_and_reason(self, tmp_path):
        p = tmp_path / "gone.txt"
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(p)
        msg = str(exc_info.value)
        assert "gone.txt" in msg
        assert exc_info.value.reason in msg


# ---------------------------------------------------------------------------
# PDF extraction tests  (skipped if PyMuPDF not installed)
# ---------------------------------------------------------------------------

@skip_no_fitz
class TestPdfExtraction:

    def test_single_page_returns_one_dict(self, tmp_path):
        f = _make_pdf_one_page(tmp_path)
        result = extract_text(f)
        assert len(result) == 1

    def test_single_page_number_is_one(self, tmp_path):
        f = _make_pdf_one_page(tmp_path)
        result = extract_text(f)
        assert result[0]["page"] == 1

    def test_single_page_text_extracted(self, tmp_path):
        f = _make_pdf_one_page(tmp_path, text="Unique test sentence 42.")
        result = extract_text(f)
        assert "Unique test sentence 42." in result[0]["text"]

    def test_multi_page_count(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        assert len(result) == 3

    def test_multi_page_numbers_are_sequential(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        pages = [r["page"] for r in result]
        assert pages == [1, 2, 3]

    def test_multi_page_numbers_are_one_based(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        assert result[0]["page"] == 1   # never 0

    def test_multi_page_text_per_page(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        assert "Page 1" in result[0]["text"]
        assert "Page 2" in result[1]["text"]
        assert "Page 3" in result[2]["text"]

    def test_blank_page_included_in_output(self, tmp_path):
        """Blank page must appear in the list (text=""), not be silently dropped."""
        f = _make_pdf_with_blank_page(tmp_path)
        result = extract_text(f)
        assert len(result) == 3
        assert result[1]["page"] == 2
        assert result[1]["text"] == ""

    def test_blank_page_does_not_affect_other_pages(self, tmp_path):
        f = _make_pdf_with_blank_page(tmp_path)
        result = extract_text(f)
        assert "First page text." in result[0]["text"]
        assert "Third page text." in result[2]["text"]

    def test_scanned_pdf_raises_extraction_error(self, tmp_path):
        f = _make_scanned_pdf(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        reason = exc_info.value.reason.lower()
        assert "scanned" in reason or "no selectable text" in reason

    def test_scanned_pdf_error_mentions_no_ocr(self, tmp_path):
        f = _make_scanned_pdf(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        assert "ocr" in exc_info.value.reason.lower()

    def test_corrupt_pdf_raises_extraction_error(self, tmp_path):
        f = _make_corrupt_pdf(tmp_path)
        with pytest.raises(ExtractionError) as exc_info:
            extract_text(f)
        reason = exc_info.value.reason.lower()
        assert "could not open" in reason or "pdf" in reason

    def test_pdf_output_keys(self, tmp_path):
        f = _make_pdf_one_page(tmp_path)
        result = extract_text(f)
        assert set(result[0].keys()) == {"page", "text"}

    def test_pdf_page_value_type(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        for item in result:
            assert isinstance(item["page"], int)

    def test_pdf_text_value_type(self, tmp_path):
        f = _make_pdf_multi_page(tmp_path)
        result = extract_text(f)
        for item in result:
            assert isinstance(item["text"], str)

    def test_simple_sample_pdf_if_present(self):
        """Integration check: runs against sample_simple.pdf if it exists."""
        p = SAMPLES_DIR / "sample_simple.pdf"
        if not p.exists():
            pytest.skip("sample_simple.pdf not generated yet — run scripts/create_sample_pdfs.py")
        result = extract_text(p)
        assert len(result) == 3
        assert result[0]["page"] == 1
        assert result[1]["page"] == 2
        assert result[2]["page"] == 3
        assert all(isinstance(r["text"], str) for r in result)

    def test_multipage_sample_pdf_if_present(self):
        p = SAMPLES_DIR / "sample_multipage.pdf"
        if not p.exists():
            pytest.skip("sample_multipage.pdf not generated yet")
        result = extract_text(p)
        assert len(result) == 6
        pages = [r["page"] for r in result]
        assert pages == list(range(1, 7))

    def test_empty_page_sample_pdf_if_present(self):
        p = SAMPLES_DIR / "sample_empty_page.pdf"
        if not p.exists():
            pytest.skip("sample_empty_page.pdf not generated yet")
        result = extract_text(p)
        assert len(result) == 3
        # Page 2 is intentionally blank.
        assert result[1]["page"] == 2
        assert result[1]["text"] == ""
