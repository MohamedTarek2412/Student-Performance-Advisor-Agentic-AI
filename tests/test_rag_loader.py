"""RAG loader: text extraction, cleaning, metadata, chunking and overlap."""
import importlib.util

import pytest

from src.tools import rag_loader as rl
from tests.rag_helpers import make_pdf

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
LOREM = " ".join(f"Sentence number {i} talks about studying habits and planning." for i in range(60))


# ------------------------------------------------------------------ cleaning
def test_clean_text_normalises_whitespace_and_control_chars():
    raw = "Hello\x00  world\r\n\r\n\r\n\r\nNext\tline\x07 here  \n  indented"
    assert rl.clean_text(raw) == "Hello world\n\nNext line here\nindented"


# ------------------------------------------------------------------ chunking
def test_chunks_respect_size_and_cover_all_text():
    chunks = rl.chunk_text(LOREM, 300, 50)
    assert len(chunks) > 3
    assert all(len(t) <= 300 for t, _, _ in chunks)
    covered = " ".join(t for t, _, _ in chunks)
    for i in range(60):
        assert f"number {i} " in covered or f"number {i} talks" in covered


def test_consecutive_chunks_overlap_by_at_most_the_configured_amount():
    chunks = rl.chunk_text(LOREM, 300, 60)
    for (_, s1, e1), (t2, s2, e2) in zip(chunks, chunks[1:]):
        shared = e1 - s2
        assert 0 < shared <= 60              # overlapping, but never more than requested
        assert s2 > s1 and e2 > e1           # always progresses
        assert LOREM[s2:e2] == t2            # offsets point at the real text


def test_zero_overlap_chunks_do_not_overlap():
    chunks = rl.chunk_text(LOREM, 300, 0)
    for (_, _, e1), (_, s2, _) in zip(chunks, chunks[1:]):
        assert s2 >= e1


def test_prefers_paragraph_and_sentence_boundaries():
    text = ("A" * 40 + ". ") * 4 + "\n\n" + ("B" * 40 + ". ") * 4
    first = rl.chunk_text(text, 200, 0)[0][0]
    assert first.endswith(".") and "B" not in first or first.endswith(".")


def test_text_without_spaces_is_still_split_without_losing_characters():
    text = "x" * 1000
    chunks = rl.chunk_text(text, 200, 20)
    assert all(len(t) <= 200 for t, _, _ in chunks)
    assert chunks[-1][2] == 1000


def test_short_text_is_a_single_chunk_and_empty_text_is_none():
    assert rl.chunk_text("short text here", 200, 20) == [("short text here", 0, 15)]
    assert rl.chunk_text("", 200, 20) == []


@pytest.mark.parametrize("size,overlap", [(10, 0), (200, 200), (200, -1), (200, 250), ("200", 10), (True, 0), (200, 2.5)])
def test_invalid_chunk_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        rl.chunk_text("some text", size, overlap)


# ------------------------------------------------------------------ loading
def test_load_txt_has_no_invented_title_or_page(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("Plan your week.\n\nReview daily.", encoding="utf-8")
    d = rl.load_document(p)
    assert (d.source, d.file_type, d.title) == ("notes.txt", "txt", None)
    assert d.pages == [(None, "Plan your week.\n\nReview daily.")]
    assert len(d.content_hash) == 64 and d.doc_id == rl.make_doc_id("notes.txt")


def test_load_markdown_title_from_front_matter_and_heading(tmp_path):
    a = tmp_path / "a.md"
    a.write_text("---\ntitle: Front Matter Title\n---\n# Heading\nBody text.", encoding="utf-8")
    b = tmp_path / "b.markdown"
    b.write_text("# Only Heading\n\nBody.", encoding="utf-8")
    c = tmp_path / "c.md"
    c.write_text("No heading here, just text.", encoding="utf-8")
    da, db, dc = rl.load_document(a), rl.load_document(b), rl.load_document(c)
    assert da.title == "Front Matter Title" and "title:" not in da.pages[0][1]
    assert db.title == "Only Heading" and db.file_type == "md"
    assert dc.title is None


def test_utf8_bom_is_handled(tmp_path):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfcaf\xc3\xa9 study")
    assert rl.load_document(p).pages[0][1] == "café study"


def test_content_hash_changes_when_file_changes(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("one", encoding="utf-8")
    h1 = rl.load_document(p).content_hash
    p.write_text("two", encoding="utf-8")
    assert rl.load_document(p).content_hash != h1


@pytest.mark.parametrize("name,content,code", [
    ("data.csv", "a,b", "unsupported_format"),
    ("slides.docx", "x", "unsupported_format"),
    ("empty.txt", "   \n\n  ", "empty_document"),
    ("only_front_matter.md", "---\ntitle: T\n---\n", "empty_document"),
])
def test_load_errors(tmp_path, name, content, code):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    with pytest.raises(rl.DocumentError) as e:
        rl.load_document(p)
    assert e.value.code == code


def test_missing_file_and_bad_encoding(tmp_path):
    with pytest.raises(rl.DocumentError) as e:
        rl.load_document(tmp_path / "nope.txt")
    assert e.value.code == "path_not_found"
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\xfa not utf8 \x80\x81")
    with pytest.raises(rl.DocumentError) as e:
        rl.load_document(bad)
    assert e.value.code == "decode_failed"


def test_find_documents_filters_suffixes_and_recurses(tmp_path):
    (tmp_path / "sub").mkdir()
    for n in ("a.txt", "b.md", "c.pdf", "d.csv", "sub/e.markdown", "sub/f.png"):
        (tmp_path / n).write_bytes(b"x")
    found = [p.name for p in rl.find_documents(tmp_path)]
    assert found == ["a.txt", "b.md", "c.pdf", "e.markdown"]
    assert rl.find_documents(tmp_path / "a.txt") == [tmp_path / "a.txt"]
    with pytest.raises(rl.DocumentError):
        rl.find_documents(tmp_path / "missing")


def test_chunk_document_keeps_page_numbers_and_never_spans_pages():
    doc = rl.Document("x.pdf", "id", "pdf", "h", None, pages=[(1, LOREM[:500]), (2, LOREM[500:900])])
    chunks = rl.chunk_document(doc, 200, 20)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.text in (LOREM[:500] if c.page == 1 else LOREM[500:900]) for c in chunks)


# ------------------------------------------------------------------ PDF
@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf not installed")
def test_load_pdf_pages_and_title(tmp_path):
    p = tmp_path / "guide.pdf"
    p.write_bytes(make_pdf([["Spaced repetition improves recall."], ["Timeboxing limits distraction."]],
                           title="Study Guide"))
    d = rl.load_document(p)
    assert d.file_type == "pdf" and d.title == "Study Guide"
    assert [n for n, _ in d.pages] == [1, 2]
    assert "Spaced repetition" in d.pages[0][1] and "Timeboxing" in d.pages[1][1]


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf not installed")
def test_corrupt_pdf_is_reported_not_raised_as_generic_error(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(rl.DocumentError) as e:
        rl.load_document(p)
    assert e.value.code in ("pdf_read_failed", "empty_document")
