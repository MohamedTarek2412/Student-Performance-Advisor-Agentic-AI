"""Document loading, cleaning and chunking for the RAG tool (no ChromaDB / embedding code).

Supported formats: .pdf, .txt, .md/.markdown. Metadata is only recorded when it really exists:
a page number only for PDFs, a title only when the document declares one (Markdown front
matter or first '# ' heading, PDF document-info title).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown"}


class DocumentError(Exception):
    """A document could not be loaded. `code` is a stable machine-readable error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Document:
    source: str                      # file name (e.g. "time_management.md")
    doc_id: str                      # stable id derived from the file name
    file_type: str                   # "pdf" | "txt" | "md"
    content_hash: str                # sha256 of the file bytes
    title: str | None
    pages: list[tuple[int | None, str]] = field(default_factory=list)  # (page number or None, cleaned text)


@dataclass
class Chunk:
    text: str
    index: int                       # position within the document (0-based)
    page: int | None
    char_start: int                  # offsets within the cleaned page/section text
    char_end: int


def make_doc_id(source: str) -> str:
    """Stable identifier from the file name, so re-ingesting the same file hits the same ids."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def clean_text(text: str) -> str:
    """Basic cleaning: NULs/control chars, line endings, runs of spaces, runs of blank lines."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _markdown_title(text: str) -> str | None:
    fm = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    if fm:
        m = re.search(r"^title:\s*(.+)$", fm.group(1), flags=re.M)
        if m and m.group(1).strip():
            return m.group(1).strip().strip("\"'")
    m = re.search(r"^#\s+(.+)$", text, flags=re.M)
    return m.group(1).strip() if m else None


def _strip_front_matter(text: str) -> str:
    return re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.S)


def _read_text_file(path: Path, raw: bytes) -> str:
    try:
        # normalise CRLF/CR first so front matter and headings parse the same on every OS
        return raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise DocumentError("decode_failed", f"{path.name} is not valid UTF-8 text: {exc}") from exc


def _read_pdf(path: Path) -> tuple[list[tuple[int | None, str]], str | None]:
    try:
        from pypdf import PdfReader  # imported lazily: only needed for PDFs
    except ImportError as exc:
        raise DocumentError("pdf_support_missing", "PDF support needs the 'pypdf' package (pip install pypdf)") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise DocumentError("pdf_read_failed", f"{path.name} is encrypted")
        title = None
        if reader.metadata and reader.metadata.title and str(reader.metadata.title).strip():
            title = str(reader.metadata.title).strip()
        pages = [(i, clean_text(page.extract_text() or "")) for i, page in enumerate(reader.pages, start=1)]
    except DocumentError:
        raise
    except Exception as exc:  # corrupt / unreadable PDF
        raise DocumentError("pdf_read_failed", f"could not read {path.name}: {type(exc).__name__}: {exc}") from exc
    return pages, title


def load_document(path: Path | str) -> Document:
    """Load one file. Raises DocumentError (unsupported_format, empty_document, ...)."""
    path = Path(path)
    if not path.is_file():
        raise DocumentError("path_not_found", f"file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError("unsupported_format",
                            f"{path.name}: unsupported format '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")
    raw = path.read_bytes()
    content_hash = hashlib.sha256(raw).hexdigest()
    if suffix == ".pdf":
        pages, title = _read_pdf(path)
        file_type = "pdf"
    else:
        text = _read_text_file(path, raw)
        file_type = "md" if suffix in (".md", ".markdown") else "txt"
        title = _markdown_title(text) if file_type == "md" else None
        body = _strip_front_matter(text) if file_type == "md" else text
        pages = [(None, clean_text(body))]
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise DocumentError("empty_document", f"{path.name}: no extractable text")
    return Document(source=path.name, doc_id=make_doc_id(path.name), file_type=file_type,
                    content_hash=content_hash, title=title, pages=pages)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Split `text` into chunks of at most `chunk_size` characters, consecutive chunks sharing
    about `overlap` characters. Breaks prefer paragraph, sentence, line, then word boundaries
    (never earlier than half a chunk) so passages stay readable. Returns (text, start, end)."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 50:
        raise ValueError("chunk_size must be an integer >= 50")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be an integer with 0 <= overlap < chunk_size")
    n = len(text)
    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            floor = chunk_size // 2
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep)
                if cut >= floor:
                    end = start + cut + (1 if sep == ". " else len(sep))
                    break
        piece = text[start:end].strip()
        if piece:
            lead = len(text[start:end]) - len(text[start:end].lstrip())
            chunks.append((piece, start + lead, start + lead + len(piece)))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        while 0 < nxt < end and not text[nxt - 1].isspace():   # begin on a word boundary
            nxt += 1
        start = nxt if nxt > start else end
    return chunks


def chunk_document(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """Chunk page by page so a PDF chunk never spans pages and its page number stays exact."""
    out: list[Chunk] = []
    for page, text in doc.pages:
        for piece, s, e in chunk_text(text, chunk_size, overlap):
            out.append(Chunk(text=piece, index=len(out), page=page, char_start=s, char_end=e))
    return out


def find_documents(path: Path | str) -> list[Path]:
    """A file -> [file]; a directory -> its supported files (recursive, sorted)."""
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    raise DocumentError("path_not_found", f"path not found: {path}")
