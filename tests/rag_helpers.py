"""Helpers for RAG tests: a deterministic local embedder and a minimal PDF writer.

The embedder is a hashed bag-of-words (no model download, no network): texts that share
distinctive words get high cosine similarity, which is enough to test retrieval logic.
"""
import hashlib
import math
import re

STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "is", "it", "for", "on", "with", "how",
             "does", "do", "what", "that", "this", "be", "are", "as", "at", "by", "you", "your", "can"}


class HashingEmbedder:
    def __init__(self, model_name: str = "test-hashing-embedder", dim: int = 512):
        self.model_name = model_name
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in STOPWORDS:
                continue
            tok = tok[:-1] if tok.endswith("s") and len(tok) > 3 else tok
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]


class BrokenEmbedder:
    model_name = "broken-embedder"

    def __call__(self, texts):
        raise RuntimeError("embedding backend unavailable")


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[str]], title: str | None = None) -> bytes:
    """Build a small valid text PDF. `pages` is a list of pages, each a list of text lines."""
    objs: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        body = "BT /F1 11 Tf 72 720 Td 14 TL\n" + "\n".join(f"({_esc(t)}) Tj T*" for t in lines) + "\nET"
        stream = body.encode("latin-1")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    info_ref = ""
    if title:
        objs.append(f"<< /Title ({_esc(title)}) >>".encode())
        info_ref = f" /Info {len(objs)} 0 R"
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R{info_ref} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
