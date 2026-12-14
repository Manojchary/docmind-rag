import hashlib
from pathlib import Path


def split_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be smaller than size")
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
            else:
                next_boundary = text.find(" ", end)
                end = next_boundary if next_boundary >= 0 else len(text)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        target = max(start + 1, end - overlap)
        boundary = text.rfind(" ", start, target)
        if boundary >= start:
            start = boundary + 1
        else:
            next_boundary = text.find(" ", target, end)
            start = next_boundary + 1 if next_boundary >= 0 else target
    return chunks


def load_file(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(str(path)).pages, 1)]
    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8"))]
    raise ValueError("Only PDF, TXT and MD files are supported")


def make_chunks(path: Path, size: int = 900, overlap: int = 120) -> list[dict]:
    records = []
    for page, text in load_file(path):
        for index, chunk in enumerate(split_text(text, size, overlap)):
            digest = hashlib.sha1(f"{path.name}:{page}:{index}:{chunk}".encode()).hexdigest()[:12]
            records.append({"chunk_id": digest, "source": path.name, "page": page, "text": chunk})
    return records
