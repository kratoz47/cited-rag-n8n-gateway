from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"## Page {idx}\n{page_text}")
        return "\n\n".join(pages)

    return raw_bytes.decode("utf-8", errors="replace")


def extract_text_from_file(file_path: Path) -> str:
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return extract_text_from_bytes(file_path.name, file_path.read_bytes())


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown/plain text into (section_title, body_text) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in lines:
        m = HEADING_RE.match(line.strip())
        if m:
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_section, current_lines))
            current_section = m.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_section, current_lines))

    return [(title, "\n".join(body).strip()) for title, body in sections if "\n".join(body).strip()]


def _sliding_window_paragraphs(
    body: str, chunk_size: int = 420, chunk_overlap: int = 80
) -> list[str]:
    """Group paragraphs first, then apply character sliding window for long paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    buffer = ""

    def flush_buffer(buf: str) -> None:
        buf = buf.strip()
        if not buf:
            return
        if len(buf) <= chunk_size:
            chunks.append(buf)
            return
        step = max(chunk_size - chunk_overlap, 1)
        start = 0
        while start < len(buf):
            end = min(start + chunk_size, len(buf))
            piece = buf[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(buf):
                break
            start += step

    for para in paragraphs:
        if not buffer:
            buffer = para
        elif len(buffer) + 2 + len(para) <= chunk_size:
            buffer = f"{buffer}\n\n{para}"
        else:
            flush_buffer(buffer)
            overlap_tail = buffer[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            if overlap_tail and len(overlap_tail) + 2 + len(para) <= chunk_size:
                buffer = f"{overlap_tail}\n\n{para}"
            else:
                buffer = para

    flush_buffer(buffer)
    return chunks


def _make_chunk_id(source_file: str, section_idx: int, chunk_idx: int, text: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(source_file).stem).strip("_").lower()[:24] or "doc"
    digest = hashlib.sha1(f"{source_file}|{section_idx}|{chunk_idx}|{text}".encode("utf-8")).hexdigest()[:6]
    return f"{stem}_s{section_idx:02d}_c{chunk_idx:02d}_{digest}"


def parse_and_chunk(
    source_file: str,
    text: str,
    chunk_size: int = 420,
    chunk_overlap: int = 80,
) -> list[dict[str, Any]]:
    """Parse text into structured chunks with mandatory metadata fields."""
    sections = _split_sections(text)
    if not sections and text.strip():
        sections = [("Overview", text.strip())]

    records: list[dict[str, Any]] = []
    for s_idx, (section_title, body) in enumerate(sections, start=1):
        pieces = _sliding_window_paragraphs(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for c_idx, piece in enumerate(pieces, start=1):
            full_text = f"[{section_title}]\n{piece}" if section_title != "Overview" else piece
            chunk_id = _make_chunk_id(source_file, s_idx, c_idx, full_text)
            records.append(
                {
                    "source_file": source_file,
                    "section": section_title,
                    "chunk_id": chunk_id,
                    "text": full_text,
                }
            )
    return records
