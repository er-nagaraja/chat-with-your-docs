from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from pypdf import PdfReader
from app.core.schemas import DocumentChunk
from app.ingestion.chunker import create_line_chunks

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}


@dataclass
class ParsedDocument:
    filename: str
    ext: str
    content: str
    pages: list[str] | None
    page_count: int | None
    line_count: int
    chunks: list[DocumentChunk]
    error: str | None = None


def sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "untitled.txt").name.strip()
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\s]", "_", base)
    return cleaned or "untitled.txt"


def parse_file_bytes(
    doc_id: str,
    raw_filename: str | None,
    payload: bytes,
    max_bytes: int,
) -> ParsedDocument:
    filename = sanitize_filename(raw_filename)
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f'Unsupported file type "{ext or "unknown"}". Allowed: PDF, TXT, MD, CSV, JSON.'
        )

    if len(payload) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"File exceeds maximum size limit of {max_mb} MB.")

    if ext == ".pdf":
        reader = PdfReader(BytesIO(payload))
        pages: list[str] = []
        lines: list[str] = []
        page_ranges: list[tuple[int, int, int]] = []

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            extracted = (page.extract_text() or "").replace("\r\n", "\n").strip()
            pages.append(extracted)
            line_start = len(lines) + 1
            lines.append(f"--- Page {page_num} ---")
            page_lines = (
                extracted.split("\n")
                if extracted
                else ["(No extractable text on this page)"]
            )
            lines.extend(page_lines)
            line_end = len(lines)
            page_ranges.append((page_num, line_start, line_end))

        content = "\n".join(lines)
        chunks = create_line_chunks(doc_id, filename, lines, page_ranges)
        error = (
            None
            if chunks
            else "No extractable text was found in this PDF (it may be scanned without OCR)."
        )
        return ParsedDocument(
            filename=filename,
            ext=ext,
            content=content,
            pages=pages,
            page_count=len(reader.pages),
            line_count=len(lines),
            chunks=chunks,
            error=error,
        )

    text = payload.decode("utf-8", errors="replace").replace("\r\n", "\n")
    lines = text.split("\n")
    chunks = create_line_chunks(doc_id, filename, lines)
    error = None if chunks else "Uploaded file is empty."
    return ParsedDocument(
        filename=filename,
        ext=ext,
        content=text,
        pages=None,
        page_count=None,
        line_count=len(lines),
        chunks=chunks,
        error=error,
    )
