from app.core.schemas import DocumentChunk

CHUNK_LINE_TARGET = 10
CHUNK_CHAR_LIMIT = 650


def _split_oversized_text(text: str, limit: int) -> list[str]:
    """Split an oversized single-line block into <= limit char pieces at word boundaries."""
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= limit // 2:
            cut = limit
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def create_line_chunks(
    document_id: str,
    filename: str,
    lines: list[str],
    page_ranges: list[tuple[int, int, int]] | None = None,
) -> list[DocumentChunk]:
    """Create line-indexed chunks bounded by CHUNK_CHAR_LIMIT while preserving provenance."""

    def find_page(line_num: int) -> int | None:
        if not page_ranges:
            return None
        for page_num, start, end in page_ranges:
            if start <= line_num <= end:
                return page_num
        return None

    chunks: list[DocumentChunk] = []
    cursor = 0
    counter = 1

    while cursor < len(lines):
        start_idx = cursor
        start_page = find_page(start_idx + 1)
        char_count = 0
        buffer: list[str] = []

        while (
            cursor < len(lines)
            and len(buffer) < CHUNK_LINE_TARGET
            and (char_count == 0 or char_count + len(lines[cursor]) <= CHUNK_CHAR_LIMIT)
        ):
            if buffer and page_ranges and find_page(cursor + 1) != start_page:
                break
            line = lines[cursor]
            buffer.append(line)
            char_count += len(line) + 1
            cursor += 1

        joined = "\n".join(buffer).strip()
        if joined:
            line_start = start_idx + 1
            line_end = cursor
            page_num = find_page(line_start)
            for piece in _split_oversized_text(joined, CHUNK_CHAR_LIMIT):
                chunks.append(
                    DocumentChunk(
                        id=f"{document_id}-c{counter}",
                        document_id=document_id,
                        filename=filename,
                        page_number=page_num,
                        line_start=line_start,
                        line_end=line_end,
                        text=piece,
                    )
                )
                counter += 1

    return chunks
