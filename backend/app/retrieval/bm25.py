import re
from rank_bm25 import BM25Okapi
from app.core.schemas import DocumentChunk

STOP_WORDS = {
    "the", "is", "at", "which", "on", "a", "an", "and", "or", "but", "in", "with",
    "to", "for", "of", "as", "by", "that", "this", "it", "from", "be", "are", "was",
    "were", "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "can", "may", "might", "what", "when", "where",
    "who", "whom", "why", "how", "about", "into", "than", "then",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in STOP_WORDS]


def bm25_search(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 15,
) -> list[str]:
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    corpus = [tokenize(f"{c.filename} {c.text}") for c in chunks]
    if not any(corpus):
        return []

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)

    raw_lower = query.strip().lower()
    unique_query_tokens = set(query_tokens)
    ranked: list[tuple[str, float]] = []
    for chunk, doc_tokens, score in zip(chunks, corpus, scores):
        # BM25Okapi returns 0 when N <= 2 and df >= N/2; combine with term overlap
        # so small single-document uploads still match exact keywords reliably.
        doc_token_set = set(doc_tokens)
        overlap = sum(1 for qt in unique_query_tokens if qt in doc_token_set)
        phrase_hit = len(raw_lower) >= 4 and raw_lower in chunk.text.lower()
        if score <= 0 and overlap == 0 and not phrase_hit:
            continue

        adjusted = max(0.0, float(score)) + (overlap * 0.5)
        if phrase_hit:
            adjusted += 2.5
        if adjusted > 0:
            ranked.append((chunk.id, adjusted))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return [chunk_id for chunk_id, _ in ranked[:top_k]]
