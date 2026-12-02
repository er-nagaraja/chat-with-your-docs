import mlflow
from app.core.schemas import Citation, DocumentChunk
from app.repositories.postgres_repo import PostgresRepository
from app.retrieval.bm25 import bm25_search
from app.retrieval.embeddings import EmbeddingProvider


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked chunk-ID lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank_idx))

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Combines pgvector dense similarity and PostgreSQL FTS + BM25 lexical search via RRF."""

    def __init__(
        self,
        repo: PostgresRepository,
        embedder: EmbeddingProvider,
    ) -> None:
        self.repo = repo
        self.embedder = embedder

    @mlflow.trace(name="hybrid_retrieve")
    def retrieve(
        self,
        *,
        session_id: str,
        query: str,
        document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> tuple[list[Citation], str]:
        scoped_chunks = self.repo.get_ready_chunks(session_id, document_ids)
        if not scoped_chunks:
            return [], "none"

        chunk_by_id: dict[str, DocumentChunk] = {c.id: c for c in scoped_chunks}

        dense_ids: list[str] = []
        query_vecs = self.embedder.embed_texts([query])
        if query_vecs and len(query_vecs) == 1:
            dense_ids = [
                cid
                for cid in self.repo.vector_search(
                    session_id=session_id,
                    query_embedding=query_vecs[0],
                    document_ids=document_ids,
                    top_k=20,
                )
                if cid in chunk_by_id
            ]

        pg_fts_ids = [
            cid
            for cid in self.repo.fts_search(
                session_id=session_id,
                query_text=query,
                document_ids=document_ids,
                top_k=20,
            )
            if cid in chunk_by_id
        ]
        bm25_ids = bm25_search(query, scoped_chunks, top_k=20)
        lexical_ids = [cid for cid, _ in reciprocal_rank_fusion([pg_fts_ids, bm25_ids])[:20]]

        if dense_ids and lexical_ids:
            strategy = "pgvector-fts-rrf"
        elif dense_ids:
            strategy = "pgvector-dense"
        elif lexical_ids:
            strategy = "pg-fts-bm25"
        else:
            strategy = "document-opening-fallback"

        fused = reciprocal_rank_fusion([dense_ids, lexical_ids])

        if not fused:
            fused = [(c.id, 0.01) for c in scoped_chunks[:top_k]]

        citations: list[Citation] = []
        for idx, (chunk_id, score) in enumerate(fused[:top_k], start=1):
            chunk = chunk_by_id.get(chunk_id)
            if not chunk:
                continue
            citations.append(
                Citation(
                    index=idx,
                    chunkId=chunk.id,
                    documentId=chunk.document_id,
                    documentName=chunk.filename,
                    pageNumber=chunk.page_number,
                    lineStart=chunk.line_start,
                    lineEnd=chunk.line_end,
                    snippet=chunk.text,
                    score=round(score, 4),
                )
            )

        return citations, strategy
