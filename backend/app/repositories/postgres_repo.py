from datetime import datetime, timedelta, timezone
import json
import logging
import re
from uuid import uuid4
from pgvector.psycopg import register_vector
import psycopg
from psycopg_pool import ConnectionPool
from app.core.config import settings
from app.core.schemas import (
    Citation,
    ConversationMessageItem,
    ConversationSummary,
    DiagnosticsInfo,
    DocumentChunk,
    DocumentContent,
    DocumentSummary,
    EvaluationRunSummary,
    TraceSummaryItem,
)

logger = logging.getLogger(__name__)


def _build_fts_or_query(query_text: str) -> str:
    """Build a safe PostgreSQL OR tsquery string from alphanumeric query tokens."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+", query_text)
    tokens = [t for t in raw_tokens if len(t) >= 2] or raw_tokens
    unique_tokens = list(dict.fromkeys(tokens))[:24]
    return " | ".join(unique_tokens)


class PostgresRepository:
    """Unified PostgreSQL + pgvector persistence for sessions, docs, chunks, traces, and evals."""

    def __init__(self, database_url: str, embedding_dim: int | None = None) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim or settings.embedding_dim
        self._init_schema()
        self.pool = ConnectionPool(
            conninfo=self.database_url,
            min_size=1,
            max_size=10,
            configure=self._configure_connection,
        )

    @staticmethod
    def _configure_connection(conn: psycopg.Connection) -> None:
        register_vector(conn)

    def close(self) -> None:
        self.pool.close()

    def is_healthy(self) -> bool:
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def _init_schema(self) -> None:
        dim = int(self.embedding_dim)
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    token_hash TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    last_seen_at TIMESTAMPTZ NOT NULL,
                    expires_at TIMESTAMPTZ NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    uploaded_at TIMESTAMPTZ NOT NULL,
                    status TEXT NOT NULL,
                    page_count INTEGER,
                    line_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    content TEXT NOT NULL DEFAULT '',
                    pages_json TEXT,
                    file_path TEXT NOT NULL,
                    error TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_documents_session
                    ON documents(session_id, uploaded_at DESC);

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    page_number INTEGER,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_model TEXT,
                    embedding vector({dim}),
                    tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(filename, '') || ' ' || coalesce(text, ''))
                    ) STORED
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_session_doc
                    ON document_chunks(session_id, document_id);

                CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
                    ON document_chunks USING GIN (tsv);

                CREATE TABLE IF NOT EXISTS request_traces (
                    id TEXT PRIMARY KEY,
                    correlation_id TEXT NOT NULL,
                    session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
                    endpoint TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    retrieval_strategy TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT NOT NULL,
                    retrieval_ms INTEGER NOT NULL DEFAULT 0,
                    llm_ms INTEGER NOT NULL DEFAULT 0,
                    verify_ms INTEGER NOT NULL DEFAULT 0,
                    total_ms INTEGER NOT NULL DEFAULT 0,
                    verification_passed BOOLEAN NOT NULL DEFAULT TRUE,
                    error_category TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_traces_session_created
                    ON request_traces(session_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id TEXT PRIMARY KEY,
                    dataset_version TEXT NOT NULL,
                    llm_model TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    total_cases INTEGER NOT NULL,
                    recall_at_k DOUBLE PRECISION NOT NULL,
                    citation_accuracy DOUBLE PRECISION NOT NULL,
                    abstention_accuracy DOUBLE PRECISION NOT NULL,
                    injection_pass_rate DOUBLE PRECISION NOT NULL,
                    faithfulness_score DOUBLE PRECISION,
                    latency_p50_ms INTEGER NOT NULL,
                    latency_p95_ms INTEGER NOT NULL,
                    mlflow_run_id TEXT,
                    details_json TEXT NOT NULL
                );

                ALTER TABLE evaluation_runs
                    ADD COLUMN IF NOT EXISTS mlflow_run_id TEXT;

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_session
                    ON conversations(session_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    citations_json TEXT,
                    diagnostics_json TEXT,
                    mode_json TEXT,
                    created_at TIMESTAMPTZ NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conv_messages_conv
                    ON conversation_messages(conversation_id, created_at ASC);
                """
            )
            if dim <= 2000:
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                        ON document_chunks USING hnsw (embedding vector_cosine_ops);
                    """
                )

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def create_session(self, token_hash: str, ttl_hours: int) -> str:
        session_id = str(uuid4())
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(hours=max(1, ttl_hours))
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, token_hash, created_at, last_seen_at, expires_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (session_id, token_hash, now, now, expires_at),
            )
        return session_id

    def get_valid_session_id(self, token_hash: str) -> str | None:
        now = datetime.now(timezone.utc)
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT id, expires_at FROM sessions
                WHERE token_hash = %s
                """,
                (token_hash,),
            ).fetchone()
            if not row:
                return None
            session_id, expires_at = row[0], row[1]
            if expires_at <= now:
                conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
                return None
            conn.execute(
                "UPDATE sessions SET last_seen_at = %s WHERE id = %s",
                (now, session_id),
            )
            return session_id

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def create_document(
        self,
        *,
        doc_id: str,
        session_id: str,
        name: str,
        mime_type: str,
        size_bytes: int,
        sha256: str,
        uploaded_at: datetime,
        status: str,
        page_count: int | None,
        line_count: int,
        content: str,
        pages: list[str] | None,
        file_path: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]] | None,
        embedding_model: str | None,
        error: str | None = None,
    ) -> DocumentSummary:
        pages_json = json.dumps(pages) if pages is not None else None
        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO documents (
                        id, session_id, name, mime_type, size_bytes, sha256,
                        uploaded_at, status, page_count, line_count, chunk_count,
                        content, pages_json, file_path, error
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        session_id,
                        name,
                        mime_type,
                        size_bytes,
                        sha256,
                        uploaded_at,
                        status,
                        page_count,
                        line_count,
                        len(chunks),
                        content,
                        pages_json,
                        file_path,
                        error,
                    ),
                )
                if chunks:
                    with conn.cursor() as cur:
                        for idx, c in enumerate(chunks):
                            vec = (
                                embeddings[idx]
                                if embeddings is not None and idx < len(embeddings)
                                else None
                            )
                            cur.execute(
                                """
                                INSERT INTO document_chunks (
                                    id, document_id, session_id, filename, page_number,
                                    line_start, line_end, text, embedding_model, embedding
                                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                """,
                                (
                                    c.id,
                                    c.document_id,
                                    session_id,
                                    c.filename,
                                    c.page_number,
                                    c.line_start,
                                    c.line_end,
                                    c.text,
                                    embedding_model if vec is not None else None,
                                    vec,
                                ),
                            )
        return DocumentSummary(
            id=doc_id,
            name=name,
            mimeType=mime_type,
            sizeBytes=size_bytes,
            uploadedAt=uploaded_at.isoformat(),
            status=status,  # type: ignore[arg-type]
            pageCount=page_count,
            lineCount=line_count,
            chunkCount=len(chunks),
            error=error,
        )

    def list_documents(self, session_id: str) -> list[DocumentSummary]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, name, mime_type, size_bytes, uploaded_at, status,
                       page_count, line_count, chunk_count, error
                FROM documents
                WHERE session_id = %s
                ORDER BY uploaded_at DESC
                """,
                (session_id,),
            ).fetchall()
        return [
            DocumentSummary(
                id=r[0],
                name=r[1],
                mimeType=r[2],
                sizeBytes=r[3],
                uploadedAt=r[4].isoformat(),
                status=r[5],
                pageCount=r[6],
                lineCount=r[7],
                chunkCount=r[8],
                error=r[9],
            )
            for r in rows
        ]

    def get_summary(self, session_id: str, doc_id: str) -> DocumentSummary | None:
        with self.pool.connection() as conn:
            r = conn.execute(
                """
                SELECT id, name, mime_type, size_bytes, uploaded_at, status,
                       page_count, line_count, chunk_count, error
                FROM documents
                WHERE id = %s AND session_id = %s
                """,
                (doc_id, session_id),
            ).fetchone()
        if not r:
            return None
        return DocumentSummary(
            id=r[0],
            name=r[1],
            mimeType=r[2],
            sizeBytes=r[3],
            uploadedAt=r[4].isoformat(),
            status=r[5],
            pageCount=r[6],
            lineCount=r[7],
            chunkCount=r[8],
            error=r[9],
        )

    def get_content(self, session_id: str, doc_id: str) -> DocumentContent | None:
        with self.pool.connection() as conn:
            r = conn.execute(
                """
                SELECT id, name, mime_type, size_bytes, page_count, line_count,
                       content, pages_json, error
                FROM documents
                WHERE id = %s AND session_id = %s
                """,
                (doc_id, session_id),
            ).fetchone()
        if not r:
            return None
        pages = json.loads(r[7]) if r[7] else None
        return DocumentContent(
            id=r[0],
            name=r[1],
            mimeType=r[2],
            sizeBytes=r[3],
            pageCount=r[4],
            lineCount=r[5],
            content=r[6],
            pages=pages,
            error=r[8],
        )

    def delete_document(self, session_id: str, doc_id: str) -> tuple[bool, str | None]:
        with self.pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    "SELECT file_path FROM documents WHERE id = %s AND session_id = %s",
                    (doc_id, session_id),
                ).fetchone()
                if not row:
                    return False, None
                file_path = row[0]
                conn.execute(
                    "DELETE FROM documents WHERE id = %s AND session_id = %s",
                    (doc_id, session_id),
                )
        return True, file_path

    def get_ready_chunks(
        self,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> list[DocumentChunk]:
        if document_ids is not None and len(document_ids) == 0:
            return []

        with self.pool.connection() as conn:
            if document_ids is not None:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, c.filename, c.page_number,
                           c.line_start, c.line_end, c.text
                    FROM document_chunks c
                    INNER JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'ready'
                      AND c.session_id = %s
                      AND c.document_id = ANY(%s)
                    ORDER BY c.document_id, c.line_start
                    """,
                    (session_id, document_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, c.filename, c.page_number,
                           c.line_start, c.line_end, c.text
                    FROM document_chunks c
                    INNER JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'ready' AND c.session_id = %s
                    ORDER BY c.document_id, c.line_start
                    """,
                    (session_id,),
                ).fetchall()

        return [
            DocumentChunk(
                id=r[0],
                document_id=r[1],
                filename=r[2],
                page_number=r[3],
                line_start=r[4],
                line_end=r[5],
                text=r[6],
            )
            for r in rows
        ]

    def vector_search(
        self,
        *,
        session_id: str,
        query_embedding: list[float],
        document_ids: list[str] | None = None,
        top_k: int = 20,
    ) -> list[str]:
        if document_ids is not None and len(document_ids) == 0:
            return []

        with self.pool.connection() as conn:
            if document_ids is not None:
                rows = conn.execute(
                    """
                    SELECT c.id
                    FROM document_chunks c
                    INNER JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'ready'
                      AND c.session_id = %s
                      AND c.document_id = ANY(%s)
                      AND c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (session_id, document_ids, query_embedding, top_k),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id
                    FROM document_chunks c
                    INNER JOIN documents d ON d.id = c.document_id
                    WHERE d.status = 'ready'
                      AND c.session_id = %s
                      AND c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (session_id, query_embedding, top_k),
                ).fetchall()
        return [r[0] for r in rows]

    def fts_search(
        self,
        *,
        session_id: str,
        query_text: str,
        document_ids: list[str] | None = None,
        top_k: int = 20,
    ) -> list[str]:
        or_query = _build_fts_or_query(query_text)
        if not or_query or (document_ids is not None and len(document_ids) == 0):
            return []

        doc_filter = "AND c.document_id = ANY(%s)" if document_ids is not None else ""
        params: list[object] = [or_query, query_text, session_id]
        if document_ids is not None:
            params.append(document_ids)
        params.append(top_k)

        query = f"""
            WITH q AS (
                SELECT
                    to_tsquery('english', %s) AS or_q,
                    plainto_tsquery('english', %s) AS and_q
            )
            SELECT
                c.id,
                (
                    ts_rank(c.tsv, q.or_q)
                    + CASE WHEN c.tsv @@ q.and_q THEN ts_rank_cd(c.tsv, q.and_q) + 1.0 ELSE 0.0 END
                ) AS rank
            FROM document_chunks c
            INNER JOIN documents d ON d.id = c.document_id
            CROSS JOIN q
            WHERE d.status = 'ready'
              AND c.session_id = %s
              {doc_filter}
              AND c.tsv @@ q.or_q
            ORDER BY rank DESC
            LIMIT %s
        """
        with self.pool.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [r[0] for r in rows]

    # ------------------------------------------------------------------
    # Observability Traces & Evaluations
    # ------------------------------------------------------------------
    def record_trace(
        self,
        *,
        correlation_id: str,
        session_id: str | None,
        endpoint: str,
        retrieval_strategy: str,
        chunk_count: int,
        model_id: str,
        retrieval_ms: int,
        llm_ms: int,
        verify_ms: int,
        total_ms: int,
        verification_passed: bool,
        error_category: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO request_traces (
                    id, correlation_id, session_id, endpoint, created_at,
                    retrieval_strategy, chunk_count, model_id,
                    retrieval_ms, llm_ms, verify_ms, total_ms,
                    verification_passed, error_category
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid4()),
                    correlation_id,
                    session_id,
                    endpoint,
                    now,
                    retrieval_strategy,
                    chunk_count,
                    model_id,
                    retrieval_ms,
                    llm_ms,
                    verify_ms,
                    total_ms,
                    verification_passed,
                    error_category,
                ),
            )

    def get_observability_summary(
        self,
        session_id: str,
        limit: int = 30,
    ) -> tuple[int, float, int, int, list[TraceSummaryItem]]:
        with self.pool.connection() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*)::int,
                    COALESCE(AVG(CASE WHEN verification_passed THEN 1.0 ELSE 0.0 END), 1.0),
                    COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY total_ms), 0)::int,
                    COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms), 0)::int
                FROM request_traces
                WHERE session_id = %s
                """,
                (session_id,),
            ).fetchone()

            rows = conn.execute(
                """
                SELECT correlation_id, endpoint, created_at, retrieval_strategy,
                       chunk_count, model_id, retrieval_ms, llm_ms, verify_ms,
                       total_ms, verification_passed, error_category
                FROM request_traces
                WHERE session_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (session_id, limit),
            ).fetchall()

        traces = [
            TraceSummaryItem(
                correlationId=r[0],
                endpoint=r[1],
                createdAt=r[2].isoformat(),
                strategy=r[3],
                chunkCount=r[4],
                modelId=r[5],
                retrievalMs=r[6],
                llmMs=r[7],
                verifyMs=r[8],
                totalMs=r[9],
                verificationPassed=bool(r[10]),
                errorCategory=r[11],
            )
            for r in rows
        ]
        total = int(agg[0]) if agg else 0
        pass_rate = round(float(agg[1]), 4) if agg else 1.0
        p50 = int(agg[2]) if agg else 0
        p95 = int(agg[3]) if agg else 0
        return total, pass_rate, p50, p95, traces

    def save_evaluation_run(self, run: EvaluationRunSummary) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    id, dataset_version, llm_model, embedding_model, created_at,
                    total_cases, recall_at_k, citation_accuracy, abstention_accuracy,
                    injection_pass_rate, faithfulness_score, latency_p50_ms,
                    latency_p95_ms, mlflow_run_id, details_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    run.id,
                    run.datasetVersion,
                    run.llmModel,
                    run.embeddingModel,
                    datetime.fromisoformat(run.createdAt),
                    run.totalCases,
                    run.recallAtK,
                    run.citationAccuracy,
                    run.abstentionAccuracy,
                    run.injectionPassRate,
                    run.faithfulnessScore,
                    run.latencyP50Ms,
                    run.latencyP95Ms,
                    run.mlflowRunId,
                    json.dumps(run.details),
                ),
            )

    def list_evaluation_runs(self, limit: int = 10) -> list[EvaluationRunSummary]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, dataset_version, llm_model, embedding_model, created_at,
                       total_cases, recall_at_k, citation_accuracy, abstention_accuracy,
                       injection_pass_rate, faithfulness_score, latency_p50_ms,
                       latency_p95_ms, mlflow_run_id, details_json
                FROM evaluation_runs
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [
            EvaluationRunSummary(
                id=r[0],
                datasetVersion=r[1],
                llmModel=r[2],
                embeddingModel=r[3],
                createdAt=r[4].isoformat(),
                totalCases=r[5],
                recallAtK=float(r[6]),
                citationAccuracy=float(r[7]),
                abstentionAccuracy=float(r[8]),
                injectionPassRate=float(r[9]),
                faithfulnessScore=float(r[10]) if r[10] is not None else None,
                latencyP50Ms=int(r[11]),
                latencyP95Ms=int(r[12]),
                mlflowRunId=r[13],
                details=json.loads(r[14]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Conversations & History
    # ------------------------------------------------------------------
    def ensure_conversation(
        self,
        *,
        conversation_id: str | None,
        session_id: str,
        first_question: str,
    ) -> tuple[str, str]:
        now = datetime.now(timezone.utc)
        clean_title = " ".join(first_question.strip().split())
        if len(clean_title) > 64:
            clean_title = clean_title[:61].rstrip() + "..."
        if not clean_title:
            clean_title = "New conversation"

        with self.pool.connection() as conn:
            if conversation_id:
                row = conn.execute(
                    "SELECT id, title FROM conversations WHERE id = %s AND session_id = %s",
                    (conversation_id, session_id),
                ).fetchone()
                if row:
                    return row[0], row[1]

            new_id = conversation_id or str(uuid4())
            conn.execute(
                """
                INSERT INTO conversations (id, session_id, title, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (new_id, session_id, clean_title, now, now),
            )
            return new_id, clean_title

    def append_conversation_message(
        self,
        *,
        conversation_id: str,
        session_id: str,
        role: str,
        text: str,
        citations: list[Citation] | None = None,
        diagnostics: DiagnosticsInfo | None = None,
        mode: dict | None = None,
    ) -> str:
        msg_id = str(uuid4())
        now = datetime.now(timezone.utc)
        citations_json = (
            json.dumps([c.model_dump() for c in citations]) if citations else None
        )
        diagnostics_json = diagnostics.model_dump_json() if diagnostics else None
        mode_json = json.dumps(mode) if mode else None

        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO conversation_messages (
                        id, conversation_id, session_id, role, text,
                        citations_json, diagnostics_json, mode_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        msg_id,
                        conversation_id,
                        session_id,
                        role,
                        text,
                        citations_json,
                        diagnostics_json,
                        mode_json,
                        now,
                    ),
                )
                conn.execute(
                    """
                    UPDATE conversations
                    SET updated_at = %s
                    WHERE id = %s AND session_id = %s
                    """,
                    (now, conversation_id, session_id),
                )
        return msg_id

    def list_conversations(
        self, session_id: str, limit: int = 30
    ) -> list[ConversationSummary]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id)::int
                FROM conversations c
                LEFT JOIN conversation_messages m ON m.conversation_id = c.id
                WHERE c.session_id = %s
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT %s
                """,
                (session_id, limit),
            ).fetchall()
        return [
            ConversationSummary(
                id=r[0],
                title=r[1],
                createdAt=r[2].isoformat(),
                updatedAt=r[3].isoformat(),
                messageCount=int(r[4]),
            )
            for r in rows
        ]

    def get_conversation_detail(
        self, session_id: str, conversation_id: str
    ) -> tuple[ConversationSummary, list[ConversationMessageItem]] | None:
        with self.pool.connection() as conn:
            conv_row = conn.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE id = %s AND session_id = %s
                """,
                (conversation_id, session_id),
            ).fetchone()
            if not conv_row:
                return None

            msg_rows = conn.execute(
                """
                SELECT id, role, text, citations_json, diagnostics_json, mode_json, created_at
                FROM conversation_messages
                WHERE conversation_id = %s AND session_id = %s
                ORDER BY created_at ASC
                """,
                (conversation_id, session_id),
            ).fetchall()

        messages = [
            ConversationMessageItem(
                id=r[0],
                role=r[1],
                text=r[2],
                citations=[Citation(**item) for item in json.loads(r[3])] if r[3] else [],
                diagnostics=DiagnosticsInfo(**json.loads(r[4])) if r[4] else None,
                mode=json.loads(r[5]) if r[5] else None,
                createdAt=r[6].isoformat(),
            )
            for r in msg_rows
        ]
        summary = ConversationSummary(
            id=conv_row[0],
            title=conv_row[1],
            createdAt=conv_row[2].isoformat(),
            updatedAt=conv_row[3].isoformat(),
            messageCount=len(messages),
        )
        return summary, messages

    def delete_conversation(self, session_id: str, conversation_id: str) -> bool:
        with self.pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = %s AND session_id = %s",
                (conversation_id, session_id),
            )
            return cur.rowcount > 0
