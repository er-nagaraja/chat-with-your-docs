from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.evaluations import router as evaluations_router
from app.core.config import settings
from app.guardrails import GuardrailService
from app.core.security import SlidingWindowRateLimiter
from app.observability.logging import configure_structured_logging
from app.observability.mlflow_setup import init_mlflow, is_mlflow_enabled
from app.prompts.registry import ensure_default_prompt_registered
from app.repositories.postgres_repo import PostgresRepository
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.hybrid import HybridRetriever
from app.workflows.rag_graph import create_rag_graph


def create_app() -> FastAPI:
    configure_structured_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_mlflow()
        ensure_default_prompt_registered()
        repo = PostgresRepository(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
        embedder = EmbeddingProvider()
        retriever = HybridRetriever(repo=repo, embedder=embedder)
        rag_graph = create_rag_graph(retriever)
        llm_client = AsyncOpenAI(
            api_key="docker-model-runner",
            base_url=settings.dmr_llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )

        app.state.repo = repo
        app.state.embedder = embedder
        app.state.retriever = retriever
        app.state.rag_graph = rag_graph
        app.state.llm_client = llm_client
        app.state.guardrail_service = GuardrailService()
        app.state.rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
        try:
            yield
        finally:
            await llm_client.close()
            repo.close()

    app = FastAPI(
        title="Chat With Your Docs Backend (PostgreSQL + pgvector + DMR)",
        version="0.2.0",
        lifespan=lifespan,
    )

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    app.include_router(documents_router)
    app.include_router(conversations_router)
    app.include_router(chat_router)
    app.include_router(evaluations_router)

    # Import session router cleanly
    from app.api.session import router as session_router

    app.include_router(session_router)

    @app.get("/health")
    def health():
        db_ok = app.state.repo.is_healthy()
        return {
            "status": "ok" if db_ok else "degraded",
            "database": "postgres-pgvector" if db_ok else "unreachable",
            "mlflow": {
                "enabled": is_mlflow_enabled(),
                "uiUrl": settings.mlflow_public_url,
                "prompt": f"{settings.mlflow_prompt_name}@{settings.mlflow_prompt_alias}",
            },
            "llm": {
                "mode": "docker-model-runner",
                "modelLabel": f"DMR · {settings.llm_model}",
                "embeddingModel": settings.embedding_model,
                "embeddingDim": settings.embedding_dim,
            },
        }

    return app


app = create_app()
