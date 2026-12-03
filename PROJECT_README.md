# Chat With Your Docs — Technical Architecture & Roadmap

Full-stack, local-first conversational document intelligence workspace built with a **Next.js 15 + Vercel AI SDK** three-column frontend (with a `/api/*` BFF proxy), a **FastAPI + LangGraph** modular monolith backend, a unified **PostgreSQL 17 + `pgvector`** database (dense HNSW + GIN full-text search), **Docker Model Runner** (with **Amazon Bedrock** support), **DeepEval + deterministic guardrails**, and **MLflow** tracing, prompt registry, and evaluation.

> **Documentation Index:**
> - Submission / Assessment Overview: [README.md](README.md)
> - Simple Architecture Overview: [docs/ARCHITECTURE_OVERVIEW.md](docs/ARCHITECTURE_OVERVIEW.md)
> - Detailed Current Architecture: [docs/CURRENT_ARCHITECTURE.md](docs/CURRENT_ARCHITECTURE.md)
> - AWS / Kubernetes Deployment Guide: [docs/AWS_PRODUCTION_ARCHITECTURE.md](docs/AWS_PRODUCTION_ARCHITECTURE.md)
> - Original Planning Draft: [docs/PLANNING_README.md](docs/PLANNING_README.md)

---

## 1. Full System Architecture

The application follows a **Client–Server** model implemented as a **Next.js BFF + FastAPI Modular Monolith**, backed by unified PostgreSQL storage, MLflow, and OpenAI-compatible local or cloud model inference.

```mermaid
flowchart LR
    User["User Browser"] -->|"HTTP + Cookies + SSE"| UI["Next.js Workspace & Diagnostics (:3000)"]
    UI --> BFF["Next.js BFF Proxy (/api/*)"]
    BFF -->|"Cookie + X-Correlation-ID"| API["FastAPI Modular Monolith (:8000)"]

    API --> Sec["Session, Rate Limiter, Magic-Byte & Path Security"]
    API --> Guards["Guardrails (rules.py + safety.py)"]
    API --> Graph["LangGraph (retrieve -> prepare)"]
    Graph --> Hybrid["HybridRetriever (2-Way RRF: pgvector + Postgres FTS)"]

    Hybrid --> PG["PostgreSQL 17 + pgvector (:5432)"]
    API --> PG
    API -->|"Embeddings, Chat, Guard Judges"| Model["Docker Model Runner / Amazon Bedrock"]
    API -->|"Spans, Prompt Registry, Eval Metrics"| ML["MLflow Server (:5000)"]
    ML -->|"mlflow DB"| PG
```

### Core Components

| Component | Stack | Port | Responsibility |
| :--- | :--- | :--- | :--- |
| **`frontend`** | Next.js 15 (App Router), TypeScript, Tailwind CSS, Vercel AI SDK | `3000` | Three-column workspace (`/`), Diagnostics & Eval UI (`/diagnostics`), and `/api/*` BFF proxy forwarding session cookies & correlation IDs |
| **`backend`** | Python 3.11, FastAPI, Pydantic, LangGraph, OpenAI SDK, DeepEval | `8000` | Modular monolith for sessions, upload ingestion, 2-way hybrid retrieval, context budgeting, guardrails, prompt registry, evaluation, and SSE output |
| **`postgres`** | `pgvector/pgvector:pg17` | `5432` | Unified store for `sessions`, `documents`, `document_chunks` (HNSW + GIN `tsv`), `conversations`, `conversation_messages`, `evaluation_runs`, and `mlflow` DB |
| **`mlflow`** | `mlflow>=3.5.0` (`mlflow/start.py`) | `5000` | Trace spans (`chat_turn`, `input_guards`, `hybrid_retrieve`, `verify_citations`, `output_guards`), Prompt Registry (`chat-with-your-docs-assistant@production`), and eval tracking |
| **Model Runtime** | Docker Model Runner (`ai/gemma4:e2b`, `ai/embeddinggemma-2:740m`) or Amazon Bedrock | Host / Cloud | OpenAI-compatible `/chat/completions` (`llm_base_url`) and `/embeddings` (`embedding_base_url`) inference |

---

## 2. Workspace Experience & API Surface

### Three-Column Workspace (`/`) + Diagnostics (`/diagnostics`)

| Column 1 — Upload & Documents | Column 2 — AI Assistant & History | Column 3 — Source Preview |
| :--- | :--- | :--- |
| Multi-file upload (`.pdf`, `.txt`, `.md`, `.csv`, `.json`) | Conversation history sidebar (`/api/conversations`) | Line-numbered document viewer |
| Checkboxes to scope retrieval (`documentIds`) | Inline `[n]` citation chips & guardrail badges | Automatic scroll & highlight on exact cited page/lines |
| Session-isolated cascading delete | Verified SSE chat responses (`useChat`) | Next/prev citation navigation |

### Backend Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/session` | Initialize or refresh `HttpOnly` cookie session (`cwyd_session`) |
| `POST` | `/api/documents` | Validate, parse, chunk, embed, and index uploaded documents |
| `GET` | `/api/documents` | List ready/errored documents in the current session |
| `GET` | `/api/documents/{id}/content` | Fetch document pages/lines for source preview |
| `DELETE` | `/api/documents/{id}` | Delete document, chunks, and stored file |
| `GET` / `GET /{id}` / `DELETE /{id}` | `/api/conversations` | List, restore, and delete session conversation history |
| `POST` | `/api/chat` | Run guardrails, retrieval, buffered LLM generation, verification, and SSE streaming |
| `GET` / `POST` | `/api/evaluations`, `/api/evaluations/run` | List evaluation history and trigger curated RAG evaluation runs |
| `GET` | `/health` | Database, MLflow, and active model health check |

---

## 3. RAG, Context Management & Guardrails Pipeline

Every `POST /api/chat` request executes a deterministic **verify-before-display** flow:

1. **Input Validation & Session Persistence:** Validates question length (`max_question_chars=2000`), enforces per-session rate limits, and saves the user turn in `conversations` / `conversation_messages`.
2. **Input Guardrails (`app/guardrails/`):**
   - `<1ms` regex rules check for prompt injection, jailbreaking, sensitive PII/secrets (`Input Privacy`), code injection, and toxicity.
   - Selective DeepEval LLM guards (`PromptInjectionGuard`, conditional `CybersecurityGuard` on code syntax, opt-in `TopicalGuard`) fail closed on breach or error.
3. **Context Management (`chat.py` & `rag_graph.py`):**
   - `_build_history_messages()` bounds conversation history by count (`max_history_messages=8`) and total characters (`max_history_chars=6000`), always preserving the latest turn.
   - `_build_retrieval_query()` expands short or referential follow-ups using the prior user turn before retrieval without incurring an extra LLM call.
   - `build_assistant_system_prompt()` caps retrieved evidence at `max_evidence_chars=4500` inside `<untrusted_document_evidence>` XML delimiters and renders into the MLflow-registered `chat-with-your-docs-assistant@production` template.
4. **2-Way Hybrid Retrieval (`app/retrieval/hybrid.py` + `postgres_repo.py`):**
   - **Dense Vector Search:** Cosine similarity over `vector(768)` (`pgvector` HNSW index).
   - **Lexical Full-Text Search:** Pre-indexed PostgreSQL GIN `tsv` column (`filename || ' ' || text`) queried via `_build_fts_or_query` (`to_tsquery` OR terms + `plainto_tsquery` all-term boost).
   - Merged via Reciprocal Rank Fusion (`reciprocal_rank_fusion`, `k=60`), with safe abstention/opening fallback when evidence is scarce.
5. **Buffered Generation & Output Verification (`verify_citations` + `output_guards`):**
   - Generates the completion via a shared `AsyncOpenAI` client (`llm_temperature=0.2`) and buffers it server-side.
   - `verify_answer_citations()` strips ungrounded `[n]` markers and attaches only verified chunks.
   - `GuardrailService.check_output()` runs `Output Privacy` PII checks plus `ToxicityGuard`, `IllegalGuard`, and `HallucinationGuard` (when citations exist) **before** streaming SSE `text-delta`, `data-citations`, and `data-diagnostics` events to the browser.

---

## 4. Quick Start & Deployment

### Local Docker Compose (Docker Model Runner)

```bash
cp .env.example .env
docker compose up -d --build
```

Verify Docker Model Runner and run unit tests:

```bash
docker model status
docker compose exec backend pytest -v
```

Endpoints:
- **Workspace UI:** http://localhost:3000
- **Diagnostics & Evaluation:** http://localhost:3000/diagnostics
- **MLflow Tracing & Prompt Registry:** http://localhost:5000
- **Backend API & Swagger:** http://localhost:8000/docs

### Pure Kubernetes + Amazon Bedrock (`k8s/`)

Pure Kubernetes manifests are included in [k8s/](k8s/kustomization.yaml) (`postgres`, `mlflow`, `backend`, `frontend`, `ingress`), configured with `BEDROCK_API_KEY` + `LLM_MODEL` + `EMBEDDING_MODEL` + `EMBEDDING_DIM=1024`:

```bash
cp k8s/secret.example.yaml /tmp/chat-docs-secret.yaml
# Set BEDROCK_API_KEY and PostgreSQL credentials
kubectl apply -f /tmp/chat-docs-secret.yaml
kubectl apply -k k8s/
```

---

## 5. Repository Structure

```text
.
├── README.md                              # Assessment summary & setup guide
├── PROJECT_README.md                      # Detailed technical architecture & roadmap (this file)
├── docker-compose.yml                     # postgres, mlflow, backend, frontend + DMR models
├── .env.example                           # Unified Docker + host-local env config
├── docs/
│   ├── ARCHITECTURE_OVERVIEW.md           # Concise architecture summary
│   ├── CURRENT_ARCHITECTURE.md            # Detailed implemented architecture & trade-offs
│   ├── AWS_PRODUCTION_ARCHITECTURE.md     # Kubernetes + Amazon Bedrock deployment guide
│   └── PLANNING_README.md                 # Initial assessment planning draft
├── k8s/                                   # Pure Kubernetes manifests (Kustomize)
├── mlflow/
│   ├── Dockerfile
│   └── start.py                           # Auto-creates mlflow DB & starts MLflow server
├── frontend/
│   ├── Dockerfile
│   └── src/
│       ├── app/                           # Workspace (/), Diagnostics (/diagnostics), /api/* BFF proxy
│       ├── components/                    # DocumentPanel, ChatPanel, SourcePanel
│       ├── lib/backend.ts                 # Cookie & X-Correlation-ID proxy helpers
│       └── types/chat.ts
└── backend/
    ├── Dockerfile
    ├── requirements.txt
    ├── evaluations/dataset.json           # Curated RAG & injection benchmark dataset
    ├── tests/test_ingestion_and_retrieval.py
    └── app/
        ├── main.py                        # FastAPI lifespan, shared clients, routers, /health
        ├── api/                           # session, documents, conversations, chat, evaluations
        ├── core/                          # config.py, schemas.py, security.py
        ├── ingestion/                     # parser.py (PDF/text), chunker.py (page/line chunks)
        ├── retrieval/                     # embeddings.py, hybrid.py (pgvector + FTS + RRF)
        ├── workflows/                     # rag_graph.py (LangGraph retrieve -> prepare)
        ├── prompts/                       # registry.py (MLflow Prompt Registry + fallback)
        ├── guardrails/                    # rules.py (deterministic checks) & safety.py (DeepEval guards)
        ├── observability/                 # mlflow_setup.py & logging.py (redacted JSON logs)
        ├── evaluation/                    # runner.py & optimize.py (MetaPromptOptimizer)
        └── repositories/                  # postgres_repo.py (unified PostgreSQL + pgvector store)
```

---

## 6. Next Plan & Roadmap

### Phase A — Verification & Baseline Benchmarks (Next Immediate Step)
- [x] Rebuild and verify the full container stack (`docker compose up -d --build`).
- [x] Run backend tests inside container (`docker compose exec backend pytest -v`) and verify frontend Next.js build (`npm run build`).
- [x] Run curated evaluation suite on `/diagnostics`, verify MLflow prompt versioning (`chat-with-your-docs-assistant@production`) and trace spans (`http://localhost:5000`), and capture live screenshots/demo.

### Phase B — Production Hardening & Scalability Upgrades
- [ ] **Auth & Multi-Tenancy:** Replace anonymous cookie sessions with **OIDC / Amazon Cognito**, user accounts, and workspace RBAC.
- [ ] **Object Storage (S3):** Move uploaded files out of `/app/data/uploads` into **Amazon S3** (KMS-encrypted with presigned preview URLs) so backend pods are fully stateless.
- [ ] **Async Ingestion Queue:** Decouple `POST /api/documents` from parsing/chunking/embedding using **RabbitMQ or Amazon SQS + background worker pods** with dead-letter queues.
- [ ] **Database Migrations & CI/CD:** Introduce **Alembic** migrations (including clean `EMBEDDING_DIM` migration) and GitHub Actions pipelines running `ruff`, `mypy`, `pytest`, `next build`, and **Testcontainers + Playwright** E2E checks.
- [ ] **Shared Edge / Distributed Rate Limits:** Enforce edge limits with **AWS WAF** (and **ElastiCache Redis** if strict per-tenant quotas across many replicas are required).

### Phase C — RAG Quality, UX & Operations Enhancements
- [ ] **Rich Document Parsing:** Integrate **Docling** / OCR to extract scanned PDFs, tables, and structured sections accurately.
- [ ] **Retrieval & Streaming Optimization:** Add cross-encoder reranking over top hybrid candidates and explore low-latency incremental output guardrails for faster streaming without compromising safety.
- [ ] **Admin & AI Monitoring Dashboard:** Build a role-gated Admin Dashboard monitoring user activity, ingestion failures/queue lag, token usage/cost, and guardrail breach analytics alongside MLflow.
