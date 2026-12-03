# Chat With Your Docs

## a. Quick Setup Instructions

**1. Clone the repository** and navigate to the project folder.

```bash
cd <project-folder>
```

**2. Install Docker** if you haven't already. Make sure Docker Model Runner is enabled if you plan to use local LLMs.

**3. Configure the environment.** Copy `.env.example` to `.env` and update the LLM and embedding model names if needed.

```bash
cp .env.example .env
```

**4. Start the application** using the following command:

```bash
docker compose up -d --build
```

This will pull all the required images, build our custom images, and start the application services.

**5. Check Docker Model Runner** if you are using local models.

```bash
docker model status
```

Make sure Docker Model Runner is running with at least one active backend.

Example output:

```text
Docker Model Runner is running

BACKEND    STATUS         DETAILS
llama.cpp  Running        llama.cpp unknown
mlx        Not Installed  only supported on Apple Silicon
sglang     Not Installed  package not installed
vllm       Not Installed  binary not found
```

**6. Run the backend tests** to check whether the core functionality is working as expected.

```bash
docker compose exec backend pytest -v
```

**7. Check the application logs** for any errors.

```bash
docker compose logs -f
```

**8. Start using the application.** Once everything is running, open [http://localhost:3000](http://localhost:3000) in your browser. Upload a document up to 10 MB, select the uploaded document, and start asking questions to the AI assistant.

### Additional URLs

- **Diagnostics:** [http://localhost:3000/diagnostics](http://localhost:3000/diagnostics) — View curated evaluation results.
- **MLflow UI:** [http://localhost:5000](http://localhost:5000) — View AI execution traces, prompt versions, evaluation results, and monitoring details.

---

## b. Architecture Overview

**Local-first, Client–Server** AI document workspace built as a **Next.js frontend** talking to a **FastAPI modular monolith backend**, backed by **PostgreSQL (`pgvector`)**, **MLflow**, and local models running in **Docker Model Runner**.

```text
Browser UI (Next.js)
   │  REST + SSE (Cookie Session)
   ▼
Next.js Proxy (/api/*)
   │
   ▼
FastAPI Backend (Modular Monolith)
   ├──► PostgreSQL + pgvector  (Sessions, Docs, Chunks, Vectors, History, Evals)
   ├──► Docker Model Runner    (Local LLM + Embeddings + Guard Judges)
   └──► MLflow                 (Traces, Prompt Registry, Evaluation Runs)
```

### How the Pieces Work Together

- **Client (Next.js):** Provides the three-column workspace (document manager, chat with conversation history, live source viewer) and diagnostics page, while proxying requests and forwarding session cookies safely to the backend.
- **Modular Monolith Backend (FastAPI + LangGraph):** Uses a clean layered + repository structure (`api`, `ingestion`, `retrieval`, `workflows`, `guardrails`, `prompts`, `evaluation`, `repositories`) so concerns stay isolated without microservice network overhead.
- **Unified Database (PostgreSQL 17 + `pgvector`):** One database stores sessions, documents, chunks, 768-dim embeddings, full-text search indexes, conversation history, evaluation runs, and MLflow metadata—keeping all queries strictly isolated per session.
- **2-Way Hybrid Retrieval:** Combines `pgvector` semantic similarity search and PostgreSQL full-text keyword search via Reciprocal Rank Fusion (RRF), finding both conceptual matches and exact terms quickly without an external vector DB.
- **Context Management:** Budgets conversation history size, contextualizes short follow-up questions with prior context, and bounds retrieved evidence inside untrusted XML passage delimiters to keep small local models focused.
- **Verify-Before-Display Guardrails:** Fast input checks block threats/PII early; generated answers are buffered server-side so `[n]` citation verification and output safety checks complete **before** streaming via SSE to the user.
- **Privacy & LLMOps (DMR + MLflow):** All embeddings, completions, and safety checks run locally in Docker Model Runner with zero external data egress, while MLflow records request traces, manages versioned prompts, and tracks evaluation benchmarks.

---

## c. What Would Be Required to Productionize Your Solution, Make It Scalable, and Deploy It on a Hyper-Scaler Such as AWS

1. **AI & Embeddings:** Swap local Docker Model Runner for Amazon Bedrock (updating `EMBEDDING_DIM` to `1024` for Titan Embeddings v2).
2. **File Storage:** Move document uploads from local container disk to Amazon S3, so all backend pods share files safely.
3. **Async Ingestion:** Offload PDF parsing, chunking, and embedding from `POST /api/documents` to RabbitMQ + background worker pods.
4. **Managed Database:** Move Postgres from a container to Amazon RDS (Multi-AZ + `pgvector`).
5. **Compute & Ingress:** Deploy frontend and backend on Amazon EKS in private subnets behind CloudFront + AWS WAF + ALB (HTTPS/ACM TLS, `COOKIE_SECURE=true`, and `180s` idle timeout for buffered SSE).

---

## d. RAG / LLM Approach & Decisions

1. **LLM:** I chose `ai/gemma4:e2b` with Docker Model Runner to avoid external API costs while keeping the flexibility to switch to Amazon Bedrock or other LLM providers in production.
2. **Embedding Model:** Since I chose Gemma 4 as the LLM, I selected `ai/embeddinggemma-2:740m` with 768 dimensions to keep both models within the same ecosystem, with configurable embedding dimensions for easy model switching.
3. **Vector Database & Retrieval:** I chose PostgreSQL 17 with `pgvector` and GIN-indexed full-text search to support hybrid retrieval, simplify infrastructure, and maintain session-level data isolation within a single database.
4. **Orchestration:** I chose LangGraph with a simple two-node workflow (`retrieve → prepare`) to keep the RAG process lightweight, fast, and easy to maintain.
5. **Prompt & Context Management:** I used MLflow for prompt versioning and structured prompts with context limits to improve response quality and reduce prompt injection risks.
6. **Guardrails:** I used regex validation and DeepEval LLM judges to ensure response safety and citation accuracy before streaming.
7. **Observability:** I used MLflow for centralized LLM tracing, monitoring, and evaluation, along with correlation IDs and structured logs for easier debugging.

---

## e. Key Technical Decisions You Made and Why

1. **Modular Monolith:** I chose Next.js with a single FastAPI backend to keep development simple.
2. **Unified PostgreSQL:** I chose PostgreSQL with `pgvector` and full-text search to manage document chunks, embeddings, sessions, and chat history in a single database, reducing infrastructure complexity.
3. **Verify Before Streaming:** I chose to validate generated responses, citations, and safety checks before streaming them to the user through SSE to provide more reliable answers.
4. **Hybrid Guardrails:** I combined regex-based validation with selective LLM-based safety checks to balance security, performance, and response latency.
5. **Model Flexibility & Observability:** I used an OpenAI-compatible interface to support local and cloud models, with MLflow as a centralized platform for prompt management, tracing, and evaluation.

---

## f. Engineering Standards Followed (and Deferred)

### Engineering Standards Followed

1. **Modular Architecture:** I separated the application into modules to keep the code clean, reusable, and easy to maintain.
2. **Type Safety:** I used TypeScript on the frontend and Pydantic on the backend to validate data and reduce runtime errors.
3. **Security:** I implemented session isolation, file validation, rate limiting, security headers, and guardrails.
4. **Observability:** I used MLflow and structured logs to monitor AI interactions, evaluate response quality, and simplify debugging.
5. **Deployment:** I used Docker, health checks, and environment-based configurations to simplify setup and deployment.
6. **Unit Testing:** I used Pytest to test critical functionality, including document processing, retrieval, and guardrails.

### Engineering Standards Deferred

1. **Database Migrations:** I used database initialization at startup.
2. **CI/CD:** I haven't configured automated build, linting, and testing pipelines yet.
3. **Integration & E2E Testing:** I manually tested database interactions, LLM responses, and UI workflows.
4. **Authentication:** I used session-based isolation instead of implementing full user authentication.
5. **Background Workers:** I kept document processing synchronous to avoid introducing additional infrastructure at this stage.
6. **API Versioning:** I kept the API structure simple without versioning or automated client generation.

---

## g. How AI Tools Were Used in the Development Process

I used ChatGPT for project planning, architecture design, and technology selection.

I used Gemini 4 Hydrogen through Antigravity CLI for code generation, implementation, and development assistance.

---

## h. What I'd Do Differently With More Time

- **Authentication & Multi-Tenancy:** I would implement Amazon Cognito / better auth, user accounts, RBAC, and workspace-level document isolation.
- **Document Processing:** I would use Amazon S3 for file storage and RabbitMQ or SQS with background workers for asynchronous document processing.
- **Document Parsing:** I would integrate Docling to better support scanned PDFs, images, tables, and complex document layouts.
- **Admin Dashboard:** I would build an admin dashboard to monitor user activity, document processing, AI usage, costs, and user feedback.
- **Production Deployment:** I would deploy the application on AWS using EKS, Bedrock, and RDS, with CI/CD pipelines, database migrations, and automated testing.
- **RAG Improvements:** I would introduce reranking to improve retrieval accuracy and optimize response streaming without compromising safety.

---

## Screenshots

### Workspace, Citations & Guardrails

- **Document Summarization & Grounded Abstention (PDF Page/Line Highlighting):**

![Workspace summarization and abstention with citations](Screenshot/Screenshot%20From%202026-12-03%2016-18-48.png)

- **Multi-Document Search & Exact Line Citation (`workflow.storyflow.json`):**

![Cross-document query identifying workflow.storyflow.json](Screenshot/Screenshot%20From%202026-12-03%2016-34-49.png)

- **Multi-Document Q&A Across Selected Files (`Hermes_PoC_Architecture.md`):**

![Multi-document question answering with citations](Screenshot/Screenshot%20From%202026-12-03%2016-36-24.png)

- **Input Safety Guardrail Blocking Code Injection (`rm -rf ./`):**

![Input guardrail blocking code injection](Screenshot/Screenshot%20From%202026-12-03%2016-19-59.png)

### Diagnostics & Evaluation

- **Curated Evaluation Results & MLflow Prompt Registry Status (`/diagnostics`):**

![Diagnostics and curated evaluation results](Screenshot/Screenshot%20From%202026-12-03%2016-39-10.png)

### MLflow Observability & Tracing (`http://localhost:5000`)

- **Experiment Trace List (`chat-with-your-docs`):**

![MLflow experiment trace list](Screenshot/Screenshot%20From%202026-12-03%2016-20-22.png)

- **Blocked `input_guards` Trace Span (`Code Injection`):**

![MLflow input guard block span](Screenshot/Screenshot%20From%202026-12-03%2016-20-53.png)

- **End-to-End `chat_turn` Span Tree (`input_guards` → `LangGraph` → `hybrid_retrieve` → `verify_citations` → `output_guards`):**

![MLflow end-to-end chat turn trace](Screenshot/Screenshot%20From%202026-12-03%2016-36-42.png)
