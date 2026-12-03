from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_model_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        return "http://model-runner.docker.internal/engines/v1"
    if url.endswith("/v1"):
        return url
    if ("model-runner" in url or ":12434" in url) and "/engines" not in url:
        return f"{url}/engines/v1"
    return f"{url}/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Unified PostgreSQL + pgvector database
    database_url: str = "postgresql://chatdocs:chatdocs@postgres:5432/chatdocs"

    # Model endpoint (Docker Model Runner locally, or Amazon Bedrock / OpenAI-compatible)
    llm_url: str = "http://model-runner.docker.internal/engines/v1"
    llm_model: str = "ai/gemma4:e2b"
    bedrock_api_key: str = ""

    embedding_url: str = "http://model-runner.docker.internal/engines/v1"
    embedding_model: str = "ai/embeddinggemma-2:740m"
    embedding_dim: int = 768

    # Storage & upload limits
    data_dir: str = "/app/data"
    max_upload_mb: int = 25

    # Security & session settings
    session_cookie_name: str = "cwyd_session"
    session_ttl_hours: int = 24
    cookie_secure: bool = False
    rate_limit_chat_per_min: int = 30
    rate_limit_upload_per_min: int = 20
    max_question_chars: int = 2000

    # Timeouts & generation context budgets
    llm_timeout_seconds: float = 90.0
    embedding_timeout_seconds: float = 30.0
    guard_timeout_seconds: float = 30.0
    max_history_messages: int = 8
    max_history_chars: int = 6000
    max_evidence_chars: int = 4500
    llm_temperature: float = 0.2

    # Guardrails
    guardrails_enabled: bool = True
    topical_guard_enabled: bool = False
    allowed_topics: str = (
        "greetings,uploaded documents,document question answering,document summarization,"
        "job descriptions,resumes,roles,skills,requirements,"
        "contracts,policies,reports,technical docs,citations"
    )

    # MLflow (Observability, Prompt Registry, Evaluation)
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "chat-with-your-docs"
    mlflow_public_url: str = "http://localhost:5000"
    mlflow_prompt_name: str = "chat-with-your-docs-assistant"
    mlflow_prompt_alias: str = "production"

    # CORS
    cors_origins: str = "http://localhost:3000"

    @property
    def llm_api_key(self) -> str:
        return self.bedrock_api_key.strip() or "docker-model-runner"

    @property
    def llm_base_url(self) -> str:
        return _normalize_model_url(self.llm_url)

    @property
    def embedding_base_url(self) -> str:
        return _normalize_model_url(self.embedding_url)

    @property
    def uploads_dir(self) -> Path:
        return Path(self.data_dir) / "uploads"

    @property
    def max_upload_bytes(self) -> int:
        return max(1, self.max_upload_mb) * 1024 * 1024


settings = Settings()
