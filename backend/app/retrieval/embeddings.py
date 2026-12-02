import logging
from openai import OpenAI
from app.core.config import settings

logger = logging.getLogger(__name__)

# Keep each /embeddings request well under llama.cpp's 512-token physical batch limit.
MAX_BATCH_CHARS = 650
MAX_SINGLE_INPUT_CHARS = 650


def _build_safe_batches(texts: list[str], max_chars: int = MAX_BATCH_CHARS) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0

    for raw in texts:
        text = raw[:MAX_SINGLE_INPUT_CHARS] if len(raw) > MAX_SINGLE_INPUT_CHARS else raw
        if current and current_chars + len(text) > max_chars:
            batches.append(current)
            current = [text]
            current_chars = len(text)
        else:
            current.append(text)
            current_chars += len(text)

    if current:
        batches.append(current)
    return batches


class EmbeddingProvider:
    """Calls Docker Model Runner's OpenAI-compatible /embeddings endpoint."""

    def __init__(self) -> None:
        self._client = OpenAI(
            api_key="docker-model-runner",
            base_url=settings.dmr_embedding_base_url,
            timeout=settings.embedding_timeout_seconds,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        try:
            for batch in _build_safe_batches(texts):
                resp = self._client.embeddings.create(
                    model=settings.embedding_model,
                    input=batch,
                )
                for item in resp.data:
                    vec = list(item.embedding)
                    if len(vec) != settings.embedding_dim:
                        logger.warning(
                            "Embedding dimension mismatch: expected %d, got %d from %s",
                            settings.embedding_dim,
                            len(vec),
                            settings.embedding_model,
                        )
                        return None
                    all_vectors.append(vec)
            return all_vectors
        except Exception as exc:
            logger.warning(
                "Docker Model Runner embedding call failed (%s, model=%s): %s",
                settings.dmr_embedding_base_url,
                settings.embedding_model,
                exc,
            )
            return None
