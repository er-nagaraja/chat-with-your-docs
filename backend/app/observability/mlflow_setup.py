import logging
import mlflow
from app.core.config import settings

logger = logging.getLogger(__name__)

_mlflow_enabled = False


def is_mlflow_enabled() -> bool:
    return _mlflow_enabled


def init_mlflow() -> bool:
    """Configure MLflow tracking URI, experiment, and GenAI autologging."""
    global _mlflow_enabled
    uri = settings.mlflow_tracking_uri.strip()
    if not uri:
        _mlflow_enabled = False
        return False

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        if hasattr(mlflow, "tracing") and hasattr(mlflow.tracing, "enable"):
            mlflow.tracing.enable()
        mlflow.openai.autolog()
        mlflow.langchain.autolog()
        _mlflow_enabled = True
        logger.info(
            "MLflow tracing initialized (uri=%s, experiment=%s)",
            uri,
            settings.mlflow_experiment_name,
        )
        return True
    except Exception as exc:
        _mlflow_enabled = False
        logger.warning("MLflow initialization skipped (%s): %s", uri, exc)
        return False


def ensure_mlflow_ready() -> bool:
    """Lazily retry MLflow initialization if startup raced with the MLflow server."""
    if _mlflow_enabled:
        return True
    if not settings.mlflow_tracking_uri.strip():
        return False
    return init_mlflow()
