import json
import logging
from typing import Any
from uuid import uuid4
from fastapi import Request

REDACTED_KEYS = {
    "authorization",
    "cookie",
    "token",
    "token_hash",
    "api_key",
    "password",
    "content",
    "prompt",
    "system_prompt",
    "snippet",
    "raw_text",
}


def configure_structured_logging() -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    else:
        root.setLevel(logging.INFO)


def resolve_correlation_id(request: Request) -> str:
    header_val = (request.headers.get("x-correlation-id") or "").strip()
    if header_val and len(header_val) <= 64:
        return header_val
    return str(uuid4())


def sanitize_log_fields(fields: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, val in fields.items():
        if key.lower() in REDACTED_KEYS:
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = val
    return cleaned


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    payload = {"event": event, **sanitize_log_fields(fields)}
    logger.info(json.dumps(payload, default=str))
