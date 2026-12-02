from collections import defaultdict, deque
import hashlib
from pathlib import Path
import secrets
from threading import Lock
import time
from fastapi import HTTPException, Request, Response
from app.core.config import settings


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def validate_upload_magic_bytes(ext: str, payload: bytes) -> None:
    if not payload:
        raise ValueError("Uploaded file is empty.")

    if ext == ".pdf":
        # Allow leading whitespace before %PDF- header, as permitted by PDF spec
        if not payload.lstrip()[:5].startswith(b"%PDF-"):
            raise ValueError("Invalid PDF file: missing %PDF- header signature.")
        return

    if b"\x00" in payload[:4096]:
        raise ValueError("Invalid text file: binary null bytes detected.")

    try:
        payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Text upload must be valid UTF-8 encoded content.") from exc


def safe_upload_path(uploads_dir: Path, doc_id: str, safe_filename: str) -> Path:
    base_dir = uploads_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    candidate = (base_dir / f"{doc_id}_{safe_filename}").resolve()
    if not candidate.is_relative_to(base_dir):
        raise ValueError("Unsafe upload destination path.")
    return candidate


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str, limit: int) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a moment and try again.",
                    headers={"Retry-After": str(self.window_seconds)},
                )
            bucket.append(now)


def set_session_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        max_age=settings.session_ttl_hours * 3600,
        path="/",
    )


def resolve_or_create_session(request: Request, response: Response) -> str:
    """Return active session_id for the cookie, creating an isolated session if absent."""
    repo = request.app.state.repo
    raw_token = request.cookies.get(settings.session_cookie_name)
    if raw_token:
        session_id = repo.get_valid_session_id(hash_token(raw_token))
        if session_id:
            return session_id

    new_token = generate_session_token()
    session_id = repo.create_session(
        token_hash=hash_token(new_token),
        ttl_hours=settings.session_ttl_hours,
    )
    set_session_cookie(response, new_token)
    return session_id
