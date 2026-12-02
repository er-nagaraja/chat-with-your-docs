from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from uuid import uuid4
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from app.core.config import settings
from app.core.security import (
    resolve_or_create_session,
    safe_upload_path,
    sha256_bytes,
    validate_upload_magic_bytes,
)
from app.ingestion.parser import parse_file_bytes
from app.observability.logging import log_event, resolve_correlation_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("")
def list_documents(request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    repo = request.app.state.repo
    return {"documents": [doc.model_dump() for doc in repo.list_documents(session_id)]}


@router.post("", status_code=201)
async def upload_documents(
    request: Request,
    response: Response,
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
):
    t_start = time.perf_counter()
    correlation_id = resolve_correlation_id(request)
    response.headers["X-Correlation-ID"] = correlation_id

    session_id = resolve_or_create_session(request, response)
    request.app.state.rate_limiter.check(
        f"upload:{session_id}", settings.rate_limit_upload_per_min
    )

    repo = request.app.state.repo
    embedder = request.app.state.embedder

    incoming: list[UploadFile] = []
    if files:
        incoming.extend(files)
    if file:
        incoming.append(file)

    if not incoming:
        raise HTTPException(status_code=400, detail="No files provided.")

    uploaded_summaries = []

    for upload in incoming:
        doc_id = str(uuid4())
        payload = await upload.read()

        try:
            parsed = parse_file_bytes(
                doc_id=doc_id,
                raw_filename=upload.filename,
                payload=payload,
                max_bytes=settings.max_upload_bytes,
            )
            validate_upload_magic_bytes(parsed.ext, payload)
            stored_path = safe_upload_path(settings.uploads_dir, doc_id, parsed.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        stored_path.write_bytes(payload)
        embeddings = embedder.embed_texts([c.text for c in parsed.chunks]) if parsed.chunks else []
        status = "ready" if parsed.chunks else "error"

        summary = repo.create_document(
            doc_id=doc_id,
            session_id=session_id,
            name=parsed.filename,
            mime_type=upload.content_type or "application/octet-stream",
            size_bytes=len(payload),
            sha256=sha256_bytes(payload),
            uploaded_at=datetime.now(timezone.utc),
            status=status,
            page_count=parsed.page_count,
            line_count=parsed.line_count,
            content=parsed.content,
            pages=parsed.pages,
            file_path=str(stored_path),
            chunks=parsed.chunks,
            embeddings=embeddings,
            embedding_model=settings.embedding_model,
            error=parsed.error,
        )
        uploaded_summaries.append(summary.model_dump())

    total_ms = int((time.perf_counter() - t_start) * 1000)
    repo.record_trace(
        correlation_id=correlation_id,
        session_id=session_id,
        endpoint="/api/documents",
        retrieval_strategy="ingestion",
        chunk_count=sum(d["chunkCount"] for d in uploaded_summaries),
        model_id=settings.embedding_model,
        retrieval_ms=0,
        llm_ms=0,
        verify_ms=0,
        total_ms=total_ms,
        verification_passed=True,
    )
    log_event(
        logger,
        "documents_uploaded",
        correlation_id=correlation_id,
        session_id=session_id[:8],
        file_count=len(uploaded_summaries),
        total_ms=total_ms,
    )

    return {"documents": uploaded_summaries}


@router.get("/{doc_id}")
def get_document_summary(doc_id: str, request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    summary = request.app.state.repo.get_summary(session_id, doc_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": summary.model_dump()}


@router.get("/{doc_id}/content")
def get_document_content(doc_id: str, request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    content = request.app.state.repo.get_content(session_id, doc_id)
    if not content:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": content.model_dump()}


@router.delete("/{doc_id}")
def delete_document(doc_id: str, request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    deleted, file_path = request.app.state.repo.delete_document(session_id, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    if file_path:
        path = Path(file_path)
        if path.exists():
            path.unlink(missing_ok=True)

    return {"deleted": True, "id": doc_id}
