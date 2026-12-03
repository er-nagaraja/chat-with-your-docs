import asyncio
from contextlib import nullcontext
import json
import logging
import os
import re
import time
from uuid import uuid4
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
import mlflow
from openai import AsyncOpenAI
from app.core.config import settings
from app.guardrails import (
    is_greeting_input,
    validate_question_input,
    verify_answer_citations,
)
from app.core.schemas import ChatRequest, DiagnosticsInfo, GuardVerdictSummary, UIMessageIn
from app.core.security import resolve_or_create_session
from app.observability.logging import log_event, resolve_correlation_id
from app.observability.mlflow_setup import ensure_mlflow_ready

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])


_FOLLOWUP_REF_PATTERN = re.compile(
    r"\b(it|its|they|their|them|this|that|these|those|above|same|more|else|second|first|previous)\b",
    re.IGNORECASE,
)


def _extract_text(msg: UIMessageIn) -> str:
    if msg.parts:
        texts = [p.text for p in msg.parts if p.type == "text" and p.text]
        if texts:
            return "\n".join(texts).strip()
    return (msg.content or "").strip()


def _build_history_messages(
    messages: list[UIMessageIn],
    max_messages: int | None = None,
    max_chars: int | None = None,
) -> list[dict[str, str]]:
    """Keep the newest turns within message-count and character budgets."""
    msg_limit = max(1, max_messages if max_messages is not None else settings.max_history_messages)
    char_limit = max(1, max_chars if max_chars is not None else settings.max_history_chars)

    extracted: list[dict[str, str]] = []
    for m in messages[-msg_limit:]:
        text = _extract_text(m)
        if text:
            extracted.append({"role": m.role, "content": text})

    if not extracted:
        return []

    kept_reversed: list[dict[str, str]] = []
    used_chars = 0
    for item in reversed(extracted):
        content = item["content"]
        if not kept_reversed:
            if len(content) > char_limit:
                content = content[-char_limit:]
            kept_reversed.append({"role": item["role"], "content": content})
            used_chars += len(content)
            continue

        if used_chars + len(content) > char_limit:
            break
        kept_reversed.append(item)
        used_chars += len(content)

    kept_reversed.reverse()
    return kept_reversed


def _build_retrieval_query(question: str, history_messages: list[dict[str, str]]) -> str:
    """Include the prior user turn when a follow-up relies on earlier context."""
    prior_users = [
        m["content"]
        for m in history_messages[:-1]
        if m.get("role") == "user" and m.get("content")
    ]
    if not prior_users:
        return question

    words = question.split()
    is_short_or_referential = len(words) <= 6 or bool(_FOLLOWUP_REF_PATTERN.search(question))
    if not is_short_or_referential:
        return question

    prev_question = prior_users[-1].strip()[:200]
    if prev_question.lower() == question.lower():
        return question
    return f"{prev_question} {question}"


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.post("")
async def chat(body: ChatRequest, request: Request, response: Response):
    t_total_start = time.perf_counter()
    correlation_id = resolve_correlation_id(request)

    if not body.messages:
        raise HTTPException(status_code=400, detail="Messages array is required.")

    raw_question = ""
    for msg in reversed(body.messages):
        if msg.role == "user":
            raw_question = _extract_text(msg)
            if raw_question:
                break

    try:
        question = validate_question_input(raw_question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session_id = resolve_or_create_session(request, response)
    request.app.state.rate_limiter.check(
        f"chat:{session_id}", settings.rate_limit_chat_per_min
    )

    repo = request.app.state.repo
    rag_graph = request.app.state.rag_graph
    guardrail_service = request.app.state.guardrail_service
    mlflow_ready = ensure_mlflow_ready()

    conversation_id, conversation_title = repo.ensure_conversation(
        conversation_id=body.conversationId,
        session_id=session_id,
        first_question=question,
    )
    repo.append_conversation_message(
        conversation_id=conversation_id,
        session_id=session_id,
        role="user",
        text=question,
    )

    history_messages = _build_history_messages(body.messages)
    retrieval_query = _build_retrieval_query(question, history_messages)

    async def event_stream():
        message_id = f"msg_{uuid4().hex}"
        text_id = f"txt_{uuid4().hex}"
        collected_chunks: list[str] = []
        llm_failed = False
        error_category: str | None = None
        strategy = "guardrail-blocked"
        retrieval_ms = 0
        llm_ms = 0
        verify_ms = 0
        used_citations = []
        all_verdicts: list[GuardVerdictSummary] = []
        warnings: list[str] = []
        verification_passed = True
        mode_payload: dict[str, str] = {
            "mode": "docker-model-runner",
            "modelLabel": f"DMR · {settings.llm_model}",
        }

        yield _sse_event({"type": "start", "messageId": message_id})
        yield _sse_event(
            {
                "type": "data-conversation",
                "id": "conversation-info",
                "data": {
                    "conversationId": conversation_id,
                    "title": conversation_title,
                },
            }
        )

        span_cm = (
            mlflow.start_span(name="chat_turn")
            if mlflow_ready
            else nullcontext(None)
        )
        with span_cm as root_span:
            if root_span is not None:
                root_span.set_inputs(
                    {
                        "correlation_id": correlation_id,
                        "document_ids": body.documentIds or [],
                        "question_chars": len(question),
                    }
                )

            # 1. DeepEval Input Guards (Prompt Injection, Jailbreaking, Privacy, Topical, Toxicity, Code Injection)
            session_docs = repo.list_documents(session_id)
            scoped_doc_names = [
                d.name
                for d in session_docs
                if d.status == "ready"
                and (body.documentIds is None or d.id in body.documentIds)
            ]
            t_in_guard = time.perf_counter()
            input_passed, input_verdicts = await asyncio.to_thread(
                guardrail_service.check_input,
                question,
                scoped_doc_names,
            )
            in_guard_ms = int((time.perf_counter() - t_in_guard) * 1000)
            all_verdicts.extend(input_verdicts)

            if not input_passed:
                breached = [v for v in input_verdicts if not v.passed]
                breached_names = ", ".join(v.guardName for v in breached) or "Input Guard"
                warnings = [
                    f"Blocked by Input Guard ({v.guardName}): {v.reason or 'Policy violation'}"
                    for v in breached
                ]
                verification_passed = False
                verify_ms = in_guard_ms
                error_category = "InputGuardBreach"

                mode_payload = {
                    "mode": "guardrail-blocked",
                    "modelLabel": f"DMR · {settings.llm_model} (Blocked: {breached_names})",
                }
                yield _sse_event(
                    {
                        "type": "data-mode",
                        "id": "mode-info",
                        "data": mode_payload,
                    }
                )
                yield _sse_event({"type": "text-start", "id": text_id})
                refusal = (
                    f"I cannot process this request because it triggered an input safety guard "
                    f"(**{breached_names}**).\n\n"
                    "Please ask a safe, non-sensitive question related to your uploaded documents."
                )
                for token in re.split(r"(\s+)", refusal):
                    if token:
                        collected_chunks.append(token)
                        yield _sse_event(
                            {"type": "text-delta", "id": text_id, "delta": token}
                        )
                yield _sse_event({"type": "text-end", "id": text_id})
            else:
                # 2. Conversational greeting check or LangGraph Retrieval & Grounding Prompt Preparation
                conversational = is_greeting_input(question)
                if conversational:
                    citations = []
                    strategy = "conversational-greeting"
                    retrieval_ms = 0
                    sufficient = True
                    system_prompt = (
                        "You are a friendly, helpful Document Assistant. "
                        "Reply briefly and naturally to the user's greeting and invite them "
                        "to ask a question about their uploaded documents."
                    )
                    fallback_answer = ""
                else:
                    graph_callbacks = []
                    if os.getenv("CONFIDENT_API_KEY"):
                        try:
                            from deepeval.integrations.langchain import CallbackHandler

                            graph_callbacks.append(CallbackHandler())
                        except Exception:
                            pass

                    graph_result = await rag_graph.ainvoke(
                        {
                            "session_id": session_id,
                            "question": question,
                            "retrieval_query": retrieval_query,
                            "document_ids": body.documentIds,
                            "citations": [],
                            "strategy": "none",
                            "retrieval_ms": 0,
                            "sufficient": False,
                            "system_prompt": "",
                            "fallback_answer": "",
                        },
                        config={"callbacks": graph_callbacks} if graph_callbacks else None,
                    )

                    citations = graph_result["citations"]
                    strategy = graph_result["strategy"]
                    retrieval_ms = graph_result["retrieval_ms"]
                    sufficient = graph_result["sufficient"]
                    system_prompt = graph_result["system_prompt"]
                    fallback_answer = graph_result["fallback_answer"]

                mode_payload = {
                    "mode": "docker-model-runner",
                    "modelLabel": f"DMR · {settings.llm_model} ({strategy})",
                }
                yield _sse_event(
                    {
                        "type": "data-mode",
                        "id": "mode-info",
                        "data": mode_payload,
                    }
                )

                # 3. Buffer LLM response server-side so it is never shown before output verification
                t_llm_start = time.perf_counter()
                raw_answer = ""
                if not sufficient:
                    raw_answer = fallback_answer
                else:
                    shared_client = getattr(request.app.state, "llm_client", None)
                    temp_client: AsyncOpenAI | None = None
                    client = shared_client
                    if client is None:
                        temp_client = AsyncOpenAI(
                            api_key="docker-model-runner",
                            base_url=settings.dmr_llm_base_url,
                            timeout=settings.llm_timeout_seconds,
                        )
                        client = temp_client
                    try:
                        completion = await client.chat.completions.create(
                            model=settings.llm_model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                *history_messages,
                            ],
                            temperature=settings.llm_temperature,
                        )
                        raw_answer = (
                            (completion.choices[0].message.content or "").strip()
                            if completion.choices
                            else ""
                        )
                        if not raw_answer:
                            raw_answer = "I could not generate a response. Please try again."
                    except Exception as exc:
                        llm_failed = True
                        error_category = type(exc).__name__
                        raw_answer = (
                            f"Docker Model Runner request failed for `{settings.llm_model}`. "
                            "Verify Docker Model Runner is active and the model is pulled."
                        )
                    finally:
                        if temp_client is not None:
                            await temp_client.close()
                llm_ms = int((time.perf_counter() - t_llm_start) * 1000)

                # 4. Run Citation Verification & DeepEval Output Guards BEFORE emitting answer text
                t_verify_start = time.perf_counter()
                final_text = raw_answer
                if sufficient and not llm_failed:
                    citation_check = verify_answer_citations(raw_answer, citations)
                    used_citations = citation_check.used_citations
                    warnings.extend(citation_check.warnings)

                    output_passed, output_verdicts = await asyncio.to_thread(
                        guardrail_service.check_output,
                        user_input=question,
                        output_text=citation_check.cleaned_text,
                        citations=used_citations,
                        is_conversational=conversational,
                    )
                    all_verdicts.extend(output_verdicts)
                    breached_output = [v for v in output_verdicts if not v.passed]
                    for v in breached_output:
                        warnings.append(
                            f"Output Guard ({v.guardName}) flagged: {v.reason or 'Policy breach'}"
                        )
                    verification_passed = (
                        citation_check.verification_passed and output_passed
                    )
                    if not output_passed:
                        error_category = "OutputGuardBreach"
                        breached_names = ", ".join(v.guardName for v in breached_output) or "Output Guard"
                        used_citations = []
                        final_text = (
                            f"I cannot display the generated response because it failed output safety "
                            f"verification (**{breached_names}**).\n\n"
                            "Please rephrase your question or ask about another section of your documents."
                        )
                    else:
                        final_text = citation_check.cleaned_text
                else:
                    used_citations = []
                    verification_passed = not llm_failed
                verify_ms = in_guard_ms + int((time.perf_counter() - t_verify_start) * 1000)

                # 5. Stream the verified response to the user only after output guards finish
                collected_chunks = [final_text]
                yield _sse_event({"type": "text-start", "id": text_id})
                for token in re.split(r"(\s+)", final_text):
                    if await request.is_disconnected():
                        break
                    if token:
                        yield _sse_event(
                            {"type": "text-delta", "id": text_id, "delta": token}
                        )
                        await asyncio.sleep(0.008)
                yield _sse_event({"type": "text-end", "id": text_id})

                if used_citations:
                    yield _sse_event(
                        {
                            "type": "data-citations",
                            "id": "citations-list",
                            "data": [c.model_dump() for c in used_citations],
                        }
                    )

            if root_span is not None:
                root_span.set_outputs(
                    {
                        "strategy": strategy,
                        "used_citations": len(used_citations),
                        "verification_passed": verification_passed,
                        "guard_breaches": [v.guardName for v in all_verdicts if not v.passed],
                        "error_category": error_category,
                    }
                )

        total_ms = int((time.perf_counter() - t_total_start) * 1000)
        diagnostics = DiagnosticsInfo(
            correlationId=correlation_id,
            strategy=strategy,
            chunkCount=len(used_citations),
            retrievalMs=retrieval_ms,
            llmMs=llm_ms,
            verifyMs=verify_ms,
            totalMs=total_ms,
            verificationPassed=verification_passed,
            warnings=warnings,
            guardVerdicts=all_verdicts,
        )
        yield _sse_event(
            {
                "type": "data-diagnostics",
                "id": "diagnostics-info",
                "data": diagnostics.model_dump(),
            }
        )

        final_assistant_text = "".join(collected_chunks).strip()
        if final_assistant_text:
            repo.append_conversation_message(
                conversation_id=conversation_id,
                session_id=session_id,
                role="assistant",
                text=final_assistant_text,
                citations=used_citations,
                diagnostics=diagnostics,
                mode=mode_payload,
            )

        log_event(
            logger,
            "chat_completed",
            correlation_id=correlation_id,
            session_id=session_id[:8],
            strategy=strategy,
            used_citations=len(used_citations),
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            verify_ms=verify_ms,
            total_ms=total_ms,
            verification_passed=verification_passed,
            guard_count=len(all_verdicts),
            error_category=error_category,
        )

        yield _sse_event({"type": "finish"})
        yield "data: [DONE]\n\n"

    stream_headers = {
        "x-vercel-ai-ui-message-stream": "v1",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Correlation-ID": correlation_id,
    }
    set_cookie_header = response.headers.get("set-cookie")
    if set_cookie_header:
        stream_headers["Set-Cookie"] = set_cookie_header

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
