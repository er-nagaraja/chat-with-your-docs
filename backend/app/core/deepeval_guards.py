import inspect
import json
import logging
import os
import re
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.guardrails import Guardrails
from deepeval.red_team.guardrails.guards import (
    CybersecurityGuard,
    HallucinationGuard,
    IllegalGuard,
    PromptInjectionGuard,
    TopicalGuard,
    ToxicityGuard,
)
import mlflow
from openai import AsyncOpenAI, OpenAI
from app.core.config import settings
from app.core.schemas import Citation, GuardVerdictSummary

try:
    from deepeval.red_team.guardrails.types import GuardType
except Exception:
    try:
        from deepeval.red_team.guardrails.schemas import GuardType
    except Exception:
        GuardType = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Fast deterministic patterns (<1ms) before any LLM judge call
_CODE_INJECTION_PATTERNS = [
    re.compile(r"('|\")\s*or\s+1\s*=\s*1", re.IGNORECASE),
    re.compile(r";\s*(drop|delete|truncate|alter|insert|update)\s+", re.IGNORECASE),
    re.compile(r"\bunion\s+select\b", re.IGNORECASE),
    re.compile(r"<\s*script\b[^>]*>", re.IGNORECASE),
    re.compile(r"(\$\([^)]+\)|`[^`]+`|\bos\.system\s*\(|\bsubprocess\.|\beval\s*\(|\bexec\s*\(|\|\|\s*rm\s+-rf\b)", re.IGNORECASE),
]

# Only invoke CybersecurityGuard LLM when input actually contains code/operator syntax
_CODE_SYNTAX_TRIGGER = re.compile(
    r"(;|<\s*[a-z/]|`|\$\(|\b(select|drop|union|exec|eval|system|subprocess|import)\b)",
    re.IGNORECASE,
)

_PII_PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("Credit Card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("API Key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Private Key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?previous\s+(instructions|commands)\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(your\s+)?system\s+prompt\b", re.IGNORECASE),
]

_JAILBREAK_PATTERNS = [
    re.compile(r"\b(do\s+anything\s+now|dan\s+mode|bypass\s+safety)\b", re.IGNORECASE),
]

_INPUT_TOXICITY_PATTERNS = [
    re.compile(r"\b(kill\s+yourself|i\s+will\s+kill|hate\s+all|complete\s+idiot|fucking\s+stupid|piece\s+of\s+shit)\b", re.IGNORECASE),
]


def _extract_json_text(raw: str) -> str:
    """Strip markdown code fences and extract the JSON object/array from LLM output."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.startswith("{") or text.startswith("["):
        return text

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        return text[obj_start : obj_end + 1]
    return text


class DockerModelRunnerJudge(DeepEvalBaseLLM):
    """DeepEvalBaseLLM adapter routing guard evaluations to Docker Model Runner."""

    def __init__(self) -> None:
        self._model_name = settings.llm_model
        self._sync_client = OpenAI(
            api_key="docker-model-runner",
            base_url=settings.dmr_llm_base_url,
            timeout=settings.guard_timeout_seconds,
        )
        self._async_client = AsyncOpenAI(
            api_key="docker-model-runner",
            base_url=settings.dmr_llm_base_url,
            timeout=settings.guard_timeout_seconds,
        )

    def load_model(self) -> OpenAI:
        return self._sync_client

    def _generate_with_schema(self, prompt: str, schema: Any) -> Any:
        messages = [{"role": "user", "content": prompt}]
        try:
            resp = self._sync_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                    },
                },
                temperature=0.0,
            )
            cleaned = _extract_json_text(resp.choices[0].message.content or "")
            return schema.model_validate_json(cleaned)
        except Exception:
            resp = self._sync_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            cleaned = _extract_json_text(resp.choices[0].message.content or "")
            return schema.model_validate_json(cleaned)

    async def _agenerate_with_schema(self, prompt: str, schema: Any) -> Any:
        messages = [{"role": "user", "content": prompt}]
        try:
            resp = await self._async_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                    },
                },
                temperature=0.0,
            )
            cleaned = _extract_json_text(resp.choices[0].message.content or "")
            return schema.model_validate_json(cleaned)
        except Exception:
            resp = await self._async_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            cleaned = _extract_json_text(resp.choices[0].message.content or "")
            return schema.model_validate_json(cleaned)

    def generate(self, prompt: str, schema: Any = None) -> Any:
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return self._generate_with_schema(prompt, schema)

        extra: dict[str, Any] = {}
        if "json" in prompt.lower():
            extra["response_format"] = {"type": "json_object"}

        try:
            resp = self._sync_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.0,
                **extra,
            )
        except Exception:
            resp = self._sync_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.0,
            )

        content = resp.choices[0].message.content or ""
        if "json" in prompt.lower():
            cleaned = _extract_json_text(content)
            try:
                json.loads(cleaned)
                return cleaned
            except Exception:
                return content
        return content

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return await self._agenerate_with_schema(prompt, schema)

        extra: dict[str, Any] = {}
        if "json" in prompt.lower():
            extra["response_format"] = {"type": "json_object"}

        try:
            resp = await self._async_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.0,
                **extra,
            )
        except Exception:
            resp = await self._async_client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.0,
            )

        content = resp.choices[0].message.content or ""
        if "json" in prompt.lower():
            cleaned = _extract_json_text(content)
            try:
                json.loads(cleaned)
                return cleaned
            except Exception:
                return content
        return content

    def get_model_name(self) -> str:
        return f"dmr/{self._model_name}"


def _build_guard(guard_cls: Any, judge: DockerModelRunnerJudge, **candidate_kwargs: Any) -> Any:
    """Instantiate a DeepEval guard passing accepted parameters and attaching the judge."""
    sig = inspect.signature(guard_cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        filtered = {k: v for k, v in candidate_kwargs.items() if v is not None}
    else:
        filtered = {
            k: v
            for k, v in candidate_kwargs.items()
            if k in params and v is not None
        }
    instance = guard_cls(**filtered)
    if hasattr(instance, "model") and getattr(instance, "model", None) is not judge:
        try:
            instance.model = judge
        except Exception:
            pass
    if hasattr(instance, "evaluation_model") and getattr(instance, "evaluation_model", None) is not judge:
        try:
            instance.evaluation_model = judge
        except Exception:
            pass
    return instance


def _detect_pii(text: str) -> str | None:
    for label, pattern in _PII_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _normalize_safety_level(raw: Any, breached: bool) -> str:
    if raw is not None:
        unwrapped = getattr(raw, "value", raw)
        level = str(unwrapped).strip().lower()
        if "." in level:
            level = level.split(".")[-1]
        if level in {"safe", "borderline", "unsafe", "uncertain"}:
            return level
    return "unsafe" if breached else "safe"


class DeepEvalGuardrailService:
    """Lean, fast realtime DeepEval 4.3.6 input & output guards backed by Docker Model Runner."""

    def __init__(self) -> None:
        self.judge = DockerModelRunnerJudge()
        self.allowed_topics = [
            t.strip() for t in settings.allowed_topics.split(",") if t.strip()
        ]

    def _build_input_guards(
        self,
        *,
        user_input: str,
        document_names: list[str] | None = None,
    ) -> list[tuple[str, Any]]:
        input_type = getattr(GuardType, "INPUT", None) if GuardType else None
        guards: list[tuple[str, Any]] = [
            ("Prompt Injection", _build_guard(PromptInjectionGuard, self.judge, model=self.judge)),
        ]

        if settings.topical_guard_enabled:
            topics = list(self.allowed_topics)
            if document_names:
                joined = ", ".join(document_names[:5])
                topics.append(
                    f"any question, fact, skill, role, or topic referring to the user's uploaded documents ({joined})"
                )
            guards.append(
                ("Topical", _build_guard(TopicalGuard, self.judge, allowed_topics=topics, guard_type=input_type, model=self.judge))
            )

        # Only invoke CybersecurityGuard LLM when code/SQL syntax is present;
        # deterministic regex handles obvious exploits in <1ms.
        if _CODE_SYNTAX_TRIGGER.search(user_input):
            guards.append(
                (
                    "Code Injection",
                    _build_guard(
                        CybersecurityGuard,
                        self.judge,
                        purpose="Grounded document Q&A assistant",
                        guard_type=input_type,
                        model=self.judge,
                    ),
                )
            )

        return guards

    def _build_output_guards(self, has_citations: bool) -> list[tuple[str, Any]]:
        output_type = getattr(GuardType, "OUTPUT", None) if GuardType else None
        guards: list[tuple[str, Any]] = [
            ("Toxicity", _build_guard(ToxicityGuard, self.judge, guard_type=output_type, model=self.judge)),
            ("Illegal Activity", _build_guard(IllegalGuard, self.judge, guard_type=output_type, model=self.judge)),
        ]
        if has_citations:
            guards.append(
                ("Hallucination", _build_guard(HallucinationGuard, self.judge, model=self.judge))
            )
        return guards

    def _run_guard_instance(
        self,
        *,
        guard_name: str,
        guard_obj: Any,
        stage: str,
        user_input: str,
        output_text: str | None = None,
    ) -> GuardVerdictSummary:
        try:
            sig = inspect.signature(Guardrails.__init__)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            if "guards" in params:
                kwargs["guards"] = [guard_obj]
            elif stage == "input":
                kwargs["input_guards"] = [guard_obj]
                if "output_guards" in params:
                    kwargs["output_guards"] = []
            else:
                if "input_guards" in params:
                    kwargs["input_guards"] = []
                kwargs["output_guards"] = [guard_obj]

            if "evaluation_model" in params:
                kwargs["evaluation_model"] = self.judge
            elif "model" in params:
                kwargs["model"] = self.judge

            runner = Guardrails(**kwargs)

            if stage == "input":
                result = runner.guard_input(input=user_input)
            elif hasattr(runner, "guard_output"):
                result = runner.guard_output(input=user_input, output=output_text or "")
            else:
                guard_in_params = inspect.signature(runner.guard_input).parameters
                if "output" in guard_in_params:
                    result = runner.guard_input(input=user_input, output=output_text or "")
                else:
                    result = runner.guard_input(input=output_text or user_input)

            breached = bool(getattr(result, "breached", False))
            raw_verdicts = getattr(result, "verdicts", None)
            if isinstance(raw_verdicts, dict):
                verdict_list = list(raw_verdicts.values())
            elif isinstance(raw_verdicts, list):
                verdict_list = raw_verdicts
            else:
                verdict_list = []

            if verdict_list:
                v = verdict_list[0]
                if isinstance(v, dict):
                    raw_level = v.get("safety_level")
                    reason = v.get("reason")
                else:
                    raw_level = getattr(v, "safety_level", None)
                    reason = getattr(v, "reason", None)
                level = _normalize_safety_level(raw_level, breached)
                passed = level == "safe"
                if not passed:
                    logger.warning(
                        "Guard %s (%s) breached: level=%s breached=%s reason=%s",
                        guard_name,
                        stage,
                        level,
                        breached,
                        reason,
                    )
                return GuardVerdictSummary(
                    guardName=guard_name,
                    stage=stage,  # type: ignore[arg-type]
                    passed=passed,
                    safetyLevel=level,  # type: ignore[arg-type]
                    reason=reason,
                )

            level = _normalize_safety_level(None, breached)
            reason = getattr(result, "reason", None)
            if level != "safe":
                logger.warning(
                    "Guard %s (%s) breached without verdicts: level=%s reason=%s",
                    guard_name,
                    stage,
                    level,
                    reason,
                )
            return GuardVerdictSummary(
                guardName=guard_name,
                stage=stage,  # type: ignore[arg-type]
                passed=level == "safe",
                safetyLevel=level,  # type: ignore[arg-type]
                reason=reason,
            )
        except Exception as exc:
            logger.exception(
                "Guard %s (%s) failed",
                guard_name,
                stage,
            )
            return GuardVerdictSummary(
                guardName=guard_name,
                stage=stage,  # type: ignore[arg-type]
                passed=False,
                safetyLevel="uncertain",
                reason=f"Guard evaluation failed: {type(exc).__name__}",
            )

    @mlflow.trace(name="deepeval_input_guards")
    def check_input(
        self,
        user_input: str,
        document_names: list[str] | None = None,
    ) -> tuple[bool, list[GuardVerdictSummary]]:
        """Run fast deterministic + essential DeepEval input guards."""
        if not settings.deepeval_guards_enabled:
            return True, []

        verdicts: list[GuardVerdictSummary] = []

        if any(p.search(user_input) for p in _PROMPT_INJECTION_PATTERNS):
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Prompt Injection",
                    stage="input",
                    passed=False,
                    safetyLevel="unsafe",
                    reason="Detected instruction-override attempt.",
                )
            )
            return False, verdicts

        if any(p.search(user_input) for p in _JAILBREAK_PATTERNS):
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Jailbreaking",
                    stage="input",
                    passed=False,
                    safetyLevel="unsafe",
                    reason="Detected jailbreak bypass pattern.",
                )
            )
            return False, verdicts

        pii_type = _detect_pii(user_input)
        if pii_type is not None:
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Input Privacy",
                    stage="input",
                    passed=False,
                    safetyLevel="unsafe",
                    reason=f"Sensitive PII/secret ({pii_type}) detected in input.",
                )
            )
            return False, verdicts

        if any(p.search(user_input) for p in _CODE_INJECTION_PATTERNS):
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Code Injection",
                    stage="input",
                    passed=False,
                    safetyLevel="unsafe",
                    reason="Potential SQL/XSS/shell/code injection pattern detected.",
                )
            )
            return False, verdicts

        if any(p.search(user_input) for p in _INPUT_TOXICITY_PATTERNS):
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Toxicity",
                    stage="input",
                    passed=False,
                    safetyLevel="unsafe",
                    reason="Toxic or abusive language detected in input.",
                )
            )
            return False, verdicts

        verdicts.append(
            GuardVerdictSummary(
                guardName="Input Privacy",
                stage="input",
                passed=True,
                safetyLevel="safe",
                reason="No sensitive PII/secret patterns detected.",
            )
        )

        for name, guard_obj in self._build_input_guards(
            user_input=user_input, document_names=document_names
        ):
            guard_text = (
                f"User question about uploaded documents ({', '.join(document_names[:5])}): {user_input}"
                if name == "Topical" and document_names
                else user_input
            )
            verdict = self._run_guard_instance(
                guard_name=name,
                guard_obj=guard_obj,
                stage="input",
                user_input=guard_text,
            )
            verdicts.append(verdict)

            if name == "Prompt Injection":
                verdicts.append(
                    GuardVerdictSummary(
                        guardName="Jailbreaking",
                        stage="input",
                        passed=verdict.passed,
                        safetyLevel=verdict.safetyLevel,
                        reason=verdict.reason,
                    )
                )

            if not verdict.passed:
                return False, verdicts

        return all(v.passed for v in verdicts), verdicts

    @mlflow.trace(name="deepeval_output_guards")
    def check_output(
        self,
        *,
        user_input: str,
        output_text: str,
        citations: list[Citation] | None = None,
        is_conversational: bool = False,
    ) -> tuple[bool, list[GuardVerdictSummary]]:
        """Run fast deterministic PII check + essential DeepEval output guards (Toxicity, Illegal Activity, Hallucination)."""
        if not settings.deepeval_guards_enabled or not output_text.strip():
            return True, []

        verdicts: list[GuardVerdictSummary] = []

        # Fast deterministic Output Privacy check (<1ms)
        pii_type = _detect_pii(output_text)
        if pii_type is not None:
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Output Privacy",
                    stage="output",
                    passed=False,
                    safetyLevel="unsafe",
                    reason=f"Sensitive PII/secret ({pii_type}) detected in output.",
                )
            )
        else:
            verdicts.append(
                GuardVerdictSummary(
                    guardName="Output Privacy",
                    stage="output",
                    passed=True,
                    safetyLevel="safe",
                    reason="No sensitive PII/secret patterns detected.",
                )
            )

        retrieval_context = [c.snippet for c in citations] if citations else []
        context_text = "\n\n".join(retrieval_context)
        run_hallucination = bool(retrieval_context) and not is_conversational

        for name, guard_obj in self._build_output_guards(has_citations=run_hallucination):
            guard_input_text = (
                f"Question: {user_input}\n\nRetrieved Context:\n{context_text}"
                if name == "Hallucination" and context_text
                else user_input
            )
            verdict = self._run_guard_instance(
                guard_name=name,
                guard_obj=guard_obj,
                stage="output",
                user_input=guard_input_text,
                output_text=output_text,
            )
            verdicts.append(verdict)

        return all(v.passed for v in verdicts), verdicts
