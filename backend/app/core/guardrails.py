from dataclasses import dataclass, field
import re
import mlflow
from app.core.config import settings
from app.core.schemas import Citation

_NON_CITATION_RESPONSE_PHRASES = (
    "please ask a question",
    "ask me a question",
    "how can i help",
    "do not contain",
    "does not contain",
    "cannot find",
    "could not find",
    "not mentioned",
    "no information",
    "unable to answer",
)


def is_greeting_input(text: str) -> bool:
    normalized = re.sub(r"[^a-z\s]", "", text.strip().lower()).strip()
    return normalized in {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you",
    }


@dataclass
class VerificationResult:
    cleaned_text: str
    used_citations: list[Citation]
    verification_passed: bool
    warnings: list[str] = field(default_factory=list)


def validate_question_input(question: str) -> str:
    trimmed = question.strip()
    if not trimmed:
        raise ValueError("Question cannot be empty.")
    if len(trimmed) > settings.max_question_chars:
        raise ValueError(
            f"Question exceeds maximum length of {settings.max_question_chars} characters."
        )
    return trimmed


@mlflow.trace(name="verify_answer_citations")
def verify_answer_citations(
    answer_text: str,
    candidates: list[Citation],
) -> VerificationResult:
    """Validate inline [n] citations against retrieved PostgreSQL chunks."""
    if not candidates:
        return VerificationResult(
            cleaned_text=answer_text,
            used_citations=[],
            verification_passed=True,
            warnings=[],
        )

    by_index = {c.index: c for c in candidates}
    ordered: list[Citation] = []
    seen_valid: set[int] = set()
    invalid_indices: list[int] = []

    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer_text):
        for raw_num in group.split(","):
            num = int(raw_num.strip())
            if num in by_index:
                if num not in seen_valid:
                    seen_valid.add(num)
                    ordered.append(by_index[num])
            elif num not in invalid_indices:
                invalid_indices.append(num)

    warnings: list[str] = []
    cleaned = answer_text
    if invalid_indices:
        warnings.append(
            f"Removed ungrounded citation marker(s): {', '.join(f'[{i}]' for i in invalid_indices)}."
        )

        def _strip_invalid(match: re.Match[str]) -> str:
            nums = [int(s.strip()) for s in match.group(1).split(",")]
            valid = [str(n) for n in nums if n in by_index]
            return f"[{', '.join(valid)}]" if valid else ""

        cleaned = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", _strip_invalid, answer_text)

    if not ordered:
        lower_cleaned = cleaned.lower()
        if any(phrase in lower_cleaned for phrase in _NON_CITATION_RESPONSE_PHRASES):
            return VerificationResult(
                cleaned_text=cleaned,
                used_citations=[],
                verification_passed=len(invalid_indices) == 0,
                warnings=warnings,
            )

        # Model omitted explicit brackets on a factual answer; attach only the top-1 retrieved source.
        warnings.append("Model response omitted explicit citation brackets; linked top retrieved passage.")
        return VerificationResult(
            cleaned_text=cleaned,
            used_citations=[candidates[0]],
            verification_passed=len(invalid_indices) == 0,
            warnings=warnings,
        )

    return VerificationResult(
        cleaned_text=cleaned,
        used_citations=ordered,
        verification_passed=len(invalid_indices) == 0,
        warnings=warnings,
    )
