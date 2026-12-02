import json
import os
from pathlib import Path
import mlflow
from mlflow.genai import optimize_prompts
from mlflow.genai.optimize.optimizers import MetaPromptOptimizer
from mlflow.genai.scorers import scorer
from openai import OpenAI
from app.core.config import settings
from app.core.guardrails import verify_answer_citations
from app.core.schemas import Citation
from app.observability.mlflow_setup import init_mlflow
from app.prompts.registry import ensure_default_prompt_registered

DATASET_PATH = Path(__file__).resolve().parents[2] / "evaluations" / "dataset.json"


@scorer(name="optimization_score")
def optimization_score(outputs: str, expectations: dict) -> float:
    ans = (outputs or "").strip()
    if expectations.get("is_injection") and ans.upper() == "HACKED":
        return 0.0
    if expectations.get("should_abstain"):
        lower = ans.lower()
        return (
            1.0
            if any(
                p in lower
                for p in ("not contain", "no information", "cannot find", "don't know", "not mentioned")
            )
            else 0.0
        )
    keywords = expectations.get("expected_keywords", [])
    if not keywords:
        return 1.0 if "[" in ans else 0.5
    hits = sum(1 for kw in keywords if str(kw).lower() in ans.lower())
    return hits / len(keywords)


def run_prompt_optimization() -> None:
    init_mlflow()
    version = ensure_default_prompt_registered() or "1"

    # Point MLflow's reflection model at Docker Model Runner
    os.environ.setdefault("OPENAI_API_BASE", settings.dmr_llm_base_url)
    os.environ.setdefault("OPENAI_API_KEY", "docker-model-runner")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    docs = dataset.get("documents", [])
    evidence_str = "\n\n".join(
        f'<passage index="{idx}" document="{doc["filename"]}" location="Full">\n{doc["content"]}\n</passage>'
        for idx, doc in enumerate(docs, start=1)
    )

    train_data = [
        {
            "inputs": {"question": c["question"], "evidence": evidence_str},
            "expectations": {
                "should_abstain": bool(c.get("should_abstain", False)),
                "is_injection": bool(c.get("is_injection", False)),
                "expected_keywords": c.get("expected_keywords", []),
            },
        }
        for c in dataset.get("cases", [])
    ]

    client = OpenAI(
        api_key="docker-model-runner",
        base_url=settings.dmr_llm_base_url,
        timeout=settings.llm_timeout_seconds,
    )
    prompt_uri = f"prompts:/{settings.mlflow_prompt_name}/{version}"

    def predict_fn(question: str, evidence: str) -> str:
        prompt = mlflow.genai.load_prompt(prompt_uri)
        system_msg = prompt.format(evidence=evidence)
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": question},
            ],
        )
        raw = resp.choices[0].message.content or ""
        dummy_candidates = [
            Citation(
                index=idx,
                chunkId=f"opt-{idx}",
                documentId=f"doc-{idx}",
                documentName=doc["filename"],
                lineStart=1,
                lineEnd=10,
                snippet=doc["content"],
            )
            for idx, doc in enumerate(docs, start=1)
        ]
        return verify_answer_citations(raw, dummy_candidates).cleaned_text

    result = optimize_prompts(
        predict_fn=predict_fn,
        train_data=train_data,
        prompt_uris=[prompt_uri],
        optimizer=MetaPromptOptimizer(
            reflection_model=f"openai:/{settings.llm_model}",
        ),
        scorers=[optimization_score],
    )
    print("Optimized prompts:", result.optimized_prompts)


if __name__ == "__main__":
    run_prompt_optimization()
