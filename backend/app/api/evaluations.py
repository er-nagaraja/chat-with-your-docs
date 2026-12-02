from fastapi import APIRouter, Request, Response
from app.core.security import resolve_or_create_session
from app.evaluation.runner import run_evaluation

router = APIRouter(prefix="/api/evaluations", tags=["evaluations"])


@router.get("")
def list_evaluations(request: Request, response: Response):
    resolve_or_create_session(request, response)
    runs = request.app.state.repo.list_evaluation_runs(limit=10)
    return {"runs": [r.model_dump() for r in runs]}


@router.post("/run", status_code=201)
def trigger_evaluation(request: Request, response: Response):
    resolve_or_create_session(request, response)
    summary = run_evaluation(
        repo=request.app.state.repo,
        embedder=request.app.state.embedder,
        use_llm=True,
    )
    return {"run": summary.model_dump()}
