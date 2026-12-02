from fastapi import APIRouter, Request, Response
from app.core.schemas import ObservabilitySummaryResponse
from app.core.security import resolve_or_create_session

router = APIRouter(prefix="/api/observability", tags=["observability"])


@router.get("/summary", response_model=ObservabilitySummaryResponse)
def get_summary(request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    total, pass_rate, p50, p95, traces = request.app.state.repo.get_observability_summary(
        session_id=session_id, limit=30
    )
    return ObservabilitySummaryResponse(
        totalRequests=total,
        verificationPassRate=pass_rate,
        latencyP50Ms=p50,
        latencyP95Ms=p95,
        recentTraces=traces,
    )
