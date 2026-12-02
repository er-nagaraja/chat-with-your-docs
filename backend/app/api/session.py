from fastapi import APIRouter, Request, Response
from app.core.security import resolve_or_create_session

router = APIRouter(prefix="/api/session", tags=["session"])


@router.post("")
def init_session(request: Request, response: Response):
    resolve_or_create_session(request, response)
    return {"sessionActive": True}
