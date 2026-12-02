from fastapi import APIRouter, HTTPException, Request, Response
from app.core.security import resolve_or_create_session

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get("")
def list_conversations(request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    conversations = request.app.state.repo.list_conversations(session_id)
    return {"conversations": [c.model_dump() for c in conversations]}


@router.get("/{conversation_id}")
def get_conversation(conversation_id: str, request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    detail = request.app.state.repo.get_conversation_detail(
        session_id, conversation_id
    )
    if not detail:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    summary, messages = detail
    return {
        "conversation": summary.model_dump(),
        "messages": [m.model_dump() for m in messages],
    }


@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: str, request: Request, response: Response):
    session_id = resolve_or_create_session(request, response)
    deleted = request.app.state.repo.delete_conversation(session_id, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "id": conversation_id}
