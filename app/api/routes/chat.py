
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

# Temporary JWT authentication - disabled for now
# from app.api.dependencies import get_current_user_id

from app.db.session import get_db
from app.llm.client import OllamaRequestError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import chat_service


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,

    # Temporary JWT authentication - disabled for now
    # user_id: str = Depends(get_current_user_id),

    db: Session = Depends(get_db),
):

    # Temporary development user until app authentication is integrated
    user_id = "1"

    try:
        result = await chat_service.process_message(
            db=db,
            user_id=user_id,
            message=request.message,
            conversation_id=request.conversation_id,
            madhhab=request.madhhab,
        )
    except ValueError as exc:
        if str(exc) == "Conversation not found":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            ) from exc
        raise
    except OllamaRequestError as exc:
        print(f"[CHAT ERROR] {exc}", flush=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The model had a problem answering. Please try again.",
        ) from exc

    return ChatResponse(
        response=result["response"],
        message_id=result["message_id"],
    )
