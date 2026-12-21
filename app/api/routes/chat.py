import asyncio
import json
import traceback

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

# Temporary JWT authentication - disabled for now
# from app.api.dependencies import get_current_user_id

from app.db.session import SessionLocal, get_db
from app.llm.client import OllamaRequestError
from app.rag import progress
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


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Same as /chat, but sends progress while the answer is prepared.

    The body is newline-delimited JSON, one event per line:
      {"type": "status", "text": "Searching the sources..."}
      {"type": "answer", "response": "...", "message_id": 12}
      {"type": "error", "detail": "..."}
    """

    # Temporary development user until app authentication is integrated
    user_id = "1"
    events: asyncio.Queue = asyncio.Queue()

    async def run():
        # The session is opened here, not with Depends(get_db): the
        # request's dependencies may close before the stream ends.
        db = SessionLocal()
        try:
            with progress.listen(
                lambda text: events.put_nowait({"type": "status", "text": text})
            ):
                result = await chat_service.process_message(
                    db=db,
                    user_id=user_id,
                    message=request.message,
                    conversation_id=request.conversation_id,
                    madhhab=request.madhhab,
                )
            events.put_nowait({
                "type": "answer",
                "response": result["response"],
                "message_id": result["message_id"],
            })
        except ValueError as exc:
            detail = (
                "Conversation not found"
                if str(exc) == "Conversation not found"
                else "The request could not be answered."
            )
            print(f"[CHAT ERROR] {exc}", flush=True)
            events.put_nowait({"type": "error", "detail": detail})
        except OllamaRequestError as exc:
            print(f"[CHAT ERROR] {exc}", flush=True)
            events.put_nowait({
                "type": "error",
                "detail": "The model had a problem answering. Please try again.",
            })
        except Exception:
            traceback.print_exc()
            events.put_nowait({
                "type": "error",
                "detail": "Something went wrong. Please try again.",
            })
        finally:
            db.close()
            events.put_nowait(None)

    async def stream():
        task = asyncio.create_task(run())
        try:
            while (event := await events.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            # The browser went away: stop the pipeline instead of keeping
            # the GPU busy for an answer nobody will read.
            if not task.done():
                task.cancel()

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
