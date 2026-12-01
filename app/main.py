import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.router import api_router
from app.core.config import settings


STATIC_DIR = Path(__file__).parent / "static"


async def _warm_up() -> None:
    """Load slow components once at startup so the first chat request
    does not pay for them. Answers are unchanged; any failure is only
    logged and the component loads on first use as before."""
    from app.embeddings.ollama_embeddings import embedding_service
    from app.rag.bm25_index import bm25_index
    from app.rag.reranker import rag_reranker

    total_start = time.perf_counter()

    # 1. CrossEncoder model (about 10-30 s on first load).
    load_model = getattr(rag_reranker, "_load_model", None)
    if load_model is not None:
        try:
            await asyncio.to_thread(load_model)
        except Exception as error:
            print(f"[WARMUP] CrossEncoder load failed: {error}", flush=True)

    # 2. BM25 index over all ChromaDB documents (about 5-7 s).
    try:
        await asyncio.to_thread(bm25_index.refresh)
    except Exception as error:
        print(f"[WARMUP] BM25 index failed: {error}", flush=True)

    # 3. Book references of fatwa records, read from the JSON sources.
    try:
        from app.rag.record_references import record_references
        await asyncio.to_thread(record_references.load)
    except Exception as error:
        print(f"[WARMUP] Record references failed: {error}", flush=True)

    # 4. Ollama: load the embedding model and the chat model into memory.
    try:
        await embedding_service.embed(["warm up"])
    except Exception as error:
        print(f"[WARMUP] Embedding model failed: {error}", flush=True)

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            response = await client.post(
                settings.LLM_BASE_URL.rstrip("/") + "/api/chat",
                json={
                    "model": settings.LLM_MODEL,
                    "messages": [],
                    "keep_alive": "30m",
                },
            )
            response.raise_for_status()
    except Exception as error:
        print(f"[WARMUP] Chat model load failed: {error}", flush=True)

    print(
        f"[WARMUP] Startup warm-up finished in "
        f"{time.perf_counter() - total_start:.2f}s",
        flush=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _warm_up()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.include_router(
    api_router,
    prefix=settings.API_PREFIX,
)


# Local testing UI for the chatbot
@app.get("/", include_in_schema=False)
def chat_ui():
    return FileResponse(STATIC_DIR / "chat.html")
