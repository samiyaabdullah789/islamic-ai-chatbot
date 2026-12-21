"""Progress updates from the RAG pipeline to a listening request.

The pipeline calls report("Searching the sources...") at each step. When a
streaming chat request is listening (see listen), the text is passed to it;
otherwise (evals, the plain /chat endpoint) nothing happens.
"""

from contextlib import contextmanager
from contextvars import ContextVar


_listener = ContextVar("rag_progress_listener", default=None)


def report(text: str) -> None:
    listener = _listener.get()
    if listener is None:
        return
    try:
        listener(text)
    except Exception as error:
        # A progress update must never break the answer itself.
        print(f"[PROGRESS] Listener failed: {error}", flush=True)


@contextmanager
def listen(callback):
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)
