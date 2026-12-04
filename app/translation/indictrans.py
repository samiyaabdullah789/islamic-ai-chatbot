"""English <-> Urdu with IndicTrans2 (ai4bharat, MIT licence).

A dedicated translation model: it only translates, it does not add
content the way a chat model does. The model code needs transformers
4.x, so it runs in its own small venv (INDICTRANS_PYTHON, e.g.
venv_indictrans\\Scripts\\python.exe) as a worker process,
app/translation/indictrans_worker.py. The worker is started on first
use and kept running; the models load once inside it.

Without INDICTRANS_PYTHON the worker code runs in this process (only
works if this venv's transformers can load IndicTrans2).
"""

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from app.core.config import settings

WORKER = Path(__file__).resolve().with_name("indictrans_worker.py")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_SECONDS = 300  # first call downloads/loads the models

_lock = threading.Lock()
_process = None
_replies = None


def _python_path():
    path = Path(settings.INDICTRANS_PYTHON)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _start():
    global _process, _replies
    python = _python_path()
    if not python.exists():
        raise RuntimeError(f"INDICTRANS_PYTHON not found: {python}")
    device = settings.INDICTRANS_DEVICE or "cpu"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    _process = subprocess.Popen(
        [str(python), str(WORKER), "--device", device],
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,  # worker logs show in this console
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    _replies = queue.Queue()
    process, replies = _process, _replies

    def read():
        for line in process.stdout:
            replies.put(line)
        replies.put(None)  # worker exited

    threading.Thread(target=read, daemon=True).start()
    print(f"[INDICTRANS] Started worker: {python} (device={device})", flush=True)


def _stop():
    global _process
    if _process is not None:
        try:
            _process.kill()
        except Exception:
            pass
    _process = None


def _call(op, text):
    with _lock:
        if _process is None or _process.poll() is not None:
            _start()
        start = time.perf_counter()
        try:
            _process.stdin.write(json.dumps({"op": op, "text": text}, ensure_ascii=True) + "\n")
            _process.stdin.flush()
            line = _replies.get(timeout=TIMEOUT_SECONDS)
        except queue.Empty:
            _stop()
            raise RuntimeError(f"IndicTrans2 worker timed out after {TIMEOUT_SECONDS}s")
        except OSError as error:
            _stop()
            raise RuntimeError(f"IndicTrans2 worker pipe failed: {error}")
        if line is None:
            _stop()
            raise RuntimeError("IndicTrans2 worker exited (see the log above)")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f"IndicTrans2 worker: {reply.get('error')}")
        print(f"[INDICTRANS] {op} in {time.perf_counter() - start:.2f}s", flush=True)
        return reply["text"]


def _local():
    from app.translation import indictrans_worker

    indictrans_worker.DEVICE = settings.INDICTRANS_DEVICE or "cpu"
    return indictrans_worker


def to_urdu(text):
    """English text -> Urdu script, sentence by sentence, lines kept."""
    if settings.INDICTRANS_PYTHON:
        return _call("to_urdu", text)
    return _local().to_urdu(text)


def to_english(urdu_text):
    """Urdu script -> English (for the back-translation check)."""
    if settings.INDICTRANS_PYTHON:
        return _call("to_english", urdu_text)
    return _local().to_english(urdu_text)
