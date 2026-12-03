"""
Ask every question in evals/urdu_check.json and write one report.

Usage (from the project root, server stopped or running, Ollama running):
    python -m scripts.urdu_check

Writes evals/results/urdu_check_<time>.md (answers + status) and
evals/results/urdu_check_<time>.log (full pipeline log). Nothing is
written to PostgreSQL or ChromaDB.
"""

import asyncio
import contextlib
import io
import json
import time
from datetime import datetime
from pathlib import Path

from app.rag.pipeline import rag_pipeline

BASE_DIR = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = BASE_DIR / "evals" / "urdu_check.json"
RESULTS_DIR = BASE_DIR / "evals" / "results"


def status_of(answer, language):
    if answer in (rag_pipeline.MISSING_MESSAGE, rag_pipeline.INVALID_MESSAGE):
        return "REFUSED"
    notes = rag_pipeline.TRANSLATION_FALLBACK_NOTE.values()
    if any(note.strip() in answer for note in notes):
        return "ENGLISH"
    if rag_pipeline._translation_matches(answer.split("\n\n")[0], language):
        return "TRANSLATED"
    return "CHECK"


async def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"urdu_check_{stamp}.md"
    log_path = RESULTS_DIR / f"urdu_check_{stamp}.log"
    rows = []
    with open(log_path, "w", encoding="utf-8") as log:
        for number, question in enumerate(questions, start=1):
            language = rag_pipeline._detect_language(question)
            print(f"[{number}/{len(questions)}] {question}", flush=True)
            buffer = io.StringIO()
            start = time.perf_counter()
            try:
                with contextlib.redirect_stdout(buffer):
                    answer = await rag_pipeline.generate(question, [])
            except Exception as error:
                answer = f"ERROR: {error}"
            seconds = time.perf_counter() - start
            log.write(f"\n===== Q{number}: {question}\n{buffer.getvalue()}")
            log.flush()
            status = "ERROR" if answer.startswith("ERROR:") else status_of(answer, language)
            rows.append((number, question, language, status, seconds, answer))
            print(f"    -> {status} ({seconds:.0f}s)", flush=True)

    counts = {}
    for row in rows:
        counts[row[3]] = counts.get(row[3], 0) + 1
    summary = " | ".join(f"{key}: {value}" for key, value in sorted(counts.items()))
    lines = [f"# Urdu check {stamp}", "", f"**{summary}** (out of {len(rows)})", ""]
    for number, question, language, status, seconds, answer in rows:
        lines += [
            f"## Q{number} [{status}] ({language}, {seconds:.0f}s)",
            f"**Question:** {question}",
            "",
            answer,
            "",
        ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{summary}\nReport: {report_path}\nLog: {log_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
