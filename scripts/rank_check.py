"""
Where do the expected documents land after reranking? No answer is
generated, so this takes about 5 seconds per case.

For each case in an eval set it runs the pipeline's search and rerank
steps and prints the expected document's rank, and whether it reaches
the 12 candidates sent to evidence selection with 0-3 slots kept for
hadith (see RAGPipeline._reserve_hadith).

With --select it also runs the pipeline's own search and evidence
selection steps (one LLM call per case, ~10 s) and lists the passages
that would be sent to answer generation.

Usage (from the project root, Ollama running):
    python -m scripts.rank_check                       # mixed eval
    python -m scripts.rank_check --eval-file evals/seekers_eval.json
    python -m scripts.rank_check --select --only mx-strong mx-mother
"""

import argparse
import asyncio
import contextlib
import io
import json
import os
import time
from pathlib import Path

from scripts.run_eval import document_ref, matches_expected
from app.rag.attempt import Attempt, Finished
from app.rag.pipeline import rag_pipeline
from app.rag.reranker import rag_reranker
from app.rag.retriever import rag_retriever

RESERVES = (0, 1, 2, 3)


async def check(case, ref_type):
    p = rag_pipeline
    query = await p._build_retrieval_query(case["question"], case.get("history", []))
    general = rag_retriever.is_clearly_general_question(query)
    documents, _ = await p._retrieve_with_definition_expansion(
        query, case.get("madhhab"), general
    )
    documents = p._consolidate_record_chunks(documents)
    ranked = await rag_reranker.rerank(query, documents, limit=len(documents))

    def is_expected(document):
        return matches_expected(document_ref(document, ref_type), case, ref_type)

    rank = next((i + 1 for i, d in enumerate(ranked) if is_expected(d)), None)
    pool = p.EVIDENCE_CANDIDATE_POOL
    in_pool = {
        n: any(is_expected(d) for d in p._reserve_hadith(ranked, pool, n, log=False))
        for n in RESERVES
    }
    hadith_ranks = [i + 1 for i, d in enumerate(ranked) if not p._is_record_passage(d)]
    return rank, in_pool, hadith_ranks[:3]


async def selected(case, ref_type):
    """Passages the pipeline would send to answer generation."""
    p = rag_pipeline
    query = await p._build_retrieval_query(case["question"], case.get("history", []))
    attempt = Attempt(
        question=case["question"],
        conversation_history=case.get("history", []),
        madhhab=case.get("madhhab"),
        retry_mode=False,
        previous_attempt=None,
        response_language="english",
        retrieval_query=query,
        general_question=rag_retriever.is_clearly_general_question(query),
        pipeline_start=time.perf_counter(),
    )
    try:
        await p._find_candidates(attempt)
        await p._choose_passages(attempt)
    except Finished as finished:
        return f"refused: {finished.reply[:60]}", []
    rows = []
    for passage in attempt.passages:
        document = passage["document"]
        rows.append((
            "*" if matches_expected(document_ref(document, ref_type), case, ref_type) else " ",
            "fatwa " if p._is_record_passage(document) else "hadith",
            str(document.get("id") or ""),
            " ".join(str(document.get("content") or "").split())[:70],
        ))
    return f"primary record: {attempt.primary_record_id or '-'}", rows


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", type=Path, default=Path("evals/mixed_eval.json"))
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--select", action="store_true",
                        help="Also show the passages chosen by evidence selection")
    args = parser.parse_args()

    eval_set = json.loads(args.eval_file.read_text(encoding="utf-8"))
    ref_type = eval_set.get("ref_type", "bukhari")
    if eval_set.get("source_id") is not None:
        os.environ["RAG_TEST_SOURCE_ID"] = str(eval_set["source_id"])
    else:
        os.environ.pop("RAG_TEST_SOURCE_ID", None)
    cases = [
        c for c in eval_set["cases"]
        if (c.get("expected_doc_ids") or c.get("expected_refs"))
        and (not args.only or c["id"] in args.only)
    ]

    rows = []
    for case in cases:
        # Hide the pipeline's own log lines.
        with contextlib.redirect_stdout(io.StringIO()):
            rows.append((case, *await check(case, ref_type)))

    header = f"{'case':28} {'category':10} {'rank':>5}  " + "  ".join(
        f"res={n}" for n in RESERVES
    ) + "  first hadith ranks"
    print(header)
    print("-" * len(header))
    for case, rank, in_pool, hadith_ranks in rows:
        marks = "  ".join(f"{'yes' if in_pool[n] else ' - ':>5}" for n in RESERVES)
        print(
            f"{case['id'][:28]:28} {str(case.get('category', ''))[:10]:10} "
            f"{rank or '-':>5}  {marks}  {hadith_ranks}"
        )
    if args.select:
        print("\nPassages sent to answer generation (* = expected document):")
        for case in cases:
            with contextlib.redirect_stdout(io.StringIO()):
                note, picked = await selected(case, ref_type)
            print(f"\n{case['id']}: {case['question']}  [{note}]")
            for mark, kind, doc_id, text in picked:
                print(f"  {mark} {kind} {doc_id[:34]:34} {text}")
    print()
    for n in RESERVES:
        hits = sum(1 for _, _, in_pool, _ in rows if in_pool[n])
        print(f"reserve={n}: expected document in the 12 candidates for {hits}/{len(rows)} cases")


if __name__ == "__main__":
    asyncio.run(main())
