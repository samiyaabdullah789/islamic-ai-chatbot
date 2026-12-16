"""
Quick regression check for refactoring: a few cases from each eval set,
compared answer-by-answer with a saved baseline.

Usage (from the project root, Ollama running, server may be stopped):
    python -m scripts.smoke_eval --save-baseline   # once, before changes
    python -m scripts.smoke_eval                   # after each change

LLM calls use temperature 0, so a change that only moves code around
should give the same status and the same answer text for every case.
Urdu and Roman Urdu wording may drift (IndicTrans2 is not fully
repeatable), so for those only a status change counts. Any difference
is listed; the exit code is 1 if something changed.

Writes evals/results/<time>-smoke.json, and with --save-baseline also
evals/results/smoke_baseline.json. Nothing is written to PostgreSQL.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from difflib import SequenceMatcher

from scripts.run_eval import BASE_DIR, RESULTS_DIR, print_result, run_case

EVALS_DIR = BASE_DIR / "evals"
BASELINE_FILE = RESULTS_DIR / "smoke_baseline.json"
TRANSLATED = {"urdu", "roman_urdu"}

# Chosen to cover each path: English / Roman Urdu / Urdu, follow-up,
# refusal, madhhab, single-source and all-source retrieval, plus the
# known failures (speech-en, braids-ghusl, nails-ru, mx-strong).
SMOKE_CASES = {
    "bukhari_eval.json": [
        "intentions-en",
        "anger-en",
        "speech-en",
        "intentions-ru",
        "pillars-ur",
        "fasting-followup",
        "bitcoin",
    ],
    "seekers_eval.json": [
        "witr-status-en",
        "braids-ghusl",
        "nails-ru",
    ],
    "mixed_eval.json": [
        "mx-strong",
        "mx-blood-test-fast",
        "mx-menses-quran-shafii",
        "mx-world-cup",
    ],
}


def load_cases():
    for file_name, case_ids in SMOKE_CASES.items():
        eval_set = json.loads((EVALS_DIR / file_name).read_text(encoding="utf-8"))
        by_id = {case["id"]: case for case in eval_set["cases"]}

        missing = [case_id for case_id in case_ids if case_id not in by_id]
        if missing:
            raise SystemExit(f"{file_name}: unknown case IDs {missing}")

        for case_id in case_ids:
            yield file_name, eval_set, by_id[case_id]


def compare(results: list[dict], baseline: list[dict]) -> int:
    old_by_key = {(r["eval_file"], r["id"]): r for r in baseline}
    changed = 0

    print("\n" + "=" * 60)
    print("COMPARED WITH BASELINE")
    print("=" * 60)

    for result in results:
        key = (result["eval_file"], result["id"])
        old = old_by_key.get(key)

        if old is None:
            print(f"[NEW      ] {result['id']}")
            continue

        new_answer = result.get("answer") or result.get("error") or ""
        old_answer = old.get("answer") or old.get("error") or ""

        if result["status"] == old["status"] and new_answer == old_answer:
            print(f"[SAME     ] {result['id']}")
            continue

        if new_answer == old_answer:
            # Same answer, scored differently: the scoring changed, not the bot.
            print(f"[RESCORED ] {result['id']}  same answer, status {old['status']} -> {result['status']}")
            continue

        similarity = SequenceMatcher(None, old_answer, new_answer).ratio()
        language = (result.get("metrics") or {}).get("expected_language")

        # IndicTrans2 on the GPU is not fully repeatable (its placeholder
        # retry can take a different path), so Urdu and Roman Urdu wording
        # can drift between identical runs. Only a status change counts.
        if result["status"] == old["status"] and language in TRANSLATED:
            print(f"[DRIFT    ] {result['id']}  same status, wording {similarity:.0%} similar (translation)")
            continue

        changed += 1
        print(
            f"[CHANGED  ] {result['id']}  status {old['status']} -> {result['status']}"
            f"  text similarity {similarity:.0%}"
        )
        print(f"             before: {old_answer[:200]!r}")
        print(f"             after:  {new_answer[:200]!r}")

    total = len(results)
    print(f"\nSame: {total - changed}/{total}   Changed: {changed}/{total}")
    return changed


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save this run as the baseline later runs are compared with",
    )
    args = parser.parse_args()

    cases = list(load_cases())
    print(f"Running {len(cases)} smoke cases...\n")

    results = []

    for file_name, eval_set, case in cases:
        # The retriever reads RAG_TEST_SOURCE_ID on every call.
        if eval_set.get("source_id") is not None:
            os.environ["RAG_TEST_SOURCE_ID"] = str(eval_set["source_id"])
        else:
            os.environ.pop("RAG_TEST_SOURCE_ID", None)

        ref_type = eval_set.get("ref_type", "bukhari")
        result = await run_case(case, verbose=False, ref_type=ref_type)
        result["eval_file"] = file_name
        print_result(result)
        results.append(result)

    passed = sum(r["status"] == "PASS" for r in results)
    seconds = sum(r.get("answer_seconds", r["seconds"]) for r in results)
    print(f"\nPASS: {passed}/{len(results)}   Average answer time: {seconds / len(results):.1f}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False)
    result_file = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-smoke.json"
    result_file.write_text(text, encoding="utf-8")
    print(f"Results saved to: {result_file.relative_to(BASE_DIR)}")

    if args.save_baseline:
        BASELINE_FILE.write_text(text, encoding="utf-8")
        print(f"Baseline saved to: {BASELINE_FILE.relative_to(BASE_DIR)}")
        return

    if not BASELINE_FILE.exists():
        print("No baseline yet: run again with --save-baseline first.")
        return

    baseline = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    if compare(results, baseline):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
