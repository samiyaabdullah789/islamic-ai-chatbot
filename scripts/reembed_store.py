"""Copy the ChromaDB store into a new folder with vectors from another
embedding model (e.g. bge-m3).

The source folder is only read. Every document keeps its ID, text and
metadata; only the embedding changes, so eval doc IDs stay valid.
Safe to stop and run again: documents already in the target are skipped.

Usage (from the project root, with the server stopped or running):
    set PYTHONPATH=%CD%
    python scripts/reembed_store.py --target chroma_data_bge_m3 --model bge-m3

Then in .env:
    CHROMA_DIR=chroma_data_bge_m3
    EMBEDDING_MODEL=bge-m3
To go back, remove those two lines (or set chroma_data / nomic-embed-text).
"""
import argparse
import sys
import time
from pathlib import Path

import chromadb
import httpx

from app.core.config import settings

BASE_DIR = Path(__file__).resolve().parents[1]


def folder(value):
    path = Path(value)
    return (path if path.is_absolute() else BASE_DIR / path).resolve()


def collection_names(client):
    names = []
    for item in client.list_collections():
        names.append(item if isinstance(item, str) else item.name)
    return names


def embed(http, model, texts):
    for attempt in range(1, 4):
        try:
            response = http.post(
                settings.LLM_BASE_URL.rstrip("/") + "/api/embed",
                json={"model": model, "input": texts, "keep_alive": "30m"},
            )
            response.raise_for_status()
            vectors = response.json().get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise ValueError("wrong number of vectors returned")
            return vectors
        except Exception as error:
            if attempt == 3:
                raise
            print(f"  embed failed ({error}); retrying in 5s", flush=True)
            time.sleep(5)


def copy_collection(source, target_client, name, model, http, batch, page):
    old = source.get_collection(name)
    total = old.count()
    new = target_client.get_or_create_collection(
        name=name, metadata={"embedding_model": model}
    )
    recorded = (new.metadata or {}).get("embedding_model")
    if recorded and recorded != model:
        sys.exit(f"Target collection '{name}' was built with '{recorded}', not '{model}'.")
    print(f"[{name}] {total} documents in source, {new.count()} already in target", flush=True)
    if total == 0:
        return 0, 0
    done = skipped = 0
    start = time.perf_counter()
    for offset in range(0, total, page):
        rows = old.get(offset=offset, limit=page, include=["documents", "metadatas"])
        ids = rows["ids"]
        present = set(new.get(ids=ids, include=[])["ids"]) if ids else set()
        for i in range(0, len(ids), batch):
            part = [
                j for j in range(i, min(i + batch, len(ids)))
                if ids[j] not in present
            ]
            skipped += min(i + batch, len(ids)) - i - len(part)
            if not part:
                continue
            texts = [rows["documents"][j] or "" for j in part]
            vectors = embed(http, model, texts)
            new.upsert(
                ids=[ids[j] for j in part],
                documents=texts,
                metadatas=[rows["metadatas"][j] for j in part],
                embeddings=vectors,
            )
            done += len(part)
        elapsed = time.perf_counter() - start
        print(
            f"[{name}] {min(offset + page, total)}/{total} read | "
            f"embedded {done} | skipped {skipped} | {elapsed:.0f}s",
            flush=True,
        )
    return done, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", default="chroma_data")
    parser.add_argument("--target", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--page", type=int, default=500)
    args = parser.parse_args()

    source_path, target_path = folder(args.source), folder(args.target)
    if source_path == target_path:
        sys.exit("Target must be a different folder from the source.")
    if not source_path.is_dir():
        sys.exit(f"Source folder not found: {source_path}")
    print(f"Source (read only): {source_path}", flush=True)
    print(f"Target: {target_path}", flush=True)
    print(f"Embedding model: {args.model}", flush=True)

    http = httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0))
    probe = embed(http, args.model, ["test"])
    print(f"Vector size: {len(probe[0])}", flush=True)

    source = chromadb.PersistentClient(path=str(source_path))
    target = chromadb.PersistentClient(path=str(target_path))
    ok = True
    for name in collection_names(source):
        copy_collection(source, target, name, args.model, http, args.batch, args.page)
        old_count = source.get_collection(name).count()
        new_count = target.get_collection(name).count()
        match = "OK" if old_count == new_count else "MISMATCH"
        ok &= old_count == new_count
        print(f"[{name}] source {old_count} | target {new_count} | {match}", flush=True)
    print("DONE: all collections copied." if ok else "NOT COMPLETE: run the script again.", flush=True)


if __name__ == "__main__":
    main()
