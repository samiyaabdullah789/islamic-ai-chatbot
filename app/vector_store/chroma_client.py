import chromadb
from pathlib import Path

from app.core.config import settings

BASE_DIR = Path(__file__).resolve().parents[2]
CHROMA_PATH = Path(settings.CHROMA_DIR)
if not CHROMA_PATH.is_absolute():
    CHROMA_PATH = BASE_DIR / CHROMA_PATH


def _model_name(name):
    """"bge-m3:latest" and "bge-m3" are the same model."""
    name = str(name or "").strip().casefold()
    return name[:-len(":latest")] if name.endswith(":latest") else name


def check_embedding_model(collection):
    """A store answers only queries embedded with the model that built it.

    Stores built by scripts/reembed_store.py record their model. The
    original store has no record and is assumed to be nomic-embed-text.
    """
    metadata = collection.metadata or {}
    built_with = metadata.get("embedding_model")
    if built_with is None:
        # Nothing is written here: the server never changes a store.
        if collection.count() == 0:
            return
        if _model_name(settings.EMBEDDING_MODEL).startswith("nomic-embed-text"):
            return
        built_with = "nomic-embed-text (original store)"
    if _model_name(built_with) != _model_name(settings.EMBEDDING_MODEL):
        raise RuntimeError(
            f"ChromaDB folder '{CHROMA_PATH}' (collection '{collection.name}') "
            f"was built with '{built_with}', but EMBEDDING_MODEL is "
            f"'{settings.EMBEDDING_MODEL}'. Set CHROMA_DIR and "
            "EMBEDDING_MODEL in .env to a matching pair."
        )


class ChromaClient:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PATH)
        )

        # Existing collection: preserve all old RAG data
        self.collection = self.client.get_or_create_collection(
            name="islamic_knowledge"
        )

        # New collection: question-based Q&A retrieval
        self.qa_collection = self.client.get_or_create_collection(
            name="islamic_qa_questions"
        )
        check_embedding_model(self.collection)
        check_embedding_model(self.qa_collection)
        print(
            f"[CHROMA] Folder: {CHROMA_PATH} | embedding model: "
            f"{settings.EMBEDDING_MODEL}",
            flush=True,
        )


chroma_client = ChromaClient()
