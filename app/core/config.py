
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_test_source_id(value) -> int | None:
    """Empty means all sources; otherwise a positive whole number."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("RAG_TEST_SOURCE_ID must be a positive whole number")
    if isinstance(value, int):
        source_id = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if not text.isdigit():
            raise ValueError(
                "RAG_TEST_SOURCE_ID must be a positive whole number "
                f"or empty, got {text!r}"
            )
        source_id = int(text)
    if source_id <= 0:
        raise ValueError("RAG_TEST_SOURCE_ID must be positive")
    return source_id


class Settings(BaseSettings):
    APP_NAME: str = "Islamic AI Assistant API"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"

    LLM_BASE_URL: str
    LLM_MODEL: str

    # Ollama context window (project-specific)
    OLLAMA_NUM_CTX: int = 8192

    # Embedding model
    EMBEDDING_MODEL: str = "nomic-embed-text"

    # ChromaDB folder (relative to the project root, or absolute). A store
    # built with another embedding model is kept in its own folder, e.g.
    # CHROMA_DIR=chroma_data_bge_m3 with EMBEDDING_MODEL=bge-m3.
    CHROMA_DIR: str = "chroma_data"

    # Optional model used only to translate verified answers into Urdu /
    # Roman Urdu (e.g. gemma3:4b). Empty = use LLM_MODEL.
    TRANSLATION_MODEL: str | None = None
    # Roman Urdu: translate to Urdu script first, then transliterate.
    ROMAN_URDU_VIA_URDU: bool = False
    # "indictrans2": translate answers to Urdu with IndicTrans2 instead of
    # the chat model (Roman Urdu = IndicTrans2 Urdu, then Roman letters).
    URDU_TRANSLATOR: str | None = None
    INDICTRANS_DEVICE: str = "cpu"
    # Python of the separate IndicTrans2 venv (transformers 4.x), e.g.
    # venv_indictrans\Scripts\python.exe; relative to the project folder.
    INDICTRANS_PYTHON: str | None = None
    # Back-translation check: CrossEncoder score of (English answer,
    # Urdu translated back to English); below this, English is shown.
    INDICTRANS_MIN_SCORE: float = 0.5

    # Reranker: "keyword" or "cross_encoder"
    RERANKER: str = "keyword"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_DEVICE: str | None = None
    # Passages scoring below this are treated as not relevant
    RERANK_MIN_SCORE: float = 0.0

    DATABASE_URL: str

    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 30

    # Restrict retrieval to one source (testing). Empty = all sources.
    RAG_TEST_SOURCE_ID: int | None = None

    # POST /sources/{id}/ingest is blocked unless this is true.
    ENABLE_SOURCE_INGESTION: bool = False

    @field_validator("RAG_TEST_SOURCE_ID", mode="before")
    @classmethod
    def _parse_test_source_id(cls, value):
        return parse_test_source_id(value)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
