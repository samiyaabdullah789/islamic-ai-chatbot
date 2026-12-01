from fastapi import APIRouter, HTTPException, Query, status

from app.vector_store.chroma_store import chroma_store


router = APIRouter(
    prefix="/references",
    tags=["References"],
)

# Sahih al-Bukhari is source 1; its document IDs are
# source-1-v{volume}-b{book}-h{number} (see bukhari_ingestion.py).
BUKHARI_SOURCE_ID = 1


# -----------------------------------
# GET - Hadith text for a citation popup (read-only)
# -----------------------------------

@router.get("/hadith")
def get_hadith(
    volume: int = Query(..., ge=1),
    book: int = Query(..., ge=1),
    number: int = Query(..., ge=1),
):
    document_id = (
        f"source-{BUKHARI_SOURCE_ID}"
        f"-v{volume}-b{book}-h{number}"
    )

    result = chroma_store.collection.get(
        ids=[document_id],
        include=["documents", "metadatas"],
    )

    documents = result.get("documents") or []

    if not documents or not str(documents[0] or "").strip():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hadith not found",
        )

    metadata = (result.get("metadatas") or [{}])[0] or {}

    return {
        "source_name": metadata.get("source_name") or "Sahih al-Bukhari",
        "volume": volume,
        "book": book,
        "hadith_number": number,
        "narrator": metadata.get("narrator") or "",
        "text": str(documents[0]).strip(),
    }
