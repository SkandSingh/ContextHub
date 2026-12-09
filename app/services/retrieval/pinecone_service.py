from __future__ import annotations

from functools import lru_cache
from typing import Any

import logfire
from pinecone import Pinecone
from pinecone.errors.exceptions import NotFoundError

from app.config import settings
from app.services.retrieval.embeddings import embed_query

UPSERT_BATCH_SIZE = 50


@lru_cache(maxsize=1)
def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=settings.PINECONE_API_KEY.get_secret_value())


@lru_cache(maxsize=1)
def get_pinecone_index() -> Any:
    """Return the configured Pinecone index using its production host URL."""
    return get_pinecone_client().Index(host=settings.PINECONE_INDEX_HOST)


def clear_pinecone_index() -> None:
    """Delete all vectors from the configured index without deleting the index."""
    try:
        get_pinecone_index().delete(delete_all=True)
    except NotFoundError:
        # Pinecone returns 404 when its default namespace has no records yet.
        # Treat that response as an already-empty index.
        return


def get_index_stats() -> Any:
    """Return Pinecone's current index statistics for ingestion validation."""
    return get_pinecone_index().describe_index_stats()


def upsert_vectors(vectors: list[tuple[str, list[float], dict[str, Any]]]) -> None:
    """Upsert externally generated Gemini embeddings and their document metadata."""
    for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
        get_pinecone_index().upsert(
            vectors=vectors[start : start + UPSERT_BATCH_SIZE]
        )


def search_enterprise_knowledge(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Search the Pinecone index using a Gemini query embedding."""
    try:
        response = get_pinecone_index().query(
            vector=embed_query(query),
            top_k=limit,
            include_metadata=True,
        )

        results: list[dict[str, Any]] = []
        for match in response.matches:
            metadata = match.metadata or {}
            results.append(
                {
                    "content": metadata.get("text", ""),
                    "source": metadata.get("source", "Unknown"),
                    "score": match.score,
                }
            )

        return results
    except Exception as exc:
        error = str(exc).lower()
        if "dimension" in error or "vector" in error:
            logfire.error(
                "Pinecone vector dimension mismatch: ensure the index uses "
                "3072 dimensions and re-ingest with Gemini embeddings."
            )
        else:
            logfire.error(f"Pinecone search failed: {exc}")
        return []
