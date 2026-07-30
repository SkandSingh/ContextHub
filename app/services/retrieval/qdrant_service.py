import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embeddings import embed_query


# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY.get_secret_value()
)

def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a high-precision search in the enterprise knowledge base.
    Uses the modern query_points interface.
    """
    try:
        query_vector = embed_query(query)

        # Using query_points - the modern standard for Qdrant
        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True # JSON
        )

        results = []

        for res in response.points:
            payload = res.payload or {}

            results.append({
                "content": payload.get("text", ""),
                "source": payload.get("source", "Unknown"),
                "score": res.score
            })

        return results
    except Exception as e:
        err = str(e).lower()
        if "dimension error" in err or "vector dimension" in err:
            logfire.error(
                "Qdrant dimension mismatch: query embeddings don't match "
                "indexed vectors. Ensure GEMINI_API_KEY is set (3072-dim) "
                "or re-ingest with the active embedding model."
            )
        else:
            logfire.error(f"Qdrant Search Failed: {e}")
        return []
