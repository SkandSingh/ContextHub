from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

import logfire

from app.config import settings

if TYPE_CHECKING:
    from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings

BATCH_SIZE = 50
_GEMINI_DIM = 3072

_active_model: GoogleGenerativeAIEmbeddings | None = None
_model_type: str | None = None


def _rate_limit_delay(error: Exception, attempt: int) -> int:
    """Honor Gemini's requested retry window when it is included in an error."""
    message = str(error)
    retry_after = re.search(r"retry_delay\s*\{\s*seconds:\s*(\d+)", message)
    if retry_after:
        return max(2 ** attempt, int(retry_after.group(1)) + 1)
    return 2 ** attempt


def _is_long_quota_exhaustion(error: Exception) -> bool:
    """Avoid sleeping for hours when a daily quota has been exhausted."""
    message = str(error).lower()
    return "per day limit exceeded" in message or "requestsperday" in message


def _create_gemini_embeddings() -> GoogleGenerativeAIEmbeddings:
    from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2-preview",
        google_api_key=settings.GEMINI_API_KEY.get_secret_value(),
    )


def _probe_gemini() -> GoogleGenerativeAIEmbeddings:
    """Try one embed call to verify Gemini is reachable."""
    model = _create_gemini_embeddings()

    model.embed_query("probe")

    logfire.info(
        "Gemini embeddings ready (gemini-embedding-2-preview, 3072 dim)."
    )
    return model


def _raise_fallback_unavailable(exc: Exception) -> None:
    """Explain why the sentence-transformers fallback is no longer loaded."""
    logfire.error(
        f"Gemini embeddings unavailable: {exc}. The 768-dim "
        "sentence-transformers fallback is incompatible with the 3072-dim "
        "Pinecone index indexed via Gemini, so it will not be loaded. "
        "Set a valid GEMINI_API_KEY."
    )
    raise RuntimeError(
        "Gemini embeddings are unavailable and the 768-dim "
        "sentence-transformers fallback was removed because it is "
        "incompatible with the 3072-dim Pinecone index. "
        "Set a valid GEMINI_API_KEY."
    ) from exc


def _init() -> None:
    global _active_model, _model_type

    if _active_model is not None:
        return

    try:
        _active_model = _probe_gemini()
        _model_type = "gemini"
    except Exception as e:
        _raise_fallback_unavailable(e)


def get_embedding_dim() -> int:
    """Return the embedding dimension of the active model."""
    _init()
    return _GEMINI_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    _init()

    for attempt in range(6):
        try:
            return _active_model.embed_documents(batch)

        except Exception as e:
            err = str(e).lower()

            is_rate_limit = any(
                x in err
                for x in (
                    "429",
                    "rate",
                    "quota",
                    "resource_exhausted",
                )
            )

            if is_rate_limit and attempt < 5:
                if _is_long_quota_exhaustion(e):
                    logfire.error(
                        "Gemini's daily embedding quota is exhausted. "
                        "Retry after the provider's quota reset or increase the quota."
                    )
                    raise

                wait = _rate_limit_delay(e, attempt)

                logfire.warning(
                    f"Gemini rate limit hit. Retrying in {wait}s "
                    f"(attempt {attempt + 1}/6)."
                )

                time.sleep(wait)

            else:
                logfire.error(f"Gemini embedding failed: {e}")
                raise

    raise RuntimeError(
        "Gemini rate limit persisted after 6 attempts."
    )


def embed_query(query: str) -> list[float]:
    _init()

    return _active_model.embed_query(query)


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()

    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]

        with logfire.span(
            "Embed batch",
            model=_model_type,
            start=i,
            size=len(batch),
        ):
            all_embeddings.extend(_embed_batch(batch))

    return all_embeddings
