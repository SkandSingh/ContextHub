import time

import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sentence_transformers import SentenceTransformer

from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768  # all-mpnet-base-v2

_active_model: GoogleGenerativeAIEmbeddings | SentenceTransformer | None = None
_model_type: str | None = None


def _create_gemini_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2-preview",
        google_api_key=settings.GEMINI_API_KEY.get_secret_value(),
    )


def _probe_gemini() -> GoogleGenerativeAIEmbeddings | None:
    """Try one embed call to verify Gemini is reachable."""
    try:
        model = _create_gemini_embeddings()

        model.embed_query("probe")     

        logfire.info(
            "Gemini embeddings ready (gemini-embedding-2-preview, 3072 dim)."
        )
        return model

    except Exception as e:
        logfire.warning(
            f"Gemini probe failed: {e}. Check GEMINI_API_KEY in .env. "
            "Using sentence-transformers fallback (768-dim) — incompatible "
            "with a 3072-dim Qdrant collection indexed via Gemini."
        )
        return None


def _load_fallback() -> SentenceTransformer:
    """Load the fallback embedding model."""
    logfire.info(
        "Loading sentence-transformers fallback (all-mpnet-base-v2, 768 dim)."
    )
    return SentenceTransformer("sentence-transformers/all-mpnet-base-v2")


def _init() -> None:
    global _active_model, _model_type

    if _active_model is not None:
        return

    gemini = _probe_gemini()

    if gemini is not None:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embedding_dim() -> int:
    """Return the embedding dimension of the active model."""
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    _init()

    if _model_type == "gemini":
        assert isinstance(_active_model, GoogleGenerativeAIEmbeddings)

        for attempt in range(4):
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

                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt

                    logfire.warning(
                        f"Gemini rate limit hit. Retrying in {wait}s "
                        f"(attempt {attempt + 1}/4)."
                    )

                    time.sleep(wait)

                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise

        raise RuntimeError(
            "Gemini rate limit persisted after 4 attempts."
        )

    assert isinstance(_active_model, SentenceTransformer)

    return _active_model.encode(
        batch,
        show_progress_bar=False,
    ).tolist()


def embed_query(query: str) -> list[float]:
    _init()

    if _model_type == "gemini":
        assert isinstance(_active_model, GoogleGenerativeAIEmbeddings)
        return _active_model.embed_query(query)

    assert isinstance(_active_model, SentenceTransformer)

    return _active_model.encode([query])[0].tolist()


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