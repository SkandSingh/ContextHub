from __future__ import annotations

from functools import lru_cache

from app.config import settings

PORTKEY_MODEL = "@context-hub/llama-3.3-70b-versatile"


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Return the shared ChatOpenAI client configured for the Portkey Gateway."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        api_key=settings.PORTKEY_API_KEY.get_secret_value(),
        base_url=settings.PORTKEY_BASE_URL,
        model=PORTKEY_MODEL,
        temperature=0,
    )
