"""
Singleton initialization for NeMo Guardrails.
"""

import os

import logfire
from langchain_groq import ChatGroq

from app.logging_config import configure_logging

configure_logging()

from nemoguardrails import LLMRails, RailsConfig

from app.guardrails.colang.config import YAML_CONTENT


_rails: LLMRails | None = None


def get_rails() -> LLMRails:
    """
    Returns a singleton instance of LLMRails.
    """
    global _rails

    if _rails is not None:
        return _rails

    with logfire.span("Initializing NeMo Guardrails"):

        config = RailsConfig.from_content(
            yaml_content=YAML_CONTENT,
        )

        llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model="llama-3.3-70b-versatile",
            temperature=0,
        )

        _rails = LLMRails(config=config, llm=llm)

        logfire.info("NeMo Guardrails initialized successfully.")

    return _rails
