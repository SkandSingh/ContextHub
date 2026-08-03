from __future__ import annotations

import logfire

from app.logging_config import configure_logging

configure_logging()

from app.guardrails.colang.config import YAML_CONTENT

_rails: LLMRails | None = None


def get_rails() -> LLMRails:
    """
    Returns a singleton instance of LLMRails.
    """
    global _rails

    if _rails is not None:
        return _rails

    from nemoguardrails import LLMRails, RailsConfig

    from app.services.llm import get_llm

    with logfire.span("Initializing NeMo Guardrails"):

        config = RailsConfig.from_content(
            yaml_content=YAML_CONTENT,
        )

        llm = get_llm()

        _rails = LLMRails(config=config, llm=llm)

        logfire.info("NeMo Guardrails initialized successfully.")

    return _rails
