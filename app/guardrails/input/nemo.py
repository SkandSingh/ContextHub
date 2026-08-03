import logging
from collections.abc import Mapping
from typing import Any

import logfire
from app.guardrails.input.base import BaseInputGuard
from app.guardrails.models import GuardrailResult
from app.guardrails.rails import get_rails

logger = logging.getLogger(__name__)


class NeMoGuard(BaseInputGuard):
    """Validate an input with NeMo's supported ``self check input`` rail."""

    @staticmethod
    def _content_from_response(response: Any) -> str:
        """Read both legacy dict and NeMo 0.14 ``GenerationResponse`` results."""
        value = response.get("content", "") if isinstance(response, Mapping) else getattr(response, "response", response)
        if isinstance(value, list):
            value = value[-1].get("content", "") if value and isinstance(value[-1], Mapping) else ""
        return str(value).strip()

    async def evaluate(self, message: str) -> GuardrailResult:
        with logfire.span("NeMo Guard"):
            try:
                response = await get_rails().generate_async(
                    messages=[{"role": "user", "content": message}],
                    # Do not invoke NeMo's dialog/generation rails: this call is
                    # strictly an input validation step before the RAG graph.
                    options={"rails": ["input"]},
                )
                content = self._content_from_response(response)
            except Exception as exc:
                # A validation outage must not silently become an allow.
                logfire.exception("NeMo input validation failed; request denied.")
                logger.exception(
                    "NeMo input validation failed; request denied.",
                    exc_info=exc,
                )
                return GuardrailResult(blocked=True, reason="GUARDRAIL_UNAVAILABLE")

            # With only NeMo input rails enabled, a permitted request is
            # returned unchanged. A refusal message means the rail stopped it.
            if content != message.strip():
                logfire.info("NeMo input rail blocked request.")
                return GuardrailResult(blocked=True, reason="UNSAFE_INPUT")

            logfire.info("NeMo input rail passed request.")
            return GuardrailResult(blocked=False)
