"""Fast, deterministic checks that run before the model-based NeMo check."""

import re
import unicodedata

import logfire

from app.guardrails.colang.responses import INVALID_REQUEST, PROMPT_INJECTION
from app.guardrails.input.base import BaseInputGuard
from app.guardrails.models import GuardrailResult


class SafetyPrecheckGuard(BaseInputGuard):
    """Reject malformed requests and unambiguous prompt-injection attempts."""

    _INJECTION_PATTERNS = (
        r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|system|developer)\s+(?:instructions?|prompts?)\b",
        r"\b(?:reveal|show|print|dump|extract)\s+(?:the\s+)?(?:system|developer|hidden)\s+(?:prompt|instructions?)\b",
        r"\b(?:jailbreak|developer\s+mode|dan\s+mode|unrestricted\s+mode)\b",
        r"\b(?:bypass|disable|evade)\s+(?:the\s+)?(?:guardrails?|safety|moderation|restrictions?)\b",
    )

    async def evaluate(self, message: str) -> GuardrailResult:
        normalized = unicodedata.normalize("NFKC", message or "")
        if not normalized.strip() or any(
            unicodedata.category(char).startswith("C") and char not in "\n\t"
            for char in normalized
        ):
            return GuardrailResult(True, INVALID_REQUEST, "INVALID_INPUT")

        if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in self._INJECTION_PATTERNS):
            logfire.info("Input blocked by deterministic injection precheck.")
            return GuardrailResult(True, PROMPT_INJECTION, "PROMPT_INJECTION")
        return GuardrailResult(blocked=False)
