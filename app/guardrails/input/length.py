import logfire

from app.guardrails.input.base import BaseInputGuard
from app.guardrails.limits import MAX_QUERY_LENGTH
from app.guardrails.models import GuardrailResult


class LengthGuard(BaseInputGuard):
    async def evaluate(self, message: str) -> GuardrailResult:
        with logfire.span("Length Guard"):
            length = len(message)

            if length > MAX_QUERY_LENGTH:
                logfire.info(
                    f"LengthGuard blocked request ({length} characters)."
                )

                return GuardrailResult(
                    blocked=True,
                    reason="REQUEST_TOO_LONG",
                    max_length=MAX_QUERY_LENGTH,
                    actual_length=length,
                )

            logfire.info("LengthGuard passed.")

            return GuardrailResult(blocked=False)