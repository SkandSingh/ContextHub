import logfire

from app.guardrails.colang.responses import REQUEST_TOO_LONG
from app.guardrails.input.base import BaseInputGuard
from app.guardrails.models import GuardrailResult

MAX_INPUT_LENGTH = 5000


class LengthGuard(BaseInputGuard):
    async def evaluate(self, message: str) -> GuardrailResult:
        with logfire.span("Length Guard"):

            if len(message) > MAX_INPUT_LENGTH:
                logfire.info(
                    f"LengthGuard blocked request ({len(message)} characters)."
                )

                return GuardrailResult(
                    blocked=True,
                    response=REQUEST_TOO_LONG,
                    reason="REQUEST_TOO_LONG",
                )

            logfire.info("LengthGuard passed.")

            return GuardrailResult(blocked=False)