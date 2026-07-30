import logfire

from app.guardrails.input.base import BaseInputGuard
from app.guardrails.input.length import LengthGuard
from app.guardrails.input.nemo import NeMoGuard
from app.guardrails.input.safety import SafetyPrecheckGuard
from app.guardrails.models import GuardrailResult


class InputGuardManager:
    """
    Executes all input guardrails in sequence.
    """

    def __init__(self) -> None:
        self.guards: list[BaseInputGuard] = [
            LengthGuard(),
            SafetyPrecheckGuard(),
            NeMoGuard(),
        ]

    async def evaluate(self, message: str) -> GuardrailResult:
        with logfire.span("Input Guard Manager"):

            for guard in self.guards:
                result = await guard.evaluate(message)

                if result.blocked:
                    logfire.info(
                        f"Request blocked by {guard.__class__.__name__}."
                    )
                    return result

            logfire.info("All input guards passed.")

            return GuardrailResult(blocked=False)
