from abc import ABC, abstractmethod

from app.guardrails.models import GuardrailResult


class BaseInputGuard(ABC):
  
    @abstractmethod
    async def evaluate(self, message: str) -> GuardrailResult:
        """
        Evaluate a user message.

        Returns:
            GuardrailResult
        """
        pass