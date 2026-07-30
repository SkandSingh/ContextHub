from app.guardrails.colang.responses import format_blocked_response


class GuardrailResult:
    def __init__(
        self,
        blocked: bool,
        response: str | None = None,
        reason: str | None = None,
        *,
        max_length: int | None = None,
        actual_length: int | None = None,
    ):
        self.blocked = blocked
        self.reason = reason
        if blocked and response is None and reason is not None:
            response = format_blocked_response(
                reason,
                max_length=max_length,
                actual_length=actual_length,
            )
        self.response = response