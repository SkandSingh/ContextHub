class GuardrailResult:
    def __init__(
        self,
        blocked: bool,
        response: str | None = None,
        reason: str | None = None,
    ):
        self.blocked = blocked
        self.response = response
        self.reason = reason