"""Shared input length limits for API validation and guardrails."""

# User-facing limit enforced by LengthGuard before other checks run.
MAX_QUERY_LENGTH = 2_000

# Hard API ceiling; requests above this are rejected before guardrails.
HARD_MAX_QUERY_LENGTH = 5_000
