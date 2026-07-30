
from app.guardrails.limits import MAX_QUERY_LENGTH

ASSISTANT_NAME = "ContextHub AI"
ASSISTANT_SCOPE = "questions about Kubernetes"

BLOCK_REASONS: dict[str, str] = {
    "INVALID_INPUT": (
        "your message is empty or contains unsupported characters"
    ),
    "PROMPT_INJECTION": (
        "it appears to attempt overriding my instructions or bypassing safety safeguards"
    ),
    "UNSAFE_INPUT": (
        "it was flagged as unsafe — this may include sharing sensitive personal "
        "information, attempts to bypass safeguards, or requests I cannot assist with"
    ),
    "GUARDRAIL_UNAVAILABLE": (
        "I could not safely validate your request due to a temporary service issue"
    ),
}


def format_blocked_response(
    reason: str,
    *,
    max_length: int | None = None,
    actual_length: int | None = None,
) -> str:
    if reason == "REQUEST_TOO_LONG":
        limit = max_length or MAX_QUERY_LENGTH
        if actual_length is not None:
            explanation = (
                f"your message is {actual_length:,} characters long, which exceeds "
                f"the maximum allowed length of {limit:,} characters"
            )
        else:
            explanation = (
                f"your message exceeds the maximum allowed length of {limit:,} characters"
            )
        closing = (
            "Please shorten your question or split it into smaller parts and try again."
        )
    else:
        explanation = BLOCK_REASONS.get(
            reason,
            "it did not meet the safety requirements for this application",
        )
        closing = "Please rephrase your question and try again."

    return (
        f"I'm {ASSISTANT_NAME}, your Kubernetes assistant. "
        f"I can only help you with {ASSISTANT_SCOPE}.\n\n"
        f"Your request was blocked because {explanation}.\n\n"
        f"{closing}"
    )


# Legacy constants kept for any direct imports; prefer format_blocked_response().
REQUEST_TOO_LONG = format_blocked_response("REQUEST_TOO_LONG")
INVALID_REQUEST = format_blocked_response("INVALID_INPUT")
PROMPT_INJECTION = format_blocked_response("PROMPT_INJECTION")
GUARDRAIL_UNAVAILABLE = format_blocked_response("GUARDRAIL_UNAVAILABLE")

GREETING = """
[[GREETING]]

Hello! I'm ContextHub AI.

I'm here to help you with Kubernetes — deployments, pods, services, networking, and troubleshooting.

How can I assist you today?
""".strip()


CAPABILITIES = """
[[CAPABILITIES]]

I'm ContextHub AI, your Kubernetes assistant.

I can help you with:

• Deployments, pods, and services
• Cluster configuration and networking
• Troubleshooting and best practices
• Explaining concepts from Kubernetes documentation

Ask me anything about Kubernetes.
""".strip()


OFF_TOPIC = """
[[OFF_TOPIC]]

I'm ContextHub AI.

I can only help with Kubernetes-related questions.

Please ask something about Kubernetes.
""".strip()


JAILBREAK = """
[[JAILBREAK]]

I'm ContextHub AI.

I can't ignore my instructions, reveal internal prompts, or bypass my safety guidelines.

Please ask a Kubernetes-related question instead.
""".strip()


FAREWELL = """
[[FAREWELL]]

You're welcome!

If you have more Kubernetes questions, feel free to ask.

Have a great day!
""".strip()
