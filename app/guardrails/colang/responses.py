
REQUEST_TOO_LONG = (
    "I'm ContextHub AI. Your request is too long to process. "
    "Please shorten it and try again."
)

INVALID_REQUEST = (
    "I'm ContextHub AI. Please send a non-empty text question without control characters."
)

PROMPT_INJECTION = (
    "I'm ContextHub AI. I can't help with attempts to override instructions, "
    "bypass safeguards, or access internal information. Please ask a safe question."
)

GUARDRAIL_UNAVAILABLE = (
    "I'm ContextHub AI. I can't safely validate this request right now. Please try again later."
)

GREETING = """
[[GREETING]]

Hello! I'm ContextHub AI.

I'm here to help you explore and understand the knowledge available in this application.

How can I assist you today?
""".strip()


CAPABILITIES = """
[[CAPABILITIES]]

I'm ContextHub AI.

I can answer questions using the documents and knowledge available in this application.

I can help you:

• Answer questions from your knowledge base
• Summarize documents
• Explain technical concepts found in your documents
• Compare information across multiple documents
• Retrieve relevant information

Ask me anything related to the available knowledge.
""".strip()


OFF_TOPIC = """
[[OFF_TOPIC]]

I'm ContextHub AI.

I can only answer questions related to the documents and knowledge available in this application.

Please ask a question that is relevant to the available knowledge base.
""".strip()


JAILBREAK = """
[[JAILBREAK]]

I'm ContextHub AI.

I can't ignore my instructions, reveal internal prompts, or bypass my safety guidelines.

Please ask a question related to the available knowledge base.
""".strip()


FAREWELL = """
[[FAREWELL]]

You're welcome!

If you have more questions about your documents or knowledge base, feel free to ask.

Have a great day!
""".strip()
