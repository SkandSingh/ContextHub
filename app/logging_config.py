import logging

# Loggers that emit verbose per-request output (NeMo runtime, HTTP clients, etc.).
_NOISY_LOGGERS = (
    "nemoguardrails",
    "httpx",
    "httpcore",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "portkey_ai",
    "uvicorn.access",
)


def configure_logging() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)