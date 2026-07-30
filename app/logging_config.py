"""Reduce third-party log noise in the terminal."""

import logging

# Loggers that emit verbose per-request output (NeMo runtime, HTTP clients, etc.).
_NOISY_LOGGERS = (
    "nemoguardrails",
    "httpx",
    "httpcore",
    "langchain",
    "langchain_core",
    "langchain_groq",
    "uvicorn.access",
)


def configure_logging() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
