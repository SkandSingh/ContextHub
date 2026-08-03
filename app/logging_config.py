import logging
import os
from pathlib import Path

import logfire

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGFIRE_CREDENTIALS_PATH = PROJECT_ROOT / ".logfire" / "logfire_credentials.json"


def configure_logging() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def configure_logfire(*, service_name: str | None = None) -> bool:
    """Configure Logfire from an environment token or saved credentials."""
    token = os.getenv("LOGFIRE_TOKEN", "").strip()

    if service_name:
        logfire.configure(
            send_to_logfire="if-token-present",
            service_name=service_name,
            config_dir=PROJECT_ROOT,
        )
    else:
        logfire.configure(
            send_to_logfire="if-token-present",
            config_dir=PROJECT_ROOT,
        )

    return bool(token) or LOGFIRE_CREDENTIALS_PATH.is_file()
