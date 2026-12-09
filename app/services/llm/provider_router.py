"""Direct, provider-agnostic chat routing for ContextHub."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import logfire
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from pydantic import ConfigDict, PrivateAttr

from app.config import settings

GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
MAX_ROUTING_ROUNDS = 4
MAX_BACKOFF_SECONDS = 30


class ProviderRoutingError(RuntimeError):
    """Raised when every configured chat provider is unavailable."""


@dataclass(frozen=True)
class ProviderRoute:
    name: str
    model: BaseChatModel


class MultiProviderChatModel(BaseChatModel):
    """Round-robin chat model with provider failover and bounded backoff."""

    providers: list[ProviderRoute]
    max_rounds: int = MAX_ROUTING_ROUNDS
    temperature: float = 0
    max_tokens: int | None = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _next_provider = PrivateAttr(default=0)
    _lock = PrivateAttr(default_factory=threading.Lock)
    _disabled_providers = PrivateAttr(default_factory=set)
    _cooldowns = PrivateAttr(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "context_hub_provider_router"

    @staticmethod
    def _retry_after_seconds(error: Exception) -> int | None:
        match = re.search(
            r"retry_delay\s*\{\s*seconds:\s*(\d+)",
            str(error),
        )
        return int(match.group(1)) if match else None

    @staticmethod
    def _is_permanent_error(error: Exception) -> bool:
        message = str(error).lower()
        return any(
            marker in message
            for marker in (
                "401",
                "403",
                "invalid api key",
                "authentication",
                "permission_denied",
            )
        )

    @staticmethod
    def _is_retryable_error(error: Exception) -> bool:
        message = str(error).lower()
        return any(
            marker in message
            for marker in (
                "429",
                "rate limit",
                "quota",
                "resource_exhausted",
                "503",
                "timeout",
                "temporarily unavailable",
                "connection",
            )
        )

    def _ordered_routes(self) -> list[ProviderRoute]:
        if not self.providers:
            raise ProviderRoutingError("No chat providers are configured.")

        with self._lock:
            start = self._next_provider % len(self.providers)
            self._next_provider = (start + 1) % len(self.providers)

        return self.providers[start:] + self.providers[:start]

    def _available_routes(self, routes: list[ProviderRoute]) -> list[ProviderRoute]:
        now = time.monotonic()
        return [
            route
            for route in routes
            if route.name not in self._disabled_providers
            and self._cooldowns.get(route.name, 0) <= now
        ]

    def _record_failure(self, route: ProviderRoute, error: Exception) -> None:
        if self._is_permanent_error(error):
            self._disabled_providers.add(route.name)
            logfire.error(f"Disabled chat provider '{route.name}' due to authentication or permission failure.")
            return

        if self._is_retryable_error(error):
            retry_after = self._retry_after_seconds(error)
            if retry_after:
                self._cooldowns[route.name] = time.monotonic() + retry_after
            logfire.warning(f"Chat provider '{route.name}' is temporarily unavailable: {error}")
            return

        logfire.warning(f"Chat provider '{route.name}' failed: {error}")

    def _backoff_seconds(self, round_number: int) -> int:
        return min(2 ** round_number, MAX_BACKOFF_SECONDS)

    def _raise_unavailable(self, errors: list[str]) -> None:
        details = "; ".join(errors) or "No eligible provider remains."
        raise ProviderRoutingError(f"All configured chat providers failed: {details}")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        errors: list[str] = []
        routes = self._ordered_routes()

        for round_number in range(self.max_rounds):
            available_routes = self._available_routes(routes)
            for route in available_routes:
                try:
                    result = route.model._generate(
                        messages,
                        stop=stop,
                        run_manager=run_manager,
                        **kwargs,
                    )
                    logfire.info(f"Chat request served by '{route.name}'.")
                    return result
                except Exception as error:
                    self._record_failure(route, error)
                    errors.append(f"{route.name}: {error}")

            if round_number < self.max_rounds - 1:
                delay = self._backoff_seconds(round_number)
                logfire.warning(f"All chat providers unavailable; retrying in {delay}s.")
                time.sleep(delay)

        self._raise_unavailable(errors)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        errors: list[str] = []
        routes = self._ordered_routes()

        for round_number in range(self.max_rounds):
            available_routes = self._available_routes(routes)
            for route in available_routes:
                try:
                    result = await route.model._agenerate(
                        messages,
                        stop=stop,
                        run_manager=run_manager,
                        **kwargs,
                    )
                    logfire.info(f"Chat request served by '{route.name}'.")
                    return result
                except Exception as error:
                    self._record_failure(route, error)
                    errors.append(f"{route.name}: {error}")

            if round_number < self.max_rounds - 1:
                delay = self._backoff_seconds(round_number)
                logfire.warning(f"All chat providers unavailable; retrying in {delay}s.")
                await asyncio.sleep(delay)

        self._raise_unavailable(errors)


def _configured_secret(secret: Any) -> str | None:
    if secret is None:
        return None
    value = secret.get_secret_value().strip()
    return value or None


def _build_provider_routes() -> list[ProviderRoute]:
    from langchain_google_genai import ChatGoogleGenerativeAI

    routes: list[ProviderRoute] = [
        ProviderRoute(
            "gemini-primary",
            ChatGoogleGenerativeAI(
                model=GEMINI_CHAT_MODEL,
                google_api_key=settings.GEMINI_API_KEY.get_secret_value(),
                temperature=0,
            ),
        )
    ]

    for name, secret in (("gemini-secondary", settings.GEMINI_API_KEY_2),):
        if api_key := _configured_secret(secret):
            routes.append(
                ProviderRoute(
                    name,
                    ChatGoogleGenerativeAI(
                        model=GEMINI_CHAT_MODEL,
                        google_api_key=api_key,
                        temperature=0,
                    ),
                )
            )

    return routes


@lru_cache(maxsize=1)
def get_llm() -> MultiProviderChatModel:
    """Return the one shared direct-provider client used by the application."""
    return MultiProviderChatModel(providers=_build_provider_routes())
