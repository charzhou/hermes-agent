"""Unified LLM client factory aligned with ``hermes_core.config.ProviderConfig``.

Constructs protocol-specific :class:`LLMClient` implementations for the 4 canonical
wire protocols (:class:`~hermes_core.config.ApiMode`):
- ``ApiMode.CHAT_COMPLETIONS`` -> :class:`OpenAIClient`
- ``ApiMode.RESPONSES`` -> :class:`OpenAIClient` (stateless Responses API)
- ``ApiMode.ANTHROPIC`` -> :class:`AnthropicClient` (lazy ``anthropic`` SDK)
- ``ApiMode.GOOGLE_GENAI`` -> :class:`GoogleGenAIClient` (lazy ``google-genai`` SDK)

Zero ambient environment reads and zero mutable process-global state.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from hermes_core.config import ApiMode, ProviderConfig
from hermes_core.providers.anthropic_adapter import AnthropicClient
from hermes_core.providers.base import LLMClient
from hermes_core.providers.error_classifier import ErrorClassifier
from hermes_core.providers.google_genai_adapter import GoogleGenAIClient
from hermes_core.providers.metadata import ModelMetadataRegistry
from hermes_core.providers.openai_client import OpenAIClient

logger = logging.getLogger(__name__)

ClientBuilder = Callable[[ProviderConfig, str | None, dict[str, Any]], LLMClient]


def _build_single_client(
    config: ProviderConfig,
    api_key: str | None,
    extra_kwargs: dict[str, Any],
) -> LLMClient:
    mode = config.api_mode
    common: dict[str, Any] = {
        "model": config.model,
        "api_key": api_key,
        "base_url": config.base_url,
        "default_headers": config.default_headers,
        "extra_body": config.extra_body,
        "request_timeout": config.request_timeout,
        "stream_stale_timeout": config.stream_stale_timeout,
        "reasoning_effort": config.reasoning_effort,
        "prompt_caching": config.prompt_caching,
        "max_output_tokens": config.max_output_tokens,
        "temperature": config.temperature,
        "ssl_verify": config.ssl_verify,
        "client_cert": config.client_cert,
    }
    if mode in (ApiMode.CHAT_COMPLETIONS, ApiMode.RESPONSES):
        return OpenAIClient(
            **common,
            api_mode=mode.value,
            provider_name=str(extra_kwargs.pop("provider_name", "openai")),
            **extra_kwargs,
        )

    if mode is ApiMode.ANTHROPIC:
        return AnthropicClient(
            **common,
            provider_name=str(extra_kwargs.pop("provider_name", "anthropic")),
            **extra_kwargs,
        )

    if mode is ApiMode.GOOGLE_GENAI:
        return GoogleGenAIClient(
            **common,
            api_version=config.api_version,
            provider_name=str(extra_kwargs.pop("provider_name", "google_genai")),
            **extra_kwargs,
        )

    raise ValueError(f"Unsupported ApiMode: {mode!r}")


class ClientFactory:
    """Per-instance factory for building :class:`LLMClient` adapters from :class:`ProviderConfig`."""

    def __init__(
        self,
        *,
        metadata_registry: ModelMetadataRegistry | None = None,
        error_classifier: ErrorClassifier | None = None,
        builders: dict[ApiMode | str, ClientBuilder] | None = None,
    ) -> None:
        self._metadata = metadata_registry or ModelMetadataRegistry()
        self._classifier = error_classifier or ErrorClassifier()
        self._builders: dict[ApiMode, ClientBuilder] = {}
        self._lock = threading.Lock()
        if builders:
            for mode_key, builder in builders.items():
                self.register(mode_key, builder)

    @property
    def metadata_registry(self) -> ModelMetadataRegistry:
        return self._metadata

    @property
    def error_classifier(self) -> ErrorClassifier:
        return self._classifier

    def register(self, api_mode: ApiMode | str, builder: ClientBuilder) -> None:
        """Register a custom builder override for a specific :class:`ApiMode` on this factory instance."""
        mode = api_mode if isinstance(api_mode, ApiMode) else ApiMode(str(api_mode))
        with self._lock:
            self._builders[mode] = builder

    def _resolve_builder(self, mode: ApiMode) -> ClientBuilder:
        with self._lock:
            return self._builders.get(mode, _build_single_client)

    def create(
        self,
        config: ProviderConfig,
        *,
        api_key_override: str | None = None,
        validate: bool = True,
        **adapter_kwargs: Any,
    ) -> LLMClient:
        """Create an :class:`LLMClient` for ``config``."""
        if not isinstance(config, ProviderConfig):
            raise TypeError(f"Expected ProviderConfig, got {type(config).__name__}")
        if validate:
            config.validate()

        builder = self._resolve_builder(config.api_mode)
        selected_key = api_key_override if api_key_override is not None else config.api_key
        return builder(config, selected_key, dict(adapter_kwargs))

    def resolve_context_length(self, config: ProviderConfig) -> int:
        """Resolve effective context length for ``config`` honoring explicit overrides."""
        if config.context_length is not None:
            return config.context_length
        return self._metadata.get_context_length(
            config.model,
            provider=config.api_mode.value,
        )

    def resolve_max_output_tokens(self, config: ProviderConfig) -> int | None:
        """Resolve effective max output tokens for ``config`` honoring explicit overrides."""
        if config.max_output_tokens is not None:
            return config.max_output_tokens
        return self._metadata.get_max_output_tokens(config.model)


def create_llm_client(
    config: ProviderConfig,
    *,
    api_key_override: str | None = None,
    error_classifier: ErrorClassifier | None = None,
    validate: bool = True,
    **adapter_kwargs: Any,
) -> LLMClient:
    """Create a configured :class:`LLMClient` from a :class:`ProviderConfig`."""
    factory = ClientFactory(error_classifier=error_classifier)
    return factory.create(
        config,
        api_key_override=api_key_override,
        validate=validate,
        **adapter_kwargs,
    )


__all__ = [
    "ClientBuilder",
    "ClientFactory",
    "create_llm_client",
]
