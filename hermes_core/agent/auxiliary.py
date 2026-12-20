"""Auxiliary LLM client for side tasks (compression, summaries, smart approval).

Key invariants:
- Resolves task-specific :class:`ProviderConfig` via
  :meth:`AgentConfig.resolve_auxiliary_provider`, falling back to the primary
  ``ProviderConfig``.
- Reuses an injected primary :class:`LLMClient` whenever the resolved task
  provider matches the primary provider (so mock/embedded callers work cleanly
  without instantiating extra HTTP pools).
- Fires ``pre_auxiliary_call`` and ``post_auxiliary_call`` on the instance's
  :class:`HookRegistry` and NEVER fires turn-level ``pre_llm_call`` or
  ``post_llm_call`` hooks.
- Zero global mutable state, zero ``os.environ`` reads, zero disk I/O.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hermes_core.agent.message_flow import (
    sanitize_messages_surrogates,
    strip_internal_fields,
)
from hermes_core.config import AgentConfig, ProviderConfig
from hermes_core.providers.base import LLMClient, LLMResponse, tool_history_for_request
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.hooks import HookRegistry
from hermes_core.runtime.redaction import redact_text

logger = logging.getLogger(__name__)

ClientFactoryFn = Callable[[ProviderConfig], LLMClient]
_UNSET: Any = object()


def _default_client_factory(provider_config: ProviderConfig) -> LLMClient:
    from hermes_core.providers.client_factory import create_llm_client

    return create_llm_client(provider_config)


@dataclass(frozen=True)
class _ProviderCacheKey:
    """Compare the full config without serializing or hashing arbitrary extra_body values."""

    config: ProviderConfig

    def __hash__(self) -> int:
        return hash((self.config.api_mode, self.config.model, self.config.base_url))


class AuxiliaryClient:
    """Per-agent side-LLM client for auxiliary tasks.

    Owns only the :class:`LLMClient` instances it creates itself; caller-injected
    clients (``primary_client`` and ``task_clients``) are never closed by
    :meth:`close`.
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        primary_client: LLMClient | None = None,
        task_clients: Mapping[str, LLMClient] | None = None,
        client_factory: ClientFactoryFn | None = None,
        hook_registry: HookRegistry | None = None,
        interrupt_token: InterruptToken | None = None,
        session_id: str = "",
        extra_secrets: Sequence[str] = (),
        redact_secrets: bool = True,
    ) -> None:
        self._config = config
        self._primary_client = primary_client
        self._primary_key = _ProviderCacheKey(config.provider)
        self._task_clients: dict[str, LLMClient] = dict(task_clients or {})
        self._client_factory: ClientFactoryFn = client_factory or _default_client_factory
        self._hook_registry = hook_registry
        self._interrupt_token = interrupt_token
        self._session_id = session_id
        self._extra_secrets = tuple(extra_secrets)
        self._redact_secrets = redact_secrets

        self._lock = threading.RLock()
        self._owned_clients: dict[_ProviderCacheKey, LLMClient] = {}
        self._closed = False

    def set_session_id(self, session_id: str) -> None:
        """Update the session ID attached to auxiliary hook payloads."""
        self._session_id = session_id

    def reconfigure(
        self,
        config: AgentConfig,
        *,
        primary_client: LLMClient | None = _UNSET,
        client_factory: ClientFactoryFn | None = None,
        redact_secrets: bool | None = None,
        extra_secrets: Sequence[str] | None = None,
    ) -> None:
        """Atomically update provider config/clients and evict stale owned auxiliary clients."""
        with self._lock:
            self._config = config
            self._primary_key = _ProviderCacheKey(config.provider)
            if primary_client is not _UNSET:
                self._primary_client = primary_client
            factory_changed = client_factory is not None and self._client_factory is not client_factory
            if client_factory is not None:
                self._client_factory = client_factory
            if redact_secrets is not None:
                self._redact_secrets = bool(redact_secrets)
            if extra_secrets is not None:
                self._extra_secrets = tuple(extra_secrets)

            # Evict owned clients whose provider keys are no longer active
            active_keys: set[_ProviderCacheKey] = set()
            if self._primary_client is None:
                active_keys.add(self._primary_key)
            for prov in config.auxiliary_providers.values():
                key = _ProviderCacheKey(prov)
                if self._primary_client is None or key != self._primary_key:
                    active_keys.add(key)
            stale_clients: list[LLMClient] = []
            for key in list(self._owned_clients):
                if factory_changed or key not in active_keys:
                    stale_clients.append(self._owned_clients.pop(key))

        for client in stale_clients:
            try:
                client.close()
            except Exception:
                logger.debug("Evicted auxiliary LLMClient.close() failed", exc_info=True)

    def with_interrupt_token(
        self,
        interrupt_token: InterruptToken | None,
        *,
        session_id: str | None = None,
        hook_registry: HookRegistry | None = None,
    ) -> AuxiliaryClient:
        """Return a lightweight child view bound to ``interrupt_token`` sharing clients."""
        return AuxiliaryClient(
            self._config,
            primary_client=self._primary_client,
            task_clients=dict(self._task_clients),
            client_factory=self._client_factory,
            hook_registry=hook_registry if hook_registry is not None else self._hook_registry,
            interrupt_token=interrupt_token,
            session_id=session_id if session_id is not None else self._session_id,
            extra_secrets=self._extra_secrets,
            redact_secrets=self._redact_secrets,
        )

    def resolve_provider(self, task: str) -> ProviderConfig:
        """Resolve the :class:`ProviderConfig` configured for ``task``."""
        return self._config.resolve_auxiliary_provider(task)

    def get_client(self, task: str) -> tuple[LLMClient, ProviderConfig]:
        """Return ``(client, provider_config)`` for ``task``, creating lazily if needed."""
        provider_cfg = self.resolve_provider(task)
        with self._lock:
            if self._closed:
                raise RuntimeError("AuxiliaryClient has been closed")

            injected = self._task_clients.get(task)
            if injected is not None:
                return injected, provider_cfg

            key = _ProviderCacheKey(provider_cfg)
            if self._primary_client is not None and key == self._primary_key:
                return self._primary_client, provider_cfg

            cached = self._owned_clients.get(key)
            if cached is not None:
                return cached, provider_cfg

            client = self._client_factory(provider_cfg)
            self._owned_clients[key] = client
            return client, provider_cfg

    def _fire_aux_hook(self, hook_name: str, **payload: Any) -> None:
        if self._hook_registry is None:
            return
        try:
            self._hook_registry.fire(hook_name, **payload)
        except Exception:
            logger.debug("Auxiliary hook %s raised; ignoring", hook_name, exc_info=True)

    def complete(
        self,
        task: str,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        timeout: float | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Run a non-streaming auxiliary completion for ``task``.

        Fires ``pre_auxiliary_call`` before the provider call and
        ``post_auxiliary_call`` afterward (even on failure). Never fires
        turn-level ``pre_llm_call`` / ``post_llm_call``.
        """
        client, provider_cfg = self.get_client(task)
        effective_model = model or provider_cfg.model or getattr(client, "model", "")
        effective_timeout = timeout if timeout is not None else provider_cfg.request_timeout
        effective_temp = temperature if temperature is not None else provider_cfg.temperature

        prepared = [strip_internal_fields(m) for m in messages if isinstance(m, dict)]
        prepared = tool_history_for_request(prepared, tools=None, tool_choice=None)
        sanitize_messages_surrogates(prepared)

        interrupt_check = is_interrupted
        if interrupt_check is None and self._interrupt_token is not None:
            interrupt_check = self._interrupt_token.is_set

        hook_meta = dict(metadata) if metadata else {}
        self._fire_aux_hook(
            "pre_auxiliary_call",
            task=task,
            session_id=self._session_id,
            model=effective_model,
            provider=getattr(client, "provider_name", provider_cfg.api_mode.value),
            message_count=len(prepared),
            max_tokens=max_tokens,
            metadata=hook_meta,
        )

        started = time.monotonic()
        response: LLMResponse | None = None
        error_text: str | None = None
        try:
            response = client.complete(
                prepared,
                tools=None,
                model=effective_model or None,
                max_tokens=max_tokens,
                temperature=effective_temp,
                top_p=top_p,
                stop=stop,
                stream=False,
                prompt_cache=False,
                is_interrupted=interrupt_check,
                extra_headers=extra_headers,
                extra_body=extra_body,
                timeout=effective_timeout,
            )
            return response
        except Exception as exc:
            raw_err = f"{type(exc).__name__}: {exc}"
            error_text = (
                redact_text(raw_err, extra_secrets=self._extra_secrets)
                if self._redact_secrets
                else raw_err
            )
            raise
        finally:
            duration_ms = round((time.monotonic() - started) * 1000.0, 2)
            usage_dict = response.usage.to_dict() if response is not None else {}
            self._fire_aux_hook(
                "post_auxiliary_call",
                task=task,
                session_id=self._session_id,
                model=(response.model if response and response.model else effective_model),
                provider=getattr(client, "provider_name", provider_cfg.api_mode.value),
                success=response is not None,
                error=error_text,
                usage=usage_dict,
                duration_ms=duration_ms,
                finish_reason=response.finish_reason if response is not None else None,
                metadata=hook_meta,
            )

    def complete_text(
        self,
        task: str,
        messages: Sequence[dict[str, Any]],
        **kwargs: Any,
    ) -> str:
        """Convenience wrapper returning the stripped assistant text (or ``""``)."""
        response = self.complete(task, messages, **kwargs)
        return (response.content or "").strip()

    def close(self) -> None:
        """Close any :class:`LLMClient` instances owned by this auxiliary client."""
        with self._lock:
            self._closed = True
            owned = list(self._owned_clients.values())
            self._owned_clients.clear()
        for client in owned:
            try:
                client.close()
            except Exception:
                logger.debug("Auxiliary LLMClient.close() failed", exc_info=True)

    def __enter__(self) -> AuxiliaryClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


__all__ = [
    "AuxiliaryClient",
    "ClientFactoryFn",
]
