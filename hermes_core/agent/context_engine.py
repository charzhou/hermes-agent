"""Default pluggable :class:`ContextEngine` implementation for ``hermes-core``.

Wraps :class:`ContextCompressor` with enterprise prompt-safety helpers
(``sanitize_memory_context``) while satisfying the full :class:`ContextEngine`
contract from ``hermes_core.runtime.protocols``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from hermes_core.agent.auxiliary import AuxiliaryClient
from hermes_core.agent.compression import ContextCompressor
from hermes_core.config import CompressionConfig
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.protocols import ContextEngine

logger = logging.getLogger(__name__)


def sanitize_memory_context(text: str, *, max_chars: int = 8000) -> str:
    """Bound and threat-screen memory context injected during compaction."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""
    try:
        from hermes_core.approval.detection import scan_for_threats

        findings = scan_for_threats(cleaned, scope="context")
        if findings:
            logger.warning("Compaction memory_context blocked by threat scanner: %s", ", ".join(findings))
            return ""
    except Exception:
        logger.debug("Threat scanner unavailable for memory_context", exc_info=True)

    if max_chars > 0 and len(cleaned) > max_chars:
        suffix = "\n... [memory context truncated]"
        cleaned = cleaned[: max(0, max_chars - len(suffix))] + suffix
    return cleaned


class DefaultContextEngine(ContextCompressor):
    """Default :class:`ContextEngine` backed by Hermes's multi-stage :class:`ContextCompressor`."""

    def __init__(
        self,
        config: CompressionConfig | None = None,
        *,
        model: str = "",
        provider: str = "",
        context_length: int | None = None,
        auxiliary_client: AuxiliaryClient | None = None,
        redact_secrets: bool = True,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(
            config=config,
            model=model,
            provider=provider,
            context_length=context_length,
            auxiliary_client=auxiliary_client,
            redact_secrets=redact_secrets,
            extra_secrets=extra_secrets,
        )

    def compress(
        self,
        messages: list[dict],
        *,
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
        todo_injection: str | None = None,
    ) -> list[dict]:
        safe_memory = sanitize_memory_context(memory_context) if memory_context else ""
        return super().compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=safe_memory,
            bypass_cooldown=bypass_cooldown,
            todo_injection=todo_injection,
        )

    def clone_for_agent(
        self,
        *,
        interrupt_token: InterruptToken | None = None,
        auxiliary_client: AuxiliaryClient | None = None,
    ) -> DefaultContextEngine:
        aux = auxiliary_client
        if aux is None and self.auxiliary_client is not None:
            if interrupt_token is not None and hasattr(self.auxiliary_client, "with_interrupt_token"):
                aux = self.auxiliary_client.with_interrupt_token(interrupt_token)
            else:
                aux = self.auxiliary_client
        return DefaultContextEngine(
            config=self.config,
            model=self.model,
            provider=self.provider,
            context_length=self.context_length,
            auxiliary_client=aux,
            redact_secrets=self._redact_secrets,
            extra_secrets=self._extra_secrets,
        )


__all__ = [
    "ContextEngine",
    "DefaultContextEngine",
    "sanitize_memory_context",
]
