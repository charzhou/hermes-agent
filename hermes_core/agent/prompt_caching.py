"""Agent-layer prompt caching helpers and Anthropic wire-caching re-exports.

Canonical Anthropic 4-breakpoint wire ``cache_control`` stripping and placement
lives in :mod:`hermes_core.providers.anthropic_adapter`
(:func:`apply_anthropic_prompt_caching` and :func:`strip_anthropic_cache_control`).

This module provides agent-layer helpers without process-global state:
- :class:`StablePrefixRegistry`: thread-safe, per-instance LRU registry of
  builder-declared stable message prefixes.
- :func:`effective_cache_ttl`: normalize requested cache TTL (``'5m'`` or ``'1h'``).
- :func:`is_one_shot_request`: skip cache writes when no later turn can reuse them.
- :func:`build_openai_cache_kwargs`: optional OpenAI ``prompt_cache_key`` routing kwargs.
- :func:`count_cache_markers`: diagnostic counter for wire-visible ``cache_control`` markers.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Optional

from hermes_core.providers.anthropic_adapter import (
    apply_anthropic_prompt_caching,
    strip_anthropic_cache_control,
)

TTL_SECONDS: dict[str, int] = {
    "5m": 300,
    "30m": 1800,
    "1h": 3600,
    "12h": 43200,
}


class StablePrefixRegistry:
    """Thread-safe, per-instance LRU registry of builder-declared stable message prefixes.

    When a message concatenates a large static scaffold (e.g. a shared task context or
    skill body) with a small volatile tail, registering the prefix allows cache
    planners to identify stable scaffold boundaries without mutating canonical
    strings stored in session history.
    """

    def __init__(self, max_entries: int = 32, max_chars: int = 4 * 1024 * 1024) -> None:
        self._max_entries = max(1, max_entries)
        self._max_chars = max(1024, max_chars)
        self._lock = threading.Lock()
        self._prefixes: OrderedDict[str, None] = OrderedDict()

    def register(self, prefix: str) -> None:
        """Record ``prefix`` as a stable scaffold boundary."""
        if not prefix:
            return
        with self._lock:
            self._prefixes[prefix] = None
            self._prefixes.move_to_end(prefix)
            while len(self._prefixes) > self._max_entries:
                self._prefixes.popitem(last=False)
            while len(self._prefixes) > 1 and sum(map(len, self._prefixes)) > self._max_chars:
                self._prefixes.popitem(last=False)

    def find(self, content: str) -> Optional[str]:
        """Return the longest registered proper prefix of ``content`` with non-whitespace tail."""
        if not content:
            return None
        with self._lock:
            best: Optional[str] = None
            for prefix in self._prefixes:
                if (
                    content.startswith(prefix)
                    and content[len(prefix) :].strip()
                    and (best is None or len(prefix) > len(best))
                ):
                    best = prefix
            if best is not None:
                self._prefixes.move_to_end(best)
            return best

    def clear(self) -> None:
        with self._lock:
            self._prefixes.clear()


def _has_part_marker(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, dict) and "cache_control" in part for part in content
    )


def is_one_shot_request(
    messages: list[dict[str, Any]] | None,
    tools: list[dict[str, Any]] | None = None,
) -> bool:
    """True when no later call can reuse a cache write (no tools, no assistant/tool history, <=1 user)."""
    if tools:
        return False
    seen_user = False
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        if "cache_control" in msg or _has_part_marker(msg.get("content")):
            return False
        role = msg.get("role")
        if role in ("assistant", "tool"):
            return False
        if role == "user":
            if seen_user:
                return False
            seen_user = True
    return True


def effective_cache_ttl(
    ttl: str | None,
    *,
    model: str = "",
    provider: str = "",
) -> str:
    """Normalize requested prompt-cache TTL to supported values (``'5m'`` or ``'1h'``)."""
    del model, provider
    return "1h" if ttl == "1h" else "5m"


def count_cache_markers(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Count wire-visible ``cache_control`` markers across messages and tools."""
    parts = [
        p
        for m in messages
        if isinstance(m, dict) and isinstance(m.get("content"), list)
        for p in m["content"]
    ]
    return sum(
        1
        for item in [*messages, *parts, *(tools or [])]
        if isinstance(item, dict) and "cache_control" in item
    )


def build_openai_cache_kwargs(
    *,
    session_id: str | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Return optional OpenAI prompt-cache routing kwargs (``prompt_cache_key``) when enabled."""
    if not enabled or not session_id:
        return {}
    return {"prompt_cache_key": f"hermes:{session_id}"}


__all__ = [
    "StablePrefixRegistry",
    "TTL_SECONDS",
    "apply_anthropic_prompt_caching",
    "build_openai_cache_kwargs",
    "count_cache_markers",
    "effective_cache_ttl",
    "is_one_shot_request",
    "strip_anthropic_cache_control",
]
