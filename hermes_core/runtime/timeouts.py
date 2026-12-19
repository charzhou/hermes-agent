"""Timeout policies, monotonic deadlines, and reasoning-model stale-timeout floors.

Harvested from Hermes's ``agent/reasoning_timeouts.py``. Reasoning models
routinely think silently longer than standard chat stale-stream detectors;
applying ``max(configured, floor)`` protects long thinking phases without
lowering caller-configured timeouts.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

__all__ = [
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "DEFAULT_STREAM_STALE_TIMEOUT_SECONDS",
    "DEFAULT_TOOL_TIMEOUT_SECONDS",
    "Deadline",
    "get_reasoning_stale_timeout_floor",
    "resolve_stream_stale_timeout",
]

DEFAULT_REQUEST_TIMEOUT_SECONDS: float = 120.0
DEFAULT_STREAM_STALE_TIMEOUT_SECONDS: float = 180.0
DEFAULT_TOOL_TIMEOUT_SECONDS: float = 120.0

# floor_seconds -> model slug prefixes (longest slug wins at match time).
_REASONING_STALE_TIMEOUT_FLOORS: dict[int, tuple[str, ...]] = {
    600: (
        "nemotron-3-ultra",
        "nemotron-3-super",
        "nemotron-3.5-super-vl",
        "deepseek-r1",
        "deepseek-reasoner",
        "deepseek-flash",
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "deepseek-v4-pro",
        "o1",
        "o1-mini",
        "o1-pro",
        "o1-preview",
        "o3",
        "o3-pro",
        "gpt-5.6",
        "gpt-6",
        "claude-fable",
        "claude-mythos",
        "gemini-4",
    ),
    300: (
        "nemotron-3-nano",
        "nemotron-3.5-lightning",
        "qwq-32b",
        "o3-mini",
        "o4-mini",
        "grok-4-fast-reasoning",
        "grok-4.20-reasoning",
        "grok-4.5",
        "grok-4.6",
        "ox-alpha",
        "x-preview-f-free",
        "inkling",
        "minimax-m2",
    ),
    240: ("claude-opus-4", "claude-opus-5"),
    180: (
        "qwen3",
        "claude-sonnet-5",
        "claude-sonnet-4.5",
        "claude-sonnet-4.6",
        "grok-4-fast-non-reasoning",
    ),
}

_SORTED_REASONING_FLOORS: tuple[tuple[str, float, re.Pattern[str]], ...] = tuple(
    (slug, float(floor), re.compile(r"^" + re.escape(slug) + r"(?:$|[\-._:])"))
    for slug, floor in sorted(
        ((slug, floor) for floor, slugs in _REASONING_STALE_TIMEOUT_FLOORS.items() for slug in slugs),
        key=lambda kv: -len(kv[0]),
    )
)

_EFFORT_STALE_FLOORS: dict[str, float] = {
    "high": 300.0,
    "max": 450.0,
    "xhigh": 450.0,
    "ultra": 600.0,
}


def get_reasoning_stale_timeout_floor(model: object) -> float | None:
    """Return the stale-stream timeout floor (seconds) for a known reasoning model, else ``None``."""
    if not model or not isinstance(model, str):
        return None
    name = model.strip().lower().rsplit("/", 1)[-1]
    for _slug, floor, pattern in _SORTED_REASONING_FLOORS:
        if pattern.search(name):
            return floor
    return None


def resolve_stream_stale_timeout(
    model: str,
    configured_timeout: float | None = None,
    *,
    reasoning_effort: str | None = None,
) -> float:
    """Compute effective stream-stale timeout without ever lowering a larger explicit value."""
    base = (
        float(configured_timeout)
        if configured_timeout is not None and configured_timeout > 0
        else DEFAULT_STREAM_STALE_TIMEOUT_SECONDS
    )
    floor = get_reasoning_stale_timeout_floor(model) or 0.0
    effort_floor = _EFFORT_STALE_FLOORS.get((reasoning_effort or "").strip().lower(), 0.0)
    return max(base, floor, effort_floor)


@dataclass(frozen=True)
class Deadline:
    """Immutable monotonic clock deadline."""

    expires_at: float

    @classmethod
    def from_seconds(cls, seconds: float) -> Deadline:
        if seconds < 0:
            raise ValueError(f"Deadline duration must be >= 0, got {seconds}")
        return cls(expires_at=time.monotonic() + float(seconds))

    def remaining(self) -> float:
        """Seconds remaining before expiration (clamped to ``0.0``)."""
        return max(0.0, self.expires_at - time.monotonic())

    def expired(self) -> bool:
        """Return ``True`` once the monotonic deadline has passed."""
        return time.monotonic() >= self.expires_at

    def check(self, message: str = "Operation timed out") -> None:
        """Raise ``TimeoutError`` if this deadline has expired."""
        if self.expired():
            raise TimeoutError(message)
