"""Retry utilities — decorrelated jittered backoff and provider cooldown parsing.

Zero process-global mutable state: uses ``random.SystemRandom`` for thread-safe,
decorrelated jitter across concurrent agent instances.
"""

from __future__ import annotations

import random
import re
import time
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Optional

_SYSTEM_RNG = random.SystemRandom()

LIVE_RETRY_WAIT_CAP_S = 60.0
RETRY_AFTER_CAP_S = 600.0


def parse_retry_after_seconds(value_or_headers: Any) -> Optional[float]:
    """Parse a ``Retry-After`` value (numeric / HTTP-date) or headers mapping into seconds."""
    raw = value_or_headers
    if raw is not None and not isinstance(raw, (str, int, float)):
        getter = getattr(raw, "get", None)
        if not callable(getter):
            return None
        try:
            raw = getter("Retry-After")
            if raw is None:
                raw = getter("retry-after")
        except Exception:
            return None
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except (TypeError, ValueError):
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


_QUOTA_RESET_DELAY_RE = re.compile(r"quotaResetDelay[:\s\"]+(\d+(?:\.\d+)?)(ms|s)", re.IGNORECASE)
_UNIT_END = r"(?![a-z])"
_RESETS_IN_RE = re.compile(
    r"(?:resets?|try\s+again|retry|available(?:\s+again)?)\s+(?:in|after)\s+"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:d|day|days){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds){_UNIT_END})?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:ms|msec|milliseconds){_UNIT_END})?",
    re.IGNORECASE,
)
_RESETS_AT_RE = re.compile(
    r"(?:resets?|try\s+again|retry|available(?:\s+again)?)\s+(?:at|on)\s+"
    r"(?:(\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?)"
    r"|(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?:\s*\(?(utc|gmt|z)\)?)?)(?![\d:])",
    re.IGNORECASE,
)
_RETRY_AFTER_SECONDS_RE = re.compile(
    r"retry\s+(?:after\s+)?(\d+(?:\.\d+)?)\s*(?:sec|secs|seconds|s\b)",
    re.IGNORECASE,
)
_RESETS_IN_SECONDS_FIELD_RE = re.compile(r"resets_in_seconds\W{1,4}(\d+(?:\.\d+)?)", re.IGNORECASE)


def _quota_reset_seconds(match: re.Match[str]) -> float:
    value = float(match.group(1))
    return value / 1000.0 if match.group(2).lower() == "ms" else value


def _resets_in_seconds(match: re.Match[str]) -> Optional[float]:
    if not any(match.groups()):
        return None
    days, hours, minutes, seconds, millis = (float(g or 0) for g in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _resets_at_seconds(match: re.Match[str]) -> Optional[float]:
    iso, hour, minute, meridiem, utc = match.groups()
    now = datetime.now(UTC)
    if iso:
        try:
            when = datetime.fromisoformat(iso.upper().replace(" ", "T"))
        except ValueError:
            return None
        when = when if when.tzinfo else when.astimezone()
        return max(0.0, (when - now).total_seconds())
    if minute is None and meridiem is None:
        return None
    hour_value = int(hour)
    if meridiem:
        if not 1 <= hour_value <= 12:
            return None
        hour_value = hour_value % 12 + (12 if meridiem.lower().startswith("p") else 0)
    if hour_value > 23 or int(minute or 0) > 59:
        return None
    local_now = now if utc else now.astimezone()
    when = local_now.replace(hour=hour_value, minute=int(minute or 0), second=0, microsecond=0)
    if when <= local_now:
        when += timedelta(days=1)
    return (when - local_now).total_seconds()


RETRY_DELAY_PATTERNS = (
    (_QUOTA_RESET_DELAY_RE, _quota_reset_seconds),
    (_RETRY_AFTER_SECONDS_RE, lambda m: float(m.group(1))),
    (_RESETS_IN_SECONDS_FIELD_RE, lambda m: float(m.group(1))),
    (_RESETS_IN_RE, _resets_in_seconds),
    (_RESETS_AT_RE, _resets_at_seconds),
)


def format_reset_window(seconds: float) -> str:
    """Format a wait window as ``~Nh`` or ``~N min`` (ceilinged)."""
    whole = max(1, int(seconds))
    return f"~{-(-whole // 3600)}h" if whole >= 3600 else f"~{-(-whole // 60)} min"


def reset_delay_from_message(message: str) -> Optional[float]:
    """Extract seconds-until-reset from free-text provider error messages, or ``None``."""
    if not message:
        return None
    for pattern, to_seconds in RETRY_DELAY_PATTERNS:
        for match in pattern.finditer(message):
            seconds = to_seconds(match)
            if seconds is not None:
                return seconds
    return None


def jittered_backoff(
    attempt: int,
    *,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    jitter_ratio: float = 0.5,
) -> float:
    """Compute ``min(base * 2^(attempt-1), max_delay) + uniform(0, jitter_ratio * delay)``.

    ``attempt`` is 1-based.
    """
    exponent = max(0, attempt - 1)
    if base_delay <= 0:
        return 0.0
    delay = max_delay if exponent >= 63 else min(base_delay * (2**exponent), max_delay)
    if jitter_ratio <= 0:
        return delay
    return delay + _SYSTEM_RNG.uniform(0.0, jitter_ratio * delay)


def provider_retry_after_seconds(error: Any) -> Optional[float]:
    """Extract provider-declared cooldown from ``Retry-After`` header or ``retry_after`` body field."""
    value = parse_retry_after_seconds(getattr(getattr(error, "response", None), "headers", None))
    if value is None:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            nested = body.get("error")
            value = parse_retry_after_seconds(
                (nested if isinstance(nested, dict) else body).get("retry_after")
            )
            if value is None and isinstance(nested, dict):
                value = parse_retry_after_seconds(body.get("retry_after"))
    if value is None or value <= 0:
        value = reset_delay_from_message(str(error or ""))
    if value is None or value <= 0:
        return None
    return min(value, RETRY_AFTER_CAP_S)


def interruptible_sleep(
    seconds: float,
    *,
    is_interrupted: Optional[Callable[[], bool]] = None,
    poll_interval: float = 0.1,
) -> bool:
    """Sleep up to ``seconds``, waking early if ``is_interrupted()`` becomes True.

    Returns ``True`` if interrupted before the full duration elapsed, ``False`` otherwise.
    """
    if seconds <= 0:
        return bool(is_interrupted and is_interrupted())
    deadline = time.monotonic() + seconds
    step = max(0.01, min(poll_interval, seconds))
    while True:
        if is_interrupted and is_interrupted():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(step, remaining))


__all__ = [
    "LIVE_RETRY_WAIT_CAP_S",
    "RETRY_AFTER_CAP_S",
    "RETRY_DELAY_PATTERNS",
    "format_reset_window",
    "interruptible_sleep",
    "jittered_backoff",
    "parse_retry_after_seconds",
    "provider_retry_after_seconds",
    "reset_delay_from_message",
]
