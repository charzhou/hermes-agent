"""Per-agent and shared parent+child iteration budget tracking.

Provides a thread-safe consume/refund counter with an optional one-turn grace call
when the iteration budget runs out so the agent can produce a final wrap-up response.
"""

from __future__ import annotations

import math
import threading


def normalize_budget_warning_ratio(value: object) -> float | None:
    """Return a finite ratio strictly between 0 and 1, or ``None`` when disabled/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        ratio = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return ratio if math.isfinite(ratio) and 0.0 < ratio < 1.0 else None


class IterationBudget:
    """Thread-safe iteration counter shared across an agent and its delegated children.

    Programmatic tool-calling turns (e.g. ``execute_code``) or non-progress restarts
    can refund an iteration via :meth:`refund` so they do not starve the turn budget.
    """

    def __init__(self, max_total: int) -> None:
        if isinstance(max_total, bool) or not isinstance(max_total, int) or max_total < 0:
            raise ValueError(f"max_total must be a non-negative int, got {max_total!r}")
        self.max_total = max_total
        self._used = 0
        self._lock = threading.Lock()

    def consume(self, n: int = 1) -> bool:
        """Attempt to consume ``n`` iteration(s). Returns ``True`` if allowed."""
        if n <= 0:
            return True
        with self._lock:
            if self._used + n > self.max_total:
                return False
            self._used += n
            return True

    def refund(self, n: int = 1) -> None:
        """Return ``n`` previously consumed iteration(s) back to the budget."""
        if n <= 0:
            return
        with self._lock:
            self._used = max(0, self._used - n)

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_total - self._used)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._used >= self.max_total

    @property
    def usage_ratio(self) -> float:
        with self._lock:
            if self.max_total <= 0:
                return 1.0
            return min(1.0, self._used / self.max_total)

    def snapshot(self) -> dict[str, int]:
        """Return an atomic snapshot of ``used``, ``remaining``, and ``max_total``."""
        with self._lock:
            return {
                "used": self._used,
                "remaining": max(0, self.max_total - self._used),
                "max_total": self.max_total,
            }


def allows_another_model_call(
    api_call_count: int,
    max_iterations: int,
    iteration_budget: IterationBudget,
    *,
    grace_call: bool = False,
) -> bool:
    """Return True when the loop may issue another model call.

    Allowed when both local ``api_call_count < max_iterations`` and shared
    ``iteration_budget.remaining > 0``, or when a one-turn grace call is armed.
    """
    return (api_call_count < max_iterations and iteration_budget.remaining > 0) or bool(grace_call)


__all__ = [
    "IterationBudget",
    "allows_another_model_call",
    "normalize_budget_warning_ratio",
]
