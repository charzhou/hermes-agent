"""Per-agent execution context, thread-safe cancellation, and context propagation.

Replaces process-global thread-id interrupt tables with explicit, composable
``InterruptToken`` instances that propagate cleanly to tool workers, HTTP
requests, and delegated child agents without cross-tenant interference.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from hermes_core.runtime.execution import ExecutionPools

__all__ = [
    "InterruptToken",
    "RunContext",
    "bind_run_context",
    "current_run_context",
    "propagate_context_to_thread",
    "spawn_context_thread",
]

logger = logging.getLogger(__name__)
_F = TypeVar("_F", bound=Callable[..., Any])


class InterruptToken:
    """Thread-safe cancellation and foreground-yield signal scoped to one agent turn.

    Features:
    - Distinguish soft interrupts (e.g. incoming turn replacement) from hard
      cancels (explicit stop / ``asyncio.CancelledError``).
    - Register abort callbacks (closing HTTP sockets, killing child processes)
      that fire immediately if the token is already triggered or when triggered.
    - Create linked child tokens for delegated subagents: cancelling the parent
      fans out to all live children, while cancelling a child never cancels its
      parent.
    - Support cooperative foreground-yield requests (for mid-turn ``/steer``
      while a long-running foreground terminal command is executing).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._hard_cancel = False
        self._callbacks_fired = False
        self._reason: str | None = None
        self._message: str | None = None
        self._yield_requested = False
        self._callbacks: list[Callable[[], None]] = []
        self._children: list[InterruptToken] = []

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    @property
    def message(self) -> str | None:
        with self._lock:
            return self._message

    def is_set(self) -> bool:
        """Return ``True`` if an interrupt has been requested."""
        return self._event.is_set()

    def is_interrupted(self) -> bool:
        """Alias for :meth:`is_set`."""
        return self._event.is_set()

    def is_hard_cancel(self) -> bool:
        """Return ``True`` if an explicit hard cancellation was requested."""
        with self._lock:
            return self._event.is_set() and self._hard_cancel

    def wait(self, timeout: float | None = None) -> bool:
        """Block until interrupted or ``timeout`` seconds elapse."""
        return self._event.wait(timeout=timeout)

    def trigger(
        self,
        reason: str | None = None,
        *,
        message: str | None = None,
        hard_cancel: bool = False,
    ) -> None:
        """Signal interruption, invoke registered callbacks at most once per trigger transition,
        and fan out to linked child tokens."""
        with self._lock:
            was_set = self._event.is_set()
            was_hard = self._hard_cancel
            upgraded_to_hard = hard_cancel and not was_hard
            if not (was_set and was_hard):
                if reason is not None or self._reason is None:
                    self._reason = reason or ("explicit stop requested" if hard_cancel else "interrupted")
                if message is not None:
                    self._message = message
            if hard_cancel:
                self._hard_cancel = True
            self._event.set()
            if not self._callbacks_fired:
                self._callbacks_fired = True
                callbacks = list(self._callbacks)
            else:
                callbacks = []
            children = list(self._children) if (not was_set or upgraded_to_hard) else []

        for cb in callbacks:
            try:
                cb()
            except Exception:
                logger.debug("Interrupt callback failed", exc_info=True)
        for child in children:
            child.trigger(reason=reason, message=message, hard_cancel=hard_cancel)

    def cancel(self, reason: str | None = None, *, message: str | None = None) -> None:
        """Shorthand for a hard cancellation."""
        self.trigger(reason=reason or "explicit stop requested", message=message, hard_cancel=True)

    def clear(self) -> None:
        """Reset the interrupt and yield state for a new turn."""
        with self._lock:
            self._event.clear()
            self._hard_cancel = False
            self._callbacks_fired = False
            self._reason = None
            self._message = None
            self._yield_requested = False

    def request_yield(self) -> None:
        """Ask a foreground command to yield to background without killing it."""
        with self._lock:
            self._yield_requested = True

    def yield_requested(self) -> bool:
        """Return whether a foreground yield is pending without consuming it."""
        with self._lock:
            return self._yield_requested

    def consume_yield(self) -> bool:
        """Atomically consume a pending foreground yield request."""
        with self._lock:
            if self._yield_requested:
                self._yield_requested = False
                return True
            return False

    def register_callback(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a callback fired on interruption; returns an unregister function.

        If this token is already triggered, ``callback`` is invoked immediately
        before returning a no-op unregister handle.
        """
        fire_now = False
        with self._lock:
            if self._event.is_set():
                fire_now = True
            else:
                self._callbacks.append(callback)
        if fire_now:
            try:
                callback()
            except Exception:
                logger.debug("Immediate interrupt callback failed", exc_info=True)
            return lambda: None

        def _unregister() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return _unregister

    def create_child(self) -> InterruptToken:
        """Create a child token linked to this parent's cancellation fan-out."""
        child = InterruptToken()
        with self._lock:
            already_set = self._event.is_set()
            hard = self._hard_cancel
            reason = self._reason
            message = self._message
            self._children.append(child)
        if already_set:
            child.trigger(reason=reason, message=message, hard_cancel=hard)
        return child

    def detach_child(self, child: InterruptToken) -> None:
        """Detach a completed child token from this parent's fan-out list."""
        with self._lock:
            try:
                self._children.remove(child)
            except ValueError:
                pass


@dataclass
class RunContext:
    """Per-turn execution metadata propagated across worker threads via ``contextvars``."""

    session_id: str = ""
    turn_id: str = ""
    iteration: int = 0
    interrupt_token: InterruptToken = field(default_factory=InterruptToken)
    metadata: dict[str, Any] = field(default_factory=dict)
    execution_pools: ExecutionPools | None = None


_CURRENT_RUN_CONTEXT: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar(
    "hermes_core_run_context",
    default=None,
)


def current_run_context() -> RunContext | None:
    """Return the active ``RunContext`` for this thread/task, or ``None``."""
    return _CURRENT_RUN_CONTEXT.get()


@contextlib.contextmanager
def bind_run_context(ctx: RunContext) -> Iterator[RunContext]:
    """Bind ``ctx`` for the duration of the ``with`` block."""
    token = _CURRENT_RUN_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_RUN_CONTEXT.reset(token)


def propagate_context_to_thread(fn: _F) -> _F:
    """Snapshot current ``contextvars`` so a worker thread inherits this ``RunContext``."""
    ctx = contextvars.copy_context()

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return ctx.run(fn, *args, **kwargs)

    return _wrapped  # type: ignore[return-value]


def spawn_context_thread(
    target: Callable[..., Any],
    *,
    name: str,
    daemon: bool = True,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> threading.Thread:
    """Create an unstarted ``Thread`` that runs ``target`` under the caller's ``contextvars``."""
    ctx = contextvars.copy_context()
    return threading.Thread(
        target=ctx.run,
        args=(target, *args),
        kwargs=kwargs or {},
        name=name,
        daemon=daemon,
    )
