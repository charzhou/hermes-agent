"""Leak-safe async/sync bridging utilities.

Harvested from Hermes's ``agent/async_utils.py`` and plugin async resolution
helpers. Ensures unscheduled coroutines are always closed (preventing
``RuntimeWarning: coroutine was never awaited``) and supports executing
coroutines from synchronous callers even when an event loop is already running
on the current thread.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import Future
from typing import Any, TypeVar

from hermes_core.runtime.execution import run_blocking

__all__ = [
    "aresolve_maybe_awaitable",
    "consume_detached_task_result",
    "resolve_maybe_awaitable",
    "run_async_in_sync",
    "safe_schedule_threadsafe",
]

_DEFAULT_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")


def _close_if_coroutine(obj: Any) -> None:
    if asyncio.iscoroutine(obj):
        try:
            obj.close()
        except Exception:
            pass


def safe_schedule_threadsafe(
    coro: Coroutine[Any, Any, _T],
    loop: asyncio.AbstractEventLoop | None,
    *,
    logger: logging.Logger | None = None,
    log_message: str = "Failed to schedule coroutine on loop",
    log_level: int = logging.DEBUG,
) -> Future[_T] | None:
    """Schedule ``coro`` on ``loop`` from a sync context, closing it on failure.

    Returns the ``concurrent.futures.Future`` on success, or ``None`` if the
    loop is ``None`` or already closed.
    """
    log = logger if logger is not None else _DEFAULT_LOGGER
    try:
        if loop is None:
            raise RuntimeError("loop is None")
        return asyncio.run_coroutine_threadsafe(coro, loop)
    except Exception as exc:
        _close_if_coroutine(coro)
        log.log(log_level, "%s: %s", log_message, exc)
        return None


def consume_detached_task_result(task: asyncio.Future[Any]) -> None:
    """Done-callback for detached/cancelled tasks so asyncio never logs
    ``Task exception was never retrieved``."""
    try:
        task.exception()
    except asyncio.CancelledError, Exception:
        pass


async def _await_with_timeout(awaitable: Awaitable[_T], timeout: float | None) -> _T:
    if timeout is None:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout)


def run_async_in_sync(awaitable: Awaitable[_T], *, timeout: float | None = None) -> _T:
    """Execute an awaitable from synchronous code safely, even inside a running loop.

    - When no event loop is running on the calling thread, runs directly via
      ``asyncio.run(...)``.
    - When an event loop IS already running on the calling thread, runs in a
      short-lived daemon thread with its own event loop while propagating the
      caller's ``contextvars``.
    """
    if not inspect.isawaitable(awaitable):
        raise TypeError(f"Expected an awaitable, got {type(awaitable).__name__}")

    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if not loop_running:
        return asyncio.run(_await_with_timeout(awaitable, timeout))

    outcome: dict[str, Any] = {}
    failure: dict[str, BaseException] = {}
    done = threading.Event()
    ctx = contextvars.copy_context()

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(_await_with_timeout(awaitable, timeout))
        except BaseException as exc:
            failure["exc"] = exc
        finally:
            done.set()

    thread = threading.Thread(
        target=ctx.run,
        args=(_runner,),
        name="hermes-core-async-bridge",
        daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:
        _close_if_coroutine(awaitable)
        raise

    # Wait slightly longer than inner timeout so asyncio.wait_for raises cleanly
    wait_budget = None if timeout is None else timeout + 1.0
    if not done.wait(timeout=wait_budget):
        raise TimeoutError(f"Async operation did not complete within {timeout}s")
    if "exc" in failure:
        raise failure["exc"]
    return outcome.get("value")  # type: ignore[return-value]


def resolve_maybe_awaitable(value: _T | Awaitable[_T], *, timeout: float | None = None) -> _T:
    """Return ``value`` directly if sync, or resolve it via :func:`run_async_in_sync` if awaitable."""
    if inspect.isawaitable(value):
        return run_async_in_sync(value, timeout=timeout)
    return value


async def aresolve_maybe_awaitable(value: _T | Awaitable[_T]) -> _T:
    """Await ``value`` if awaitable, otherwise return it directly."""
    if inspect.isawaitable(value):
        return await value
    return value


def _timed_worker(callback: Callable[[], Any]) -> Future[Any]:
    """Dispatch a bounded wait without joining an uncooperative callback on timeout."""
    result: Future[Any] = Future()

    def invoke() -> None:
        if not result.set_running_or_notify_cancel():
            return
        try:
            value = callback()
        except BaseException as exc:
            result.set_exception(exc)
        else:
            result.set_result(value)

    threading.Thread(target=contextvars.copy_context().run, args=(invoke,), name="hermes-deadline", daemon=True).start()
    return result


def _discard_late_value(result: Future[Any] | asyncio.Future[Any]) -> None:
    try:
        _close_if_coroutine(result.result())
    except BaseException:
        # The waiter already timed out or was cancelled.
        pass


def call_with_timeout(callback: Callable[[], Any], timeout: float | None) -> Any:
    """Bound invocation and resolution together, including blocking synchronous work."""
    if timeout is None:
        return resolve_maybe_awaitable(callback())
    if not timeout > 0:
        raise TimeoutError("Callback deadline expired")
    deadline = time.monotonic() + timeout

    def invoke() -> Any:
        if time.monotonic() >= deadline:
            raise TimeoutError("Callback deadline expired")
        raw = callback()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _close_if_coroutine(raw)
            raise TimeoutError("Callback deadline expired")
        return resolve_maybe_awaitable(raw, timeout=remaining)

    future = _timed_worker(invoke)
    try:
        value = future.result(timeout=max(0, deadline - time.monotonic()))
    except TimeoutError:
        future.cancel()
        raise TimeoutError(f"Callback timed out after {timeout:g}s") from None
    if time.monotonic() >= deadline:
        raise TimeoutError(f"Callback timed out after {timeout:g}s")
    return value


async def acall_with_timeout(
    callback: Callable[[], Any], timeout: float | None, *, native_async: bool = False, tool: bool = False,
) -> Any:
    """Offload sync work and resolve any resulting coroutine on the caller's event loop."""
    if timeout is not None and not timeout > 0:
        raise TimeoutError("Callback deadline expired")
    async with asyncio.timeout(timeout) as scope:
        if native_async:
            raw = callback()
        else:
            # Untimed tools can use a dedicated executor. A timed
            # call must not block loop shutdown if a host callback never returns.
            pending = _timed_worker(callback) if timeout is not None else None
            worker = (
                asyncio.wrap_future(pending)
                if pending is not None
                else asyncio.create_task(run_blocking("tools", callback) if tool else asyncio.to_thread(callback))
            )
            try:
                raw = await asyncio.shield(worker)
            except asyncio.CancelledError:
                if pending is not None:
                    # Late coroutine cleanup must also work after the loop is closed.
                    pending.cancel()
                    pending.add_done_callback(_discard_late_value)
                    worker.add_done_callback(consume_detached_task_result)
                else:
                    worker.add_done_callback(_discard_late_value)
                raise
        value = await aresolve_maybe_awaitable(raw)
        # Do not accept a late result if a callback ignored cancellation or blocked the loop.
        if scope.expired() or (scope.when() is not None and asyncio.get_running_loop().time() >= scope.when()):
            raise TimeoutError("Callback deadline expired")
        return value
