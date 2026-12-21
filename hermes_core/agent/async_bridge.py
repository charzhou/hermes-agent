"""Async turn execution and ordered, lossless event delivery for native and sync agents."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from hermes_core.events import EventCallback, StreamEvent

logger = logging.getLogger(__name__)

_SENTINEL = object()
_DEFAULT_STREAM_QUEUE_MAXSIZE = 1024
_DRAIN_BATCH = 64


class _EventBuffer:
    """Preserve callback order and apply backpressure to threaded producers.

    A synchronous callback on the consumer loop cannot wait for that same loop.
    Such bursts can exceed the high-water mark until the producer next yields.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._owner = threading.get_ident()
        self._items: deque[Any] = deque()
        self._condition = threading.Condition()
        self._available = asyncio.Event()
        self._closed = False

    def put(self, item: Any) -> None:
        on_loop = threading.get_ident() == self._owner
        with self._condition:
            while not on_loop and not self._closed and len(self._items) >= _DEFAULT_STREAM_QUEUE_MAXSIZE:
                self._condition.wait()
            if self._closed:
                return
            notify = not self._items
            self._items.append(item)
        if notify:
            if on_loop:
                self._available.set()
            else:
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._available.set)

    async def get_batch(self) -> deque[Any] | list[Any]:
        """Drain already queued callbacks without waiting for a batch to fill."""
        while True:
            with self._condition:
                if self._items:
                    size = len(self._items)
                    if size <= _DRAIN_BATCH:
                        batch, self._items = self._items, deque()
                    else:
                        batch = [self._items.popleft() for _ in range(_DRAIN_BATCH)]
                    if size >= _DEFAULT_STREAM_QUEUE_MAXSIZE and len(self._items) < _DEFAULT_STREAM_QUEUE_MAXSIZE:
                        self._condition.notify_all()
                    return batch
                self._available.clear()
            await self._available.wait()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._items.clear()
            self._condition.notify_all()


def _invoke_interrupt(agent: Any, reason: str) -> None:
    """Signal hard cancellation to ``agent`` without raising."""
    try:
        interrupt_fn = getattr(agent, "interrupt", None)
        if callable(interrupt_fn):
            try:
                interrupt_fn(reason=reason, hard_cancel=True)
            except TypeError:
                interrupt_fn(reason)
    except Exception:
        logger.debug("async_bridge: agent.interrupt failed", exc_info=True)


async def arun_conversation(
    agent: Any,
    user_message: Any,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    system_message: str | None = None,
    event_callback: EventCallback | None = None,
    **kwargs: Any,
) -> Any:
    """Run one conversation turn asynchronously with clean cancellation propagation.

    Uses ``agent._arun_conversation_native(...)`` directly on the caller's event loop
    when available (zero OS thread per session), falling back to a worker thread for
    legacy/custom synchronous duck-typed agents.
    """
    native_fn = getattr(agent, "_arun_conversation_native", None)
    if callable(native_fn):
        acquired_flag = [False]
        task = asyncio.create_task(
            native_fn(
                user_message,
                conversation_history=conversation_history,
                system_message=system_message,
                event_callback=event_callback,
                _acquired_flag=acquired_flag,
                **kwargs,
            )
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if acquired_flag[0] and not task.done():
                _invoke_interrupt(agent, "asyncio task cancelled")
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                except BaseException:
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            else:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
            raise

    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()

    def _run() -> Any:
        return ctx.run(
            agent.run_conversation,
            user_message,
            conversation_history=conversation_history,
            system_message=system_message,
            event_callback=event_callback,
            **kwargs,
        )

    fut = loop.run_in_executor(None, _run)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        if not fut.done():
            _invoke_interrupt(agent, "asyncio task cancelled")
        # Give the worker a brief window to unwind cleanly without blocking forever.
        try:
            await asyncio.wait_for(fut, timeout=2.0)
        except Exception:
            pass
        raise


async def astream(
    agent: Any,
    user_message: Any,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    system_message: str | None = None,
    event_callback: EventCallback | None = None,
    **kwargs: Any,
) -> AsyncIterator[StreamEvent]:
    """Stream typed :class:`StreamEvent` objects asynchronously during a conversation turn.

    Uses native ``asyncio.Task`` execution when ``agent`` supports
    ``_arun_conversation_native`` (zero worker threads per session), with a
    thread-bridge fallback for duck-typed synchronous agents. Cancelling the
    consuming task or closing the async iterator early triggers
    ``agent.interrupt(hard_cancel=True)`` at most once so execution terminates cleanly.
    """
    buffer = _EventBuffer()
    worker_error: list[BaseException] = []
    acquired_flag = [False]

    def _callback(event: StreamEvent) -> None:
        if event_callback is not None and event_callback is not getattr(agent, "event_callback", None):
            try:
                event_callback(event)
            except Exception:
                logger.debug("async_bridge: caller event_callback failed", exc_info=True)
        buffer.put(event)

    turn_args = dict(
        conversation_history=conversation_history,
        system_message=system_message,
        event_callback=_callback,
        **kwargs,
    )
    native_fn = getattr(agent, "_arun_conversation_native", None)
    task = None
    thread = None
    if callable(native_fn):
        async def _runner() -> None:
            try:
                await native_fn(user_message, _acquired_flag=acquired_flag, **turn_args)
            except BaseException as exc:
                worker_error.append(exc)
            finally:
                buffer.put(_SENTINEL)

        task = asyncio.create_task(_runner())
    else:
        ctx = contextvars.copy_context()

        def _worker() -> None:
            try:
                acquired_flag[0] = True
                ctx.run(agent.run_conversation, user_message, **turn_args)
            except BaseException as exc:
                worker_error.append(exc)
            finally:
                acquired_flag[0] = False
                buffer.put(_SENTINEL)

        thread = threading.Thread(
            target=_worker,
            name=f"hermes-astream-{getattr(agent, 'session_id', 'session')}"[:40],
            daemon=True,
        )
        thread.start()

    try:
        while True:
            for item in await buffer.get_batch():
                if item is _SENTINEL:
                    if worker_error:
                        raise worker_error[0]
                    return
                yield item
    finally:
        buffer.close()
        # A completed stream can still have unread events. Only signal a
        # cancellation while its own turn holds the agent's turn lock.
        active = acquired_flag[0] and (task is None or not task.done())
        if active:
            _invoke_interrupt(agent, "async stream closed")
        if task is not None and not task.done():
            if active:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if thread is not None:
            await asyncio.to_thread(thread.join, 1.0)


__all__ = [
    "arun_conversation",
    "astream",
]
