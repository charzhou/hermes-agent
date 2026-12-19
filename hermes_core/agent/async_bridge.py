"""First-class async bridge for ``hermes-core`` synchronous turn execution.

Provides:
- :func:`arun_conversation`: executes ``agent.run_conversation(...)`` in a dedicated
  worker thread (preserving ``contextvars``) while propagating ``asyncio.CancelledError``
  directly into ``agent.interrupt(hard_cancel=True)``.
- :func:`astream`: bridges real-time :class:`StreamEvent` emissions from the worker
  thread into an ``asyncio.Queue`` via ``loop.call_soon_threadsafe``, yielding typed
  events as tokens, tool calls, and lifecycle milestones arrive, with clean cancellation
  and exception propagation.
"""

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
            if acquired_flag[0]:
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
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=_DEFAULT_STREAM_QUEUE_MAXSIZE)
    worker_error: list[BaseException] = []
    closed = threading.Event()
    interrupted = False

    def _interrupt_once(reason: str) -> None:
        nonlocal interrupted
        if interrupted:
            return
        interrupted = True
        _invoke_interrupt(agent, reason)

    def _put_bounded(item: Any, is_sentinel: bool = False) -> None:
        if not is_sentinel and closed.is_set():
            return
        if queue.full():
            try:
                dropped = queue.get_nowait()
                if dropped is _SENTINEL:
                    queue.put_nowait(_SENTINEL)
                    return
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    native_fn = getattr(agent, "_arun_conversation_native", None)
    if callable(native_fn):
        loop_thread_id = threading.get_ident()
        acquired_flag = [False]
        pending: deque[tuple[Any, bool]] = deque()

        def _drain_pending() -> None:
            while True:
                try:
                    item, is_sentinel = pending.popleft()
                except IndexError:
                    break
                _put_bounded(item, is_sentinel)

        def _native_enqueue(item: Any, *, is_sentinel: bool = False) -> None:
            if not is_sentinel and closed.is_set():
                return
            pending.append((item, is_sentinel))
            if threading.get_ident() == loop_thread_id:
                _drain_pending()
            else:
                try:
                    loop.call_soon_threadsafe(_drain_pending)
                except RuntimeError:
                    pass

        def _native_callback(event: StreamEvent) -> None:
            if event_callback is not None:
                try:
                    event_callback(event)
                except Exception:
                    logger.debug("async_bridge: caller event_callback failed", exc_info=True)
            _native_enqueue(event)

        async def _runner() -> None:
            try:
                await native_fn(
                    user_message,
                    conversation_history=conversation_history,
                    system_message=system_message,
                    event_callback=_native_callback,
                    _acquired_flag=acquired_flag,
                    **kwargs,
                )
            except BaseException as exc:
                worker_error.append(exc)
            finally:
                _native_enqueue(_SENTINEL, is_sentinel=True)

        task = asyncio.create_task(_runner())
        finished = False
        try:
            while True:
                item = await queue.get()
                if item is _SENTINEL:
                    finished = True
                    break
                yield item
            if worker_error:
                raise worker_error[0]
        except BaseException:
            if not finished:
                closed.set()
                if acquired_flag[0]:
                    _interrupt_once("async stream cancelled")
            raise
        finally:
            closed.set()
            if not finished:
                if acquired_flag[0]:
                    _interrupt_once("async stream closed")
            if not task.done():
                if acquired_flag[0]:
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
                    except BaseException:
                        task.cancel()
                        with contextlib.suppress(BaseException):
                            await task
                else:
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
        return

    def _enqueue(item: Any, *, is_sentinel: bool = False) -> None:
        if not is_sentinel and closed.is_set():
            return
        try:
            loop.call_soon_threadsafe(_put_bounded, item, is_sentinel)
        except RuntimeError:
            # Event loop already closed; ignore late notifications.
            pass

    def _bridged_callback(event: StreamEvent) -> None:
        if event_callback is not None:
            try:
                event_callback(event)
            except Exception:
                logger.debug("async_bridge: caller event_callback failed", exc_info=True)
        _enqueue(event)

    ctx = contextvars.copy_context()

    def _worker() -> None:
        try:
            ctx.run(
                agent.run_conversation,
                user_message,
                conversation_history=conversation_history,
                system_message=system_message,
                event_callback=_bridged_callback,
                **kwargs,
            )
        except BaseException as exc:
            worker_error.append(exc)
        finally:
            _enqueue(_SENTINEL, is_sentinel=True)

    thread = threading.Thread(
        target=_worker,
        name=f"hermes-astream-{getattr(agent, 'session_id', 'session')}"[:40],
        daemon=True,
    )
    thread.start()

    finished = False
    try:
        while True:
            item = await queue.get()
            if item is _SENTINEL:
                finished = True
                break
            yield item
        if worker_error:
            raise worker_error[0]
    except BaseException:
        if not finished:
            closed.set()
            _interrupt_once("async stream cancelled")
        raise
    finally:
        closed.set()
        if not finished:
            _interrupt_once("async stream closed")
        with contextlib.suppress(BaseException):
            await asyncio.to_thread(thread.join, 1.0)


__all__ = [
    "arun_conversation",
    "astream",
]
