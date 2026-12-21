"""Host-owned executors for blocking work in otherwise asynchronous turns."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

_T = TypeVar("_T")


type _Write = tuple[contextvars.Context, Callable[..., Any], tuple[Any, ...]]
type _Outcomes = list[tuple[Any, BaseException | None]]


def _write_batch(jobs: list[_Write]) -> _Outcomes:
    # Each store method retains its own transaction and isolated run context.
    outcomes: _Outcomes = []
    for ctx, fn, args in jobs:
        try:
            outcomes.append((ctx.run(fn, *args), None))
        except (Exception, asyncio.CancelledError) as exc:
            outcomes.append((None, exc))
    return outcomes


class _StorageBatches(threading.local):
    """Only callers sharing the same pools and loop may share a dispatch."""

    current: tuple[list[_Write], asyncio.Task[_Outcomes]] | None = None

    async def submit(self, pool: ThreadPoolExecutor, size: int, job: _Write) -> Any:
        loop = asyncio.get_running_loop()
        if self.current is None or self.current[1].get_loop() is not loop or len(self.current[0]) >= size:
            jobs: list[_Write] = []
            # Start on the next loop tick, without a timer or a wait for more work.
            task = asyncio.create_task(self._dispatch(pool, jobs), eager_start=False)
            self.current = jobs, task
        jobs, task = self.current
        index = len(jobs)
        jobs.append(job)
        value, error = (await drain_on_cancel(task))[index]
        if error is not None:
            raise error
        return value

    async def _dispatch(self, pool: ThreadPoolExecutor, jobs: list[_Write]) -> _Outcomes:
        if self.current is not None and self.current[0] is jobs:
            self.current = None
        future = asyncio.get_running_loop().run_in_executor(pool, _write_batch, jobs)
        return await drain_on_cancel(future)


@dataclass(frozen=True, slots=True)
class ExecutionPools:
    """Optional per-worker thread pools. The host owns their lifetimes.

    Native async calls stay on the event loop. Omitted model and tool pools
    retain asyncio's default executor. Storage offload is explicitly opt-in
    because a custom store may require access from its creating thread.
    """

    model: ThreadPoolExecutor | None = None
    tools: ThreadPoolExecutor | None = None
    storage: ThreadPoolExecutor | None = None
    storage_batch_size: int = 1
    _batches: _StorageBatches | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.storage_batch_size) is not int or self.storage_batch_size < 1:
            raise ValueError("storage_batch_size must be a positive integer")
        if self.storage_batch_size > 1:
            if self.storage is None:
                raise ValueError("storage batching requires a storage executor")
            object.__setattr__(self, "_batches", _StorageBatches())


class WorkInterrupted(InterruptedError):
    """The turn stopped before a queued worker started its operation."""


async def run_blocking(
    kind: Literal["model", "tools", "context_tool"], fn: Callable[..., _T], /, *args: Any, **kwargs: Any,
) -> _T:
    """Preserve the calling turn's context even on a host-supplied pool."""
    from hermes_core.runtime.context import current_run_context

    ctx = current_run_context()
    pools = ctx.execution_pools if ctx is not None else None
    executor = getattr(pools, "tools" if kind == "context_tool" else kind) if pools is not None else None

    def invoke() -> _T:
        # Registered tools already check their handler token and return a structured result.
        if kind != "tools" and ctx is not None and ctx.interrupt_token.is_set():
            raise WorkInterrupted("Turn interrupted before starting queued work")
        return fn(*args, **kwargs)

    if executor is None:
        return await asyncio.to_thread(invoke)
    return await asyncio.get_running_loop().run_in_executor(executor, contextvars.copy_context().run, invoke)


async def run_storage(
    pools: ExecutionPools | None, fn: Callable[..., _T], /, *args: Any,
) -> _T:
    """Never abandon an ordered write when cancelling a turn.

    The next owner of the turn lock must see the committed revision even if
    cancellation arrives during a database write or while it is queued.
    """
    if pools is None or pools.storage is None:
        return fn(*args)
    ctx = contextvars.copy_context()
    if pools._batches is not None:
        return await pools._batches.submit(pools.storage, pools.storage_batch_size, (ctx, fn, args))
    pending = asyncio.get_running_loop().run_in_executor(pools.storage, ctx.run, fn, *args)
    return await drain_on_cancel(pending)


async def drain_on_cancel(pending: asyncio.Future[_T]) -> _T:
    """Finish an already submitted commit or teardown before releasing its owner."""
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                continue
        if not pending.cancelled():
            pending.result()
        raise
