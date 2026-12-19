"""Thread-safe, per-instance lifecycle hook registry for ``hermes-core``.

Harvested from Hermes's plugin dispatch contract:
- Additive payload evolution: callbacks declaring ``**kwargs`` receive all
  fields; callbacks with narrow signatures receive only the named parameters
  they declare (and single-arg positional-only callbacks receive the lone value).
- Async tolerance: ``async def`` callbacks are resolved cleanly in both sync
  (``fire`` / ``emit``) and async (``afire`` / ``aemit``) dispatch paths.
- Fail-closed policy hooks: exceptions or timeouts in ``pre_tool_call`` return
  a structured ``{"action": "block", "message": ...}`` directive rather than
  silently failing open.
- Zero global state: each ``AIAgent`` owns its own ``HookRegistry`` instance.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hermes_core.events import StreamEvent
from hermes_core.runtime.async_utils import aresolve_maybe_awaitable, resolve_maybe_awaitable

__all__ = [
    "FAIL_CLOSED_HOOKS",
    "HookEntry",
    "HookRegistry",
    "KNOWN_HOOKS",
]

logger = logging.getLogger(__name__)

KNOWN_HOOKS: frozenset[str] = frozenset({
    "pre_llm_call",
    "post_llm_call",
    "pre_tool_call",
    "post_tool_call",
    "pre_auxiliary_call",
    "post_auxiliary_call",
    "on_session_start",
    "on_session_end",
    "on_event",
})

FAIL_CLOSED_HOOKS: frozenset[str] = frozenset({"pre_tool_call"})


@dataclass(frozen=True, slots=True)
class _CallbackBindPlan:
    """Pre-analyzed parameter binding plan so ``inspect.signature`` runs once at ``register()``."""

    has_var_kw: bool
    kw_names: frozenset[str]
    pos_only_names: tuple[str, ...]
    single_pos_fallback: bool
    is_coro_fn: bool


def _compile_callback_plan(callback: Callable[..., Any]) -> _CallbackBindPlan:
    is_coro = inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(_unwrap_callback(callback))
    try:
        parameters = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        return _CallbackBindPlan(
            has_var_kw=True,
            kw_names=frozenset(),
            pos_only_names=(),
            single_pos_fallback=False,
            is_coro_fn=is_coro,
        )

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return _CallbackBindPlan(
            has_var_kw=True,
            kw_names=frozenset(),
            pos_only_names=(),
            single_pos_fallback=False,
            is_coro_fn=is_coro,
        )

    keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    kw_names = frozenset(name for name, p in parameters.items() if p.kind in keyword_kinds)
    pos_only = tuple(p.name for p in parameters.values() if p.kind == inspect.Parameter.POSITIONAL_ONLY)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in parameters.values())
    single_pos_fallback = (
        not pos_only
        and not has_var_pos
        and len(parameters) == 1
        and next(iter(parameters.values())).kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    return _CallbackBindPlan(
        has_var_kw=False,
        kw_names=kw_names,
        pos_only_names=pos_only,
        single_pos_fallback=single_pos_fallback,
        is_coro_fn=is_coro,
    )


def _bind_with_plan(
    plan: _CallbackBindPlan,
    payload: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if plan.has_var_kw:
        return (), dict(payload)

    kw_names = plan.kw_names
    bound_kwargs = {name: value for name, value in payload.items() if name in kw_names} if kw_names else {}

    if plan.pos_only_names:
        bound_args: list[Any] = []
        only_one = len(payload) == 1 and len(plan.pos_only_names) == 1
        for pname in plan.pos_only_names:
            if pname in payload:
                bound_args.append(payload[pname])
            elif only_one:
                bound_args.append(next(iter(payload.values())))
        return tuple(bound_args), bound_kwargs

    if not bound_kwargs and plan.single_pos_fallback and len(payload) == 1:
        return (next(iter(payload.values())),), {}

    return (), bound_kwargs


@dataclass(frozen=True, slots=True)
class HookEntry:
    """Registered callback metadata inside a ``HookRegistry``."""

    hook_name: str
    callback: Callable[..., Any]
    priority: int = 100
    owner: str | None = None
    seq: int = 0
    _bind_plan: _CallbackBindPlan | None = field(default=None, repr=False, compare=False)


def _unwrap_callback(cb: Callable[..., Any]) -> Callable[..., Any]:
    target = cb
    seen: set[int] = set()
    while isinstance(target, functools.partial) and id(target) not in seen:
        seen.add(id(target))
        target = target.func
    return target


def _callback_name(cb: Callable[..., Any]) -> str:
    name = getattr(cb, "__name__", None)
    if isinstance(name, str) and name:
        return name
    unwrapped = getattr(_unwrap_callback(cb), "__name__", None)
    return unwrapped if isinstance(unwrapped, str) and unwrapped else repr(cb)


def _prepare_callback_call(
    callback: Callable[..., Any],
    payload: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Bind ``payload`` to ``callback``'s declared signature without rejecting additive fields."""
    return _bind_with_plan(_compile_callback_plan(callback), payload)


def _prepare_entry_call(
    entry: HookEntry,
    payload: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], bool]:
    """Bind ``payload`` using ``entry``'s cached signature plan -> ``(args, kwargs, is_coro_fn)``."""
    plan = entry._bind_plan
    if plan is None:
        plan = _compile_callback_plan(entry.callback)
    args, kwargs = _bind_with_plan(plan, payload)
    return args, kwargs, plan.is_coro_fn


def _block_directive(hook_name: str, entry: HookEntry, reason: str) -> dict[str, str]:
    owner_part = f" (owner '{entry.owner}')" if entry.owner else ""
    return {
        "action": "block",
        "message": f"{hook_name} callback {_callback_name(entry.callback)}{owner_part} {reason}",
    }


class HookRegistry:
    """Thread-safe, per-instance lifecycle hook registry."""

    def __init__(
        self,
        *,
        callback_timeout: float | None = None,
        fail_closed_hooks: frozenset[str] = FAIL_CLOSED_HOOKS,
    ) -> None:
        if callback_timeout is not None and callback_timeout <= 0:
            raise ValueError(f"callback_timeout must be > 0 or None, got {callback_timeout}")
        self._lock = threading.RLock()
        self._hooks: dict[str, list[HookEntry]] = {}
        self._seq = 0
        self._callback_timeout = callback_timeout
        self._fail_closed_hooks = frozenset(fail_closed_hooks)

    def register(
        self,
        hook_name: str,
        callback: Callable[..., Any],
        *,
        priority: int = 100,
        owner: str | None = None,
    ) -> Callable[[], None]:
        """Register ``callback`` for ``hook_name``; returns an idempotent unregister handle."""
        if not hook_name or not isinstance(hook_name, str):
            raise ValueError("hook_name must be a non-empty string")
        if not callable(callback):
            raise TypeError(f"Hook callback must be callable, got {type(callback).__name__}")
        bind_plan = _compile_callback_plan(callback)
        with self._lock:
            self._seq += 1
            entry = HookEntry(
                hook_name=hook_name,
                callback=callback,
                priority=priority,
                owner=owner,
                seq=self._seq,
                _bind_plan=bind_plan,
            )
            bucket = self._hooks.setdefault(hook_name, [])
            bucket.append(entry)
            bucket.sort(key=lambda item: (item.priority, item.seq))

        def _unregister() -> None:
            with self._lock:
                entries = self._hooks.get(hook_name)
                if not entries:
                    return
                self._hooks[hook_name] = [e for e in entries if e is not entry]
                if not self._hooks[hook_name]:
                    del self._hooks[hook_name]

        return _unregister

    def on(
        self,
        hook_name: str,
        *,
        priority: int = 100,
        owner: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator registering a function on ``hook_name``."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(hook_name, fn, priority=priority, owner=owner)
            return fn

        return _decorator

    def unregister(self, hook_name: str, callback: Callable[..., Any]) -> int:
        """Remove all registrations of ``callback`` from ``hook_name``; return count removed."""
        with self._lock:
            entries = self._hooks.get(hook_name)
            if not entries:
                return 0
            remaining = [e for e in entries if e.callback is not callback]
            removed = len(entries) - len(remaining)
            if remaining:
                self._hooks[hook_name] = remaining
            else:
                self._hooks.pop(hook_name, None)
            return removed

    def unregister_owner(self, owner: str) -> int:
        """Remove all hooks registered under ``owner`` across all hook names."""
        removed = 0
        with self._lock:
            for name in list(self._hooks):
                entries = self._hooks[name]
                remaining = [e for e in entries if e.owner != owner]
                removed += len(entries) - len(remaining)
                if remaining:
                    self._hooks[name] = remaining
                else:
                    del self._hooks[name]
        return removed

    def clear(self, hook_name: str | None = None) -> None:
        """Clear hooks for ``hook_name``, or all hooks when ``hook_name`` is ``None``."""
        with self._lock:
            if hook_name is None:
                self._hooks.clear()
            else:
                self._hooks.pop(hook_name, None)

    def has_hooks(self, hook_name: str) -> bool:
        """Return ``True`` if at least one callback is registered for ``hook_name``."""
        with self._lock:
            return bool(self._hooks.get(hook_name))

    def list_hooks(self, hook_name: str | None = None) -> list[HookEntry]:
        """Return a snapshot of registered ``HookEntry`` objects."""
        with self._lock:
            if hook_name is not None:
                return list(self._hooks.get(hook_name, ()))
            return [entry for entries in self._hooks.values() for entry in entries]

    def clone(self) -> HookRegistry:
        """Create an independent shallow copy of this registry for a child/sibling agent."""
        cloned = HookRegistry(
            callback_timeout=self._callback_timeout,
            fail_closed_hooks=self._fail_closed_hooks,
        )
        with self._lock:
            cloned._seq = self._seq
            for name, entries in self._hooks.items():
                cloned._hooks[name] = list(entries)
        return cloned

    def _snapshot(self, hook_name: str) -> list[HookEntry]:
        with self._lock:
            return list(self._hooks.get(hook_name, ()))

    def _run_sync_entry(
        self,
        entry: HookEntry,
        payload: dict[str, Any],
    ) -> Any:
        args, kwargs, _ = _prepare_entry_call(entry, payload)
        timeout = self._callback_timeout

        def _invoke() -> Any:
            return resolve_maybe_awaitable(entry.callback(*args, **kwargs), timeout=timeout)

        if timeout is None:
            return _invoke()

        outcome: dict[str, Any] = {}
        failure: dict[str, BaseException] = {}
        done = threading.Event()
        ctx = contextvars.copy_context()

        def _worker() -> None:
            try:
                outcome["value"] = ctx.run(_invoke)
            except BaseException as exc:
                failure["exc"] = exc
            finally:
                done.set()

        thread = threading.Thread(
            target=_worker,
            name=f"hermes-hook-{_callback_name(entry.callback)}"[:40],
            daemon=True,
        )
        thread.start()
        if not done.wait(timeout=timeout):
            raise TimeoutError(f"timed out after {timeout:g}s")
        if "exc" in failure:
            raise failure["exc"]
        return outcome.get("value")

    def fire(self, hook_name: str, /, **kwargs: Any) -> list[Any]:
        """Invoke all callbacks registered on ``hook_name`` and return non-``None`` results."""
        entries = self._snapshot(hook_name)
        if not entries:
            return []
        fail_closed = hook_name in self._fail_closed_hooks
        results: list[Any] = []
        for entry in entries:
            try:
                ret = self._run_sync_entry(entry, kwargs)
                if ret is not None:
                    results.append(ret)
            except Exception as exc:
                logger.warning(
                    "Hook '%s' callback %s raised %s: %s",
                    hook_name,
                    _callback_name(entry.callback),
                    type(exc).__name__,
                    str(exc)[:200],
                )
                if fail_closed:
                    results.append(
                        _block_directive(hook_name, entry, f"raised {type(exc).__name__}: {str(exc)[:200]}")
                    )
        return results

    def emit(self, hook_name: str, /, **kwargs: Any) -> list[Any]:
        """Alias for :meth:`fire`."""
        return self.fire(hook_name, **kwargs)

    def emit_event(self, event: StreamEvent) -> list[Any]:
        """Dispatch a ``StreamEvent`` to all ``on_event`` subscribers."""
        return self.fire("on_event", event=event)

    async def _run_async_entry(
        self,
        entry: HookEntry,
        payload: dict[str, Any],
    ) -> Any:
        args, call_kwargs, is_coro_fn = _prepare_entry_call(entry, payload)
        timeout = self._callback_timeout
        if timeout is None:
            return await aresolve_maybe_awaitable(entry.callback(*args, **call_kwargs))

        if is_coro_fn:
            try:
                return await asyncio.wait_for(entry.callback(*args, **call_kwargs), timeout=timeout)
            except TimeoutError as exc:
                raise TimeoutError(f"timed out after {timeout:g}s") from exc

        loop = asyncio.get_running_loop()
        started = time.monotonic()
        fut: asyncio.Future[Any] = loop.create_future()
        ctx = contextvars.copy_context()

        def _worker() -> None:
            try:
                val = ctx.run(entry.callback, *args, **call_kwargs)
            except BaseException as exc:
                if not fut.done():
                    try:
                        loop.call_soon_threadsafe(lambda e=exc: None if fut.done() else fut.set_exception(e))
                    except RuntimeError:
                        pass
            else:
                if fut.done():
                    if asyncio.iscoroutine(val):
                        val.close()
                else:
                    def _deliver(v: Any = val) -> None:
                        if fut.done():
                            if asyncio.iscoroutine(v):
                                v.close()
                        else:
                            fut.set_result(v)

                    try:
                        loop.call_soon_threadsafe(_deliver)
                    except RuntimeError:
                        if asyncio.iscoroutine(val):
                            val.close()

        thread = threading.Thread(
            target=_worker,
            name=f"hermes-hook-{_callback_name(entry.callback)}"[:40],
            daemon=True,
        )
        thread.start()
        try:
            res = await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            raise TimeoutError(f"timed out after {timeout:g}s") from exc

        if inspect.isawaitable(res):
            remaining = max(0.0, timeout - (time.monotonic() - started))
            try:
                return await asyncio.wait_for(res, timeout=remaining)
            except TimeoutError as exc:
                raise TimeoutError(f"timed out after {timeout:g}s") from exc
        return res

    async def afire(self, hook_name: str, /, **kwargs: Any) -> list[Any]:
        """Async variant of :meth:`fire` that awaits async callbacks natively on the caller loop."""
        entries = self._snapshot(hook_name)
        if not entries:
            return []
        fail_closed = hook_name in self._fail_closed_hooks
        results: list[Any] = []
        for entry in entries:
            try:
                ret = await self._run_async_entry(entry, kwargs)
                if ret is not None:
                    results.append(ret)
            except Exception as exc:
                logger.warning(
                    "Hook '%s' callback %s raised %s: %s",
                    hook_name,
                    _callback_name(entry.callback),
                    type(exc).__name__,
                    str(exc)[:200],
                )
                if fail_closed:
                    results.append(
                        _block_directive(hook_name, entry, f"raised {type(exc).__name__}: {str(exc)[:200]}")
                    )
        return results

    async def aemit(self, hook_name: str, /, **kwargs: Any) -> list[Any]:
        """Alias for :meth:`afire`."""
        return await self.afire(hook_name, **kwargs)
