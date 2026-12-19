"""Per-instance terminal backend factory with custom backend registration support.

No process-global mutable backend registry: callers either pass a custom
:class:`TerminalBackendFactory` instance or pass ``custom_backends`` to
:func:`create_terminal_backend`.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from hermes_core.config import TerminalConfig
from hermes_core.terminal_backends.base import TerminalBackend
from hermes_core.terminal_backends.local import LocalTerminalBackend
from hermes_core.terminal_backends.process_registry import ProcessRegistry

__all__ = [
    "BUILTIN_BACKENDS",
    "BackendBuilder",
    "TerminalBackendFactory",
    "create_terminal_backend",
]

BackendBuilder = Callable[..., TerminalBackend]


def _invoke_builder(
    builder: BackendBuilder,
    config: TerminalConfig,
    registry: ProcessRegistry,
    *,
    cwd: str | None = None,
    task_id: str | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> TerminalBackend:
    """Invoke *builder*, forwarding ``cwd``/``task_id`` when accepted or via ``**kwargs``."""
    call_kwargs: dict[str, Any] = dict(extra_kwargs) if extra_kwargs else {}
    optional_args = {
        k: v for k, v in (("cwd", cwd), ("task_id", task_id)) if v is not None
    }
    if optional_args:
        try:
            sig = inspect.signature(builder)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            for key, val in optional_args.items():
                if accepts_var_kw or (
                    key in params
                    and params[key].kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ):
                    call_kwargs.setdefault(key, val)
        except (TypeError, ValueError):
            for key, val in optional_args.items():
                call_kwargs.setdefault(key, val)
    return builder(config, registry, **call_kwargs)


def _build_local(config: TerminalConfig, process_registry: ProcessRegistry, **kwargs: Any) -> TerminalBackend:
    return LocalTerminalBackend(config, process_registry=process_registry, **kwargs)


BUILTIN_BACKENDS: Mapping[str, BackendBuilder] = MappingProxyType({
    "local": _build_local,
})


class TerminalBackendFactory:
    """Thread-safe, per-instance factory supporting built-in and custom terminal backends."""

    def __init__(self, *, custom_backends: Mapping[str, BackendBuilder] | None = None) -> None:
        self._lock = threading.Lock()
        self._builders: dict[str, BackendBuilder] = dict(BUILTIN_BACKENDS)
        if custom_backends:
            for name, builder in custom_backends.items():
                self.register(name, builder, overwrite=True)

    @staticmethod
    def _normalize_name(name: str) -> str:
        cleaned = str(name or "").strip().lower()
        if not cleaned:
            raise ValueError("Backend name must be a non-empty string")
        return cleaned

    def register(
        self,
        name: str,
        builder: BackendBuilder,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register a custom backend builder ``(config, process_registry, **kwargs) -> TerminalBackend``."""
        key = self._normalize_name(name)
        if not callable(builder):
            raise TypeError(f"Backend builder for {key!r} must be callable")
        with self._lock:
            if not overwrite and key in self._builders:
                raise ValueError(f"Terminal backend {key!r} is already registered; pass overwrite=True to replace")
            self._builders[key] = builder

    def unregister(self, name: str) -> bool:
        """Remove a registered backend by name; return True if it was present."""
        key = self._normalize_name(name)
        with self._lock:
            return self._builders.pop(key, None) is not None

    def has(self, name: str) -> bool:
        key = str(name or "").strip().lower()
        with self._lock:
            return key in self._builders

    def list_backends(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._builders))

    def clone(self) -> TerminalBackendFactory:
        """Create an isolated copy of this factory with all current registrations."""
        with self._lock:
            snapshot = dict(self._builders)
        cloned = TerminalBackendFactory()
        cloned._builders = snapshot
        return cloned

    def create(
        self,
        config: TerminalConfig,
        process_registry: ProcessRegistry | None = None,
        *,
        cwd: str | None = None,
        task_id: str | None = None,
        **kwargs: Any,
    ) -> TerminalBackend:
        """Instantiate the terminal backend named by ``config.backend``."""
        key = self._normalize_name(config.backend)
        with self._lock:
            builder = self._builders.get(key)
            known = tuple(sorted(self._builders))
        if builder is None:
            available = ", ".join(repr(k) for k in known)
            raise ValueError(
                f"Unknown terminal backend {config.backend!r}. Available backends: {available}. "
                f"Register custom backends on a TerminalBackendFactory via "
                f"factory.register({key!r}, builder) or pass custom_backends={{{key!r}: builder}} "
                f"to create_terminal_backend()."
            )
        registry = (
            process_registry
            if process_registry is not None
            else ProcessRegistry(daemon_term_grace_seconds=config.daemon_term_grace_seconds)
        )
        return _invoke_builder(
            builder,
            config,
            registry,
            cwd=cwd,
            task_id=task_id,
            extra_kwargs=kwargs,
        )


def create_terminal_backend(
    config: TerminalConfig,
    process_registry: ProcessRegistry | None = None,
    *,
    cwd: str | None = None,
    task_id: str | None = None,
    factory: TerminalBackendFactory | None = None,
    custom_backends: Mapping[str, BackendBuilder] | None = None,
    **kwargs: Any,
) -> TerminalBackend:
    """Create a :class:`TerminalBackend` from *config* and *process_registry*.

    Args:
        config: Immutable :class:`TerminalConfig` specifying backend type and parameters.
        process_registry: Per-instance :class:`ProcessRegistry` (created automatically if omitted).
        cwd: Optional initial working directory (e.g. ``AgentConfig.workspace_dir``).
        task_id: Optional task/session identifier forwarded to builders that accept it.
        factory: Optional :class:`TerminalBackendFactory` with pre-registered custom backends.
        custom_backends: Optional ad-hoc ``{name: builder}`` overrides for this call.
        **kwargs: Additional backend-specific keyword arguments forwarded to the builder.
    """
    if factory is not None:
        active_factory = factory.clone() if custom_backends else factory
        if custom_backends:
            for name, builder in custom_backends.items():
                active_factory.register(name, builder, overwrite=True)
    else:
        active_factory = TerminalBackendFactory(custom_backends=custom_backends)
    return active_factory.create(
        config,
        process_registry,
        cwd=cwd,
        task_id=task_id,
        **kwargs,
    )
