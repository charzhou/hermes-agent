"""Per-instance, thread-safe tool registry and execution context for ``hermes-core``.

Every ``AIAgent`` owns (or is injected with) its own ``ToolRegistry`` instance —
there is strictly NO process-global mutable registry. All read/write operations
are synchronized with a per-instance ``threading.RLock`` so concurrent turns and
subagents never collide or bleed across tenants.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional

from hermes_core.runtime.fast_json import fast_dumps, fast_loads

if TYPE_CHECKING:
    from hermes_core.config import AgentConfig, DelegationConfig
    from hermes_core.runtime.context import InterruptToken
    from hermes_core.runtime.hooks import HookRegistry
    from hermes_core.runtime.protocols import (
        ApprovalHandler,
        ClarifyHandler,
        DelegationProvider,
        MemoryStore,
        SessionStore,
        SkillSource,
        TerminalBackend,
    )

logger = logging.getLogger(__name__)

# Cap on a tool error body destined for model context; logs retain a longer prefix.
MAX_TOOL_ERROR_CHARS = 2048
_TOOL_ERROR_TRUNCATION_MARKER = "… [truncated]"
_MAX_LOGGED_ERROR_CHARS = 8192


def _bound_error_text(text: str, max_chars: int = MAX_TOOL_ERROR_CHARS) -> str:
    """Bound an error body destined for model context; logs keep a longer prefix."""
    if len(text) <= max_chars:
        return text
    logger.debug(
        "tool error body truncated for context (%d chars): %s",
        len(text),
        text[:_MAX_LOGGED_ERROR_CHARS],
    )
    return text[:max_chars] + _TOOL_ERROR_TRUNCATION_MARKER


def _bound_json_error_result(result: str, max_chars: int = MAX_TOOL_ERROR_CHARS) -> str:
    """Trim an oversized ``error`` field inside a JSON string tool result."""
    if len(result) <= max_chars or '"error"' not in result:
        return result
    try:
        payload = fast_loads(result)
    except ValueError:
        return result
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, str) or len(error) <= max_chars:
        return result
    payload["error"] = _bound_error_text(error, max_chars=max_chars)
    return fast_dumps(payload)


def tool_error(message: Any, **extra: Any) -> str:
    """Return ``'{"error": "<bounded message>", **extra}'`` as JSON."""
    return fast_dumps({"error": _bound_error_text(str(message)), **extra})


def tool_result(data: Optional[dict[str, Any]] = None, **kwargs: Any) -> str:
    """JSON-encode a dict positional argument or keyword arguments."""
    return fast_dumps(data if data is not None else kwargs)


def _kwargs_accepted_by(handler: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Narrow *kwargs* to keyword parameters accepted by *handler*."""
    try:
        parameters = inspect.signature(handler).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(kwargs)
    keyword_kinds = {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
    return {
        k: v
        for k, v in kwargs.items()
        if k in parameters and parameters[k].kind in keyword_kinds
    }


def _call_with_optional_ctx(fn: Callable[..., Any], ctx: Optional[ToolExecutionContext]) -> Any:
    """Invoke a 0-arg or ``(ctx)``-accepting callback cleanly."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    params = list(sig.parameters.values())
    if not params:
        return fn()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(ctx=ctx)
    if "ctx" in sig.parameters:
        return fn(ctx=ctx)
    if params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
    ):
        return fn(ctx)
    return fn()


@dataclass
class ToolExecutionContext:
    """Per-agent / per-call dependency container passed to tool handlers.

    All stateful collaborators live here (never in module globals) so multiple
    ``AIAgent`` instances can run concurrently in the same Python process with
    strict tenant isolation.
    """

    session_id: str = ""
    turn_id: str = ""
    tool_call_id: str = ""
    task_id: str = ""
    workspace_dir: Optional[str] = None
    terminal_backend: Optional[TerminalBackend] = None
    process_registry: Optional[Any] = None
    approval_gate: Optional[Any] = None
    approval_handler: Optional[ApprovalHandler] = None
    clarify_gate: Optional[Any] = None
    clarify_handler: Optional[ClarifyHandler] = None
    session_store: Optional[SessionStore] = None
    memory_store: Optional[MemoryStore] = None
    skill_source: Optional[SkillSource] = None
    hook_registry: Optional[HookRegistry] = None
    interrupt_token: Optional[InterruptToken] = None
    delegation_runner: Optional[Callable[..., Any]] = None
    delegation_provider: Optional[DelegationProvider] = None
    delegation_config: Optional[DelegationConfig] = None
    todo_store: Optional[Any] = None
    redactor: Optional[Callable[[str], str]] = None
    registry: Optional[ToolRegistry] = None
    enabled_tools: Optional[frozenset[str]] = None
    enabled_toolsets: Optional[tuple[str, ...]] = None
    disabled_toolsets: Optional[tuple[str, ...]] = None
    redact_secrets: bool = True
    extra_secrets: tuple[str, ...] = ()
    agent_config: Optional[AgentConfig] = None
    parent_agent: Optional[Any] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Per-instance file read/write tracking state (replaces legacy module globals)
    file_state: dict[str, Any] = field(default_factory=dict)
    _file_edit_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @property
    def file_edit_lock(self) -> threading.RLock:
        """Serialize read/modify/write transactions across related tool contexts."""
        return self.registry._file_edit_lock if self.registry is not None else self._file_edit_lock

    def with_call(
        self,
        *,
        tool_call_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        task_id: Optional[str] = None,
        enabled_tools: Optional[Iterable[str]] = None,
    ) -> ToolExecutionContext:
        """Return a shallow copy bound to a specific tool-call invocation."""
        return ToolExecutionContext(
            session_id=self.session_id,
            turn_id=self.turn_id if turn_id is None else turn_id,
            tool_call_id=self.tool_call_id if tool_call_id is None else tool_call_id,
            task_id=self.task_id if task_id is None else task_id,
            workspace_dir=self.workspace_dir,
            terminal_backend=self.terminal_backend,
            process_registry=self.process_registry,
            approval_gate=self.approval_gate,
            approval_handler=self.approval_handler,
            clarify_gate=self.clarify_gate,
            clarify_handler=self.clarify_handler,
            session_store=self.session_store,
            memory_store=self.memory_store,
            skill_source=self.skill_source,
            hook_registry=self.hook_registry,
            interrupt_token=self.interrupt_token,
            delegation_runner=self.delegation_runner,
            delegation_provider=self.delegation_provider,
            delegation_config=self.delegation_config,
            todo_store=self.todo_store,
            redactor=self.redactor,
            registry=self.registry,
            enabled_tools=(
                self.enabled_tools
                if enabled_tools is None
                else frozenset(enabled_tools)
            ),
            enabled_toolsets=self.enabled_toolsets,
            disabled_toolsets=self.disabled_toolsets,
            redact_secrets=self.redact_secrets,
            extra_secrets=self.extra_secrets,
            agent_config=self.agent_config,
            parent_agent=self.parent_agent,
            metadata=self.metadata,
            file_state=self.file_state,
            _file_edit_lock=self._file_edit_lock,
        )


@dataclass(eq=False, slots=True)
class ToolEntry:
    """Metadata and callable handler for one registered tool."""

    name: str
    toolset: str
    schema: dict[str, Any]
    handler: Callable[..., Any]
    check_fn: Optional[Callable[..., bool]] = None
    is_async: bool = False
    description: str = ""
    emoji: str = ""
    max_result_size_chars: int | float | None = None
    dynamic_schema_overrides: Optional[Callable[..., Optional[dict[str, Any]]]] = None
    execution_timeout: float | None = None
    compat_args: frozenset[str] = frozenset()
    self_checked_args: frozenset[str] = frozenset()
    deadline_floor: Optional[Callable[[dict[str, Any]], Optional[float]]] = None
    search_hint: str = ""
    is_builtin: bool = False
    deferrable: Optional[bool] = None
    _handler_plan: Any = field(default=None, repr=False, compare=False)
    _async_handler_plan: Any = field(default=None, repr=False, compare=False)
    _coercion_plan: Any = field(default=None, repr=False, compare=False)

    def clone(self) -> ToolEntry:
        """Create an independent copy of this entry (deep-copying schema dict)."""
        return ToolEntry(
            name=self.name,
            toolset=self.toolset,
            schema=copy.deepcopy(self.schema),
            handler=self.handler,
            check_fn=self.check_fn,
            is_async=self.is_async,
            description=self.description,
            emoji=self.emoji,
            max_result_size_chars=self.max_result_size_chars,
            dynamic_schema_overrides=self.dynamic_schema_overrides,
            execution_timeout=self.execution_timeout,
            compat_args=self.compat_args,
            self_checked_args=self.self_checked_args,
            deadline_floor=self.deadline_floor,
            search_hint=self.search_hint,
            is_builtin=self.is_builtin,
            deferrable=self.deferrable,
        )


@dataclass(frozen=True, slots=True)
class ToolsetSpec:
    """Named group of tools (and optional included toolsets)."""

    name: str
    description: str = ""
    tools: tuple[str, ...] = ()
    includes: tuple[str, ...] = ()


class ToolRegistry:
    """Instantiable, thread-safe per-agent tool registry.

    Holds registered ``ToolEntry`` records, custom ``ToolsetSpec`` groups, and
    toolset aliases (e.g. MCP server name -> ``mcp-<server>``).
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._file_edit_lock = threading.RLock()
        self._tools: dict[str, ToolEntry] = {}
        self._toolsets: dict[str, ToolsetSpec] = {}
        self._toolset_aliases: dict[str, str] = {}
        self._generation: int = 0

    @property
    def generation(self) -> int:
        """Monotonic version bumped on every registry mutation."""
        with self._lock:
            return self._generation

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        with self._lock:
            return name in self._tools

    # ---- Registration ----------------------------------------------------

    @contextmanager
    def registration_transaction(self):
        """Publish an entire group of registration changes, or none of them."""
        with self._lock:
            snapshot = (self._tools.copy(), self._toolsets.copy(), self._toolset_aliases.copy(), self._generation)
            try:
                yield
            except BaseException:
                self._tools, self._toolsets, self._toolset_aliases, self._generation = snapshot
                raise

    def unregister_toolset(self, name: str) -> None:
        """Remove a group definition and its aliases, without removing unrelated tools."""
        with self._lock:
            if self._toolsets.pop(name, None) is not None:
                self._toolset_aliases = {k: v for k, v in self._toolset_aliases.items() if v != name}
                self._generation += 1

    def register(
        self,
        name: str,
        toolset: str,
        schema: dict[str, Any],
        handler: Callable[..., Any],
        *,
        check_fn: Optional[Callable[..., bool]] = None,
        is_async: Optional[bool] = None,
        description: str = "",
        emoji: str = "",
        max_result_size_chars: int | float | None = None,
        dynamic_schema_overrides: Optional[Callable[..., Optional[dict[str, Any]]]] = None,
        override: bool = False,
        execution_timeout: float | None = None,
        compat_args: Iterable[str] = (),
        self_checked_args: Iterable[str] = (),
        deadline_floor: Optional[Callable[[dict[str, Any]], Optional[float]]] = None,
        search_hint: str = "",
        is_builtin: bool = False,
        deferrable: Optional[bool] = None,
    ) -> ToolEntry:
        """Register a tool in this registry instance.

        Re-registering under the same toolset replaces the entry. Replacing an
        entry from a *different* toolset requires ``override=True`` (otherwise
        raises ``ValueError`` to prevent silent shadowing).
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string")
        if not isinstance(toolset, str) or not toolset.strip():
            raise ValueError(f"Tool {name!r}: toolset must be a non-empty string")
        if not isinstance(schema, dict):
            raise ValueError(f"Tool {name!r}: schema must be a dict, got {type(schema).__name__}")
        params = schema.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise ValueError(
                f"Tool {name!r}: schema['parameters'] must be a JSON Schema dict, "
                f"got {type(params).__name__}"
            )
        if not callable(handler):
            raise ValueError(f"Tool {name!r}: handler must be callable")
        if execution_timeout is not None and (not math.isfinite(execution_timeout) or execution_timeout <= 0):
            raise ValueError("execution_timeout must be finite and positive")
        if max_result_size_chars is not None and not max_result_size_chars >= 1:
            raise ValueError("max_result_size_chars must be positive")

        resolved_async = inspect.iscoroutinefunction(handler) if is_async is None else bool(is_async)

        entry = ToolEntry(
            name=name,
            toolset=toolset,
            schema=copy.deepcopy(schema),
            handler=handler,
            check_fn=check_fn,
            is_async=resolved_async,
            description=description or str(schema.get("description") or ""),
            emoji=emoji,
            max_result_size_chars=max_result_size_chars,
            dynamic_schema_overrides=dynamic_schema_overrides,
            execution_timeout=execution_timeout,
            compat_args=frozenset(compat_args),
            self_checked_args=frozenset(self_checked_args),
            deadline_floor=deadline_floor,
            search_hint=search_hint,
            is_builtin=is_builtin,
            deferrable=deferrable,
        )

        with self._lock:
            existing = self._tools.get(name)
            if existing is not None and existing.toolset != toolset and not override:
                raise ValueError(
                    f"Tool {name!r} (toolset {toolset!r}) would shadow existing tool "
                    f"from toolset {existing.toolset!r}. Pass override=True or unregister first."
                )
            self._tools[name] = entry
            self._generation += 1
        return entry

    def unregister(self, name: str) -> bool:
        """Remove tool *name* from this registry; returns True if it existed."""
        with self._lock:
            entry = self._tools.pop(name, None)
            if entry is None:
                return False
            if not any(e.toolset == entry.toolset for e in self._tools.values()):
                self._toolset_aliases = {
                    alias: target
                    for alias, target in self._toolset_aliases.items()
                    if target != entry.toolset
                }
            self._generation += 1
            return True

    deregister = unregister

    def register_toolset(
        self,
        name: str,
        description: str = "",
        tools: Iterable[str] = (),
        includes: Iterable[str] = (),
    ) -> ToolsetSpec:
        """Define or update a named toolset on this registry instance."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Toolset name must be a non-empty string")
        spec = ToolsetSpec(
            name=name,
            description=description,
            tools=tuple(tools),
            includes=tuple(includes),
        )
        with self._lock:
            self._toolsets[name] = spec
            self._generation += 1
        return spec

    def register_toolset_alias(self, alias: str, toolset: str) -> None:
        """Map *alias* to canonical toolset *toolset* on this registry instance."""
        with self._lock:
            self._toolset_aliases[alias] = toolset
            self._generation += 1

    # ---- Queries & Cloning -----------------------------------------------

    def get(self, name: str) -> Optional[ToolEntry]:
        """Return the registered ``ToolEntry`` for *name*, or None."""
        with self._lock:
            return self._tools.get(name)

    def get_entry(self, name: str) -> Optional[ToolEntry]:
        return self.get(name)

    @staticmethod
    def is_builtin(entry: Optional[ToolEntry]) -> bool:
        """Return True if *entry* is a built-in tool shipped with ``hermes-core``."""
        return bool(entry is not None and entry.is_builtin)

    def list_tools(self, *, toolset: Optional[str] = None) -> list[ToolEntry]:
        """Return registered ``ToolEntry`` objects in deterministic name order."""
        with self._lock:
            entries = list(self._tools.values())
        if toolset is not None:
            entries = [e for e in entries if e.toolset == toolset]
        entries.sort(key=lambda e: e.name)
        return entries

    def list_tool_names(self, *, toolset: Optional[str] = None) -> list[str]:
        """Return sorted tool names (optionally filtered to one toolset)."""
        return [e.name for e in self.list_tools(toolset=toolset)]

    get_all_tool_names = list_tool_names

    def get_tool_names_for_toolset(self, toolset: str) -> list[str]:
        return self.list_tool_names(toolset=toolset)

    def get_registered_toolset_names(self) -> list[str]:
        with self._lock:
            names = {e.toolset for e in self._tools.values()} | set(self._toolsets.keys())
        return sorted(names)

    def get_custom_toolset(self, name: str) -> Optional[ToolsetSpec]:
        with self._lock:
            return self._toolsets.get(name)

    def get_custom_toolsets(self) -> dict[str, ToolsetSpec]:
        with self._lock:
            return dict(self._toolsets)

    def get_toolset_aliases(self) -> dict[str, str]:
        with self._lock:
            return dict(self._toolset_aliases)

    def get_toolset_for_tool(self, name: str) -> Optional[str]:
        entry = self.get(name)
        return entry.toolset if entry is not None else None

    def get_tool_to_toolset_map(self) -> dict[str, str]:
        with self._lock:
            return {e.name: e.toolset for e in self._tools.values()}

    def get_schema(self, name: str) -> Optional[dict[str, Any]]:
        entry = self.get(name)
        return copy.deepcopy(entry.schema) if entry is not None else None

    def _get_schema_readonly(self, name: str) -> Optional[dict[str, Any]]:
        """Internal read-only schema accessor avoiding ``copy.deepcopy`` on hot execution paths."""
        entry = self.get(name)
        return entry.schema if entry is not None else None

    def get_max_result_size(self, name: str, default: int | float) -> int | float:
        entry = self.get(name)
        if entry is None or entry.max_result_size_chars is None:
            return default
        return entry.max_result_size_chars

    def get_deadline_floor(self, name: str, args: dict[str, Any]) -> Optional[float]:
        entry = self.get(name)
        if entry is None or entry.deadline_floor is None:
            return None
        try:
            value = float(entry.deadline_floor(args if isinstance(args, dict) else {}) or 0)
        except Exception:
            logger.warning("Tool %s: deadline_floor() failed; ignoring", name, exc_info=True)
            return None
        return value if 0 < value < float("inf") else None

    def clone(self) -> ToolRegistry:
        """Create an independent copy of this registry for another agent or subagent."""
        cloned = ToolRegistry()
        with self._lock:
            # Children can edit the same workspace. Keep their registries independent
            # but synchronize file transactions across this family of agents.
            cloned._file_edit_lock = self._file_edit_lock
            cloned._tools = {name: entry.clone() for name, entry in self._tools.items()}
            cloned._toolsets = dict(self._toolsets)
            cloned._toolset_aliases = dict(self._toolset_aliases)
        return cloned

    # ---- Schema definitions ----------------------------------------------

    def _entry_available(
        self,
        entry: ToolEntry,
        ctx: Optional[ToolExecutionContext],
        memo: dict[Callable[..., bool], bool],
    ) -> bool:
        if entry.check_fn is None:
            return True
        if entry.check_fn in memo:
            return memo[entry.check_fn]
        try:
            verdict = bool(_call_with_optional_ctx(entry.check_fn, ctx))
        except Exception:
            logger.warning(
                "check_fn for tool %s raised; tool will be unavailable",
                entry.name,
                exc_info=True,
            )
            verdict = False
        memo[entry.check_fn] = verdict
        return verdict

    @staticmethod
    def _build_definition(
        entry: ToolEntry, ctx: Optional[ToolExecutionContext] = None
    ) -> dict[str, Any]:
        schema_with_name = copy.deepcopy(entry.schema)
        schema_with_name["name"] = entry.name
        if entry.dynamic_schema_overrides is not None:
            try:
                overrides = _call_with_optional_ctx(entry.dynamic_schema_overrides, ctx)
            except Exception as exc:
                overrides = None
                logger.warning(
                    "dynamic_schema_overrides for tool %s raised %s; using static schema",
                    entry.name,
                    exc,
                    exc_info=True,
                )
            if isinstance(overrides, dict):
                schema_with_name.update(overrides)
        return {"type": "function", "function": schema_with_name}

    def definition_for(
        self, name: str, *, ctx: Optional[ToolExecutionContext] = None
    ) -> Optional[dict[str, Any]]:
        """Build OpenAI function definition for *name* without running ``check_fn``."""
        entry = self.get(name)
        return self._build_definition(entry, ctx) if entry is not None else None

    def get_definitions(
        self,
        tool_names: Optional[Iterable[str]] = None,
        *,
        ctx: Optional[ToolExecutionContext] = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI-format definitions for requested (or all) available tools."""
        with self._lock:
            snapshot = dict(self._tools)
        selected = sorted(snapshot.keys()) if tool_names is None else sorted(set(tool_names))
        memo: dict[Callable[..., bool], bool] = {}
        definitions: list[dict[str, Any]] = []
        for name in selected:
            entry = snapshot.get(name)
            if entry is None:
                continue
            if not self._entry_available(entry, ctx, memo):
                continue
            definitions.append(self._build_definition(entry, ctx))
        return definitions

    # ---- Result normalization --------------------------------------------

    @staticmethod
    def normalize_handler_result(
        name: str,
        result: Any,
        *,
        max_error_chars: int = MAX_TOOL_ERROR_CHARS,
    ) -> str | dict[str, Any]:
        """Normalize a handler result to a bounded JSON string or multimodal envelope."""
        if isinstance(result, str):
            return _bound_json_error_result(result, max_chars=max_error_chars)
        if (
            isinstance(result, dict)
            and result.get("_multimodal") is True
            and isinstance(result.get("content"), list)
        ):
            return result
        if isinstance(result, dict):
            return _bound_json_error_result(
                fast_dumps(result, default=str),
                max_chars=max_error_chars,
            )
        result_type = type(result).__name__
        logger.error("Tool %s handler returned unsupported result type: %s", name, result_type)
        return tool_error(
            f"Tool handler returned unsupported result type: {result_type}",
            error_type="tool_result_contract",
            tool=name,
            result_type=result_type,
        )


__all__ = [
    "MAX_TOOL_ERROR_CHARS",
    "ToolEntry",
    "ToolExecutionContext",
    "ToolRegistry",
    "ToolsetSpec",
    "_bound_error_text",
    "_bound_json_error_result",
    "_kwargs_accepted_by",
    "tool_error",
    "tool_result",
]
