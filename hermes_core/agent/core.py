"""``AIAgent`` — the clean, zero-global, enterprise embeddable agent engine for ``hermes-core``.

Every instance is completely self-contained:
- Accepts an immutable :class:`AgentConfig` plus optional injected collaborators
  (``tool_registry``, ``hook_registry``, ``session_store``, ``memory_store``,
  ``skill_source``, ``context_engine``, ``delegation_provider``, ``approval_handler``,
  ``clarify_handler``, ``curator_review_handler``, ``terminal_backend``,
  ``process_registry``, ``llm_client``, ``event_callback``).
- Zero ``os.environ`` reads, zero ``~/.hermes`` access, zero import-time side
  effects, and zero process-global mutable state — multiple ``AIAgent`` instances
  run concurrently in one Python process with strict tenant isolation.
- Enforces Hermes's byte-stable system prompt invariant: assembled once at session
  start and refreshed ONLY at explicit context-compression boundaries.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from hermes_core.agent._transcript import TranscriptIndex
from hermes_core.agent._turn_lock import TurnLock
from hermes_core.agent.async_bridge import arun_conversation as _arun_conversation
from hermes_core.agent.async_bridge import astream as _astream
from hermes_core.agent.async_loop import arun_turn_loop
from hermes_core.agent.auxiliary import AuxiliaryClient
from hermes_core.agent.compression import ContextCompressor
from hermes_core.agent.context_engine import DefaultContextEngine
from hermes_core.agent.curator import CuratorReviewCallable, SkillCurator
from hermes_core.agent.iteration_budget import IterationBudget
from hermes_core.agent.loop import TurnResult, _perform_compression, run_turn_loop
from hermes_core.agent.message_flow import _snapshot_history
from hermes_core.agent.prompt_builder import (
    SubdirectoryHintTracker,
    build_system_prompt,
)
from hermes_core.agent.prompt_caching import StablePrefixRegistry
from hermes_core.agent.subagents import DefaultDelegationProvider, DelegationRunner
from hermes_core.approval.clarify import ClarifyCallable, ClarifyGate
from hermes_core.approval.gate import ApprovalCallable, ApprovalGate
from hermes_core.approval.smart import SmartApprovalEvaluator
from hermes_core.config import (
    AgentConfig,
    ApprovalConfig,
    CompressionConfig,
    DelegationConfig,
    ProviderConfig,
    SkillCuratorConfig,
)
from hermes_core.events import EventCallback, StreamEvent
from hermes_core.persistence.memory_store import (
    InMemoryMemoryStore,
    InMemorySessionStore,
    InMemorySkillSource,
)
from hermes_core.providers.base import LLMClient
from hermes_core.providers.metadata import get_model_context_length
from hermes_core.runtime.context import InterruptToken, current_run_context
from hermes_core.runtime.execution import ExecutionPools, drain_on_cancel
from hermes_core.runtime.hooks import HookRegistry
from hermes_core.runtime.protocols import (
    ApprovalHandler,
    ClarifyHandler,
    ContextEngine,
    CurationResult,
    CuratorReviewHandler,
    DelegationProvider,
    MemoryStore,
    SessionStore,
    SkillSource,
    TerminalBackend,
)
from hermes_core.runtime.redaction import SecretRedactor
from hermes_core.terminal_backends.factory import create_terminal_backend
from hermes_core.terminal_backends.process_registry import ProcessRegistry
from hermes_core.tools.builtin.todo import TodoStore
from hermes_core.tools.executor import ToolExecutor
from hermes_core.tools.mcp.manager import MCPClientManager
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry
from hermes_core.tools.schemas import resolve_tool_definitions_with_metadata
from hermes_core.tools.tool_search import SearchLedger

logger = logging.getLogger(__name__)
_UNSET: Any = object()


class _CallableRedactor:
    """Adapter exposing BOTH ``redactor(text)`` callable and ``.redact()`` / ``.redact_terminal()``."""

    def __init__(self, inner: SecretRedactor) -> None:
        self._inner = inner

    def __call__(self, text: str) -> str:
        return self._inner.redact(text)

    def redact(self, text: str, **kwargs: Any) -> str:
        return self._inner.redact(text, **kwargs)

    def redact_terminal(self, output: str, command: str | None = None, **kwargs: Any) -> str:
        return self._inner.redact_terminal(output, command=command, **kwargs)


def _transcript_fingerprint(messages: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, int, int], ...]:
    """Lightweight deterministic signature of non-system transcript rows for idempotent curation."""
    return tuple(
        (
            str(m.get("role") or ""),
            len(str(m.get("content") or "")),
            len(m.get("tool_calls") or ()) if isinstance(m.get("tool_calls"), list) else 0,
        )
        for m in messages
        if isinstance(m, Mapping) and m.get("role") != "system"
    )


def _default_llm_client_factory(provider_cfg: ProviderConfig) -> LLMClient:
    from hermes_core.providers.client_factory import create_llm_client

    return create_llm_client(provider_cfg)


def _register_default_builtin_tools(registry: ToolRegistry) -> None:
    """Populate a fresh per-agent :class:`ToolRegistry` with all retained built-in tools."""
    # Prefer bulk registrar from hermes_core.tools.builtin if present
    try:
        from hermes_core.tools import builtin as _builtin_pkg

        bulk = getattr(_builtin_pkg, "register_builtin_tools", None) or getattr(
            _builtin_pkg, "register_all_builtin_tools", None
        )
        if callable(bulk):
            bulk(registry)
            return
    except ImportError:
        pass

    registrars: tuple[tuple[str, str], ...] = (
        ("hermes_core.tools.builtin.files", "register_file_tools"),
        ("hermes_core.tools.builtin.terminal", "register_terminal_tools"),
        ("hermes_core.tools.builtin.code_execution", "register_code_execution_tool"),
        ("hermes_core.tools.builtin.delegate", "register_delegate_tool"),
        ("hermes_core.tools.builtin.skills", "register_skills_tools"),
        ("hermes_core.tools.builtin.todo", "register_todo_tool"),
        ("hermes_core.tools.builtin.memory", "register_memory_tool"),
        ("hermes_core.tools.builtin.session_search", "register_session_search_tool"),
        ("hermes_core.tools.builtin.clarify", "register_clarify_tool"),
    )
    for mod_path, fn_name in registrars:
        try:
            mod = __import__(mod_path, fromlist=[fn_name])
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                fn(registry)
        except ImportError:
            logger.debug("Optional builtin tool module %s not present", mod_path)
        except Exception:
            logger.warning("Failed registering builtin tools from %s.%s", mod_path, fn_name, exc_info=True)


class AIAgent:
    """Embeddable enterprise Hermes agent instance with full dependency injection."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        tool_registry: ToolRegistry | None = None,
        hook_registry: HookRegistry | None = None,
        session_store: SessionStore | None = None,
        memory_store: MemoryStore | None = None,
        skill_source: SkillSource | None = None,
        context_engine: ContextEngine | None = None,
        delegation_provider: DelegationProvider | None = None,
        approval_handler: ApprovalHandler | ApprovalCallable | None = None,
        clarify_handler: ClarifyHandler | ClarifyCallable | None = None,
        curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = None,
        terminal_backend: TerminalBackend | None = None,
        process_registry: ProcessRegistry | None = None,
        llm_client: LLMClient | None = None,
        client_factory: Callable[[ProviderConfig], LLMClient] | None = None,
        event_callback: EventCallback | None = None,
        iteration_budget: IterationBudget | None = None,
        interrupt_token: InterruptToken | None = None,
        execution_pools: ExecutionPools | None = None,
        # Internal subagent wiring
        _spawn_depth: int = 0,
        _parent_session_id: str | None = None,
        _task_id: str | None = None,
        _owns_terminal_backend: bool | None = None,
        _owns_process_registry: bool | None = None,
        _owns_session_store: bool | None = None,
        _owns_llm_client: bool | None = None,
    ) -> None:
        if not isinstance(config, AgentConfig):
            raise TypeError(f"config must be AgentConfig, got {type(config).__name__}")

        self.config: AgentConfig = config
        self.session_id: str = config.session_id or f"sess_{uuid.uuid4().hex[:16]}"
        self._spawn_depth: int = max(0, int(_spawn_depth))
        self._parent_session_id: str | None = _parent_session_id
        self._task_id: str = _task_id or self.session_id
        self._session_start_date: str = datetime.now(UTC).strftime("%Y-%m-%d")

        # Locks & lifecycle state
        self._state_lock = threading.RLock()
        self._turn_lock = TurnLock()
        self.execution_pools = execution_pools
        self._closed: bool = False
        self._turn_running = False
        self._active_turn_callback: EventCallback | None = None
        self._persistence_errors: list[str] = []
        self._message_revision: int | None = None
        self._current_turn_id: str = ""
        self._active_turn_token: InterruptToken | None = None
        self._pending_steers: list[str] = []
        self._active_children: list[AIAgent] = []
        self._file_state: dict[str, Any] = {}
        self._session_system_message: str | None = None
        self._last_curated_fingerprint: tuple[tuple[str, int, int], ...] | None = None

        # Ownership flags (never close caller-injected resources)
        self._owns_session_store: bool = (
            (session_store is None) if _owns_session_store is None else bool(_owns_session_store)
        )
        self._owns_process_registry: bool = (
            (process_registry is None) if _owns_process_registry is None else bool(_owns_process_registry)
        )
        self._owns_terminal_backend: bool = (
            (terminal_backend is None) if _owns_terminal_backend is None else bool(_owns_terminal_backend)
        )
        self._owns_llm_client: bool = (
            (llm_client is None) if _owns_llm_client is None else bool(_owns_llm_client)
        )

        # Core runtime collaborators
        self.hook_registry: HookRegistry = hook_registry if hook_registry is not None else HookRegistry()
        self.interrupt_token: InterruptToken = (
            interrupt_token if interrupt_token is not None else InterruptToken()
        )
        self.iteration_budget: IterationBudget = (
            iteration_budget
            if iteration_budget is not None
            else IterationBudget(max_total=config.max_iterations)
        )
        self._owns_iteration_budget: bool = (iteration_budget is None and self._spawn_depth == 0)
        self.event_callback: EventCallback | None = event_callback

        # Persistence & knowledge stores
        self.session_store: SessionStore = (
            session_store if session_store is not None else InMemorySessionStore()
        )
        self.memory_store: MemoryStore | None = (
            memory_store
            if memory_store is not None
            else (InMemoryMemoryStore() if self._spawn_depth == 0 else None)
        )
        self.skill_source: SkillSource | None = (
            skill_source
            if skill_source is not None
            else (InMemorySkillSource() if self._spawn_depth == 0 else None)
        )

        # Redaction
        self._secret_redactor = SecretRedactor(
            enabled=config.redact_secrets,
            extra_secrets=config.extra_secrets_to_redact,
        )
        self._redactor = _CallableRedactor(self._secret_redactor)

        # Execution & background processes
        self.process_registry: ProcessRegistry = (
            process_registry
            if process_registry is not None
            else ProcessRegistry(
                daemon_term_grace_seconds=config.terminal.daemon_term_grace_seconds,
                redactor=self._redactor,
            )
        )
        self._terminal_backend: TerminalBackend | None = terminal_backend

        # Providers & auxiliary LLM client
        self._client_factory: Callable[[ProviderConfig], LLMClient] = (
            client_factory or _default_llm_client_factory
        )
        self._llm_client: LLMClient | None = llm_client
        self._fallback_clients: dict[int, LLMClient] = {}
        self._using_fallback = False

        self._auxiliary_client: AuxiliaryClient = AuxiliaryClient(
            config,
            primary_client=self._llm_client,
            client_factory=self._client_factory,
            hook_registry=self.hook_registry,
            interrupt_token=self.interrupt_token,
            session_id=self.session_id,
            extra_secrets=config.extra_secrets_to_redact,
            redact_secrets=config.redact_secrets,
        )

        # Approval & Clarify gates
        self.approval_handler = approval_handler
        self.clarify_handler = clarify_handler
        self.curator_review_handler = curator_review_handler
        self._skill_curator: SkillCurator = SkillCurator(
            self._auxiliary_client,
            self.skill_source,
            config.skill_curator,
            review_handler=curator_review_handler,
            redactor=self._secret_redactor,
            hook_registry=self.hook_registry,
        )
        smart_evaluator: SmartApprovalEvaluator | None = None
        if config.approval.mode == "smart":
            smart_evaluator = SmartApprovalEvaluator(
                lambda msgs: self._auxiliary_client.complete_text("smart_approval", msgs)
            )
        effective_approval_cfg = config.approval
        resolved_roots = config.resolve_workspace_roots()
        if resolved_roots:
            effective_approval_cfg = replace(
                effective_approval_cfg,
                workspace_roots=resolved_roots,
            )
        self.approval_gate = ApprovalGate(
            effective_approval_cfg,
            handler=approval_handler,
            smart_evaluator=smart_evaluator,
            event_callback=self._emit_event,
            extra_secrets_to_redact=config.extra_secrets_to_redact,
            redactor=self._secret_redactor,
        )
        self.clarify_gate = ClarifyGate(
            handler=clarify_handler,
            event_callback=self._emit_event,
        )

        # Context engine
        resolved_ctx_len = get_model_context_length(
            config.provider.model,
            provider=config.provider.api_mode.value,
            config_context_length=config.provider.context_length,
        )
        if context_engine is not None:
            self.context_engine: ContextEngine = context_engine
            if self._spawn_depth and isinstance(context_engine, ContextCompressor):
                # The cloned compressor and the child share one owned auxiliary client.
                context_engine.auxiliary_client = self._auxiliary_client
                context_engine.provider = config.provider.api_mode.value
            if self._spawn_depth or self.context_engine.context_length <= 0:
                self.context_engine.update_model(config.provider.model, resolved_ctx_len)
        else:
            self.context_engine = DefaultContextEngine(
                config.compression,
                model=config.provider.model,
                provider=config.provider.api_mode.value,
                context_length=resolved_ctx_len,
                auxiliary_client=self._auxiliary_client,
                redact_secrets=config.redact_secrets,
                extra_secrets=config.extra_secrets_to_redact,
            )

        # Delegation
        self.delegation_provider: DelegationProvider = (
            delegation_provider if delegation_provider is not None else DefaultDelegationProvider()
        )
        self._delegation_runner = DelegationRunner(self)

        # Tool registry, executor, MCP manager, TodoStore, and SubdirectoryHintTracker
        if tool_registry is not None:
            self.tool_registry: ToolRegistry = tool_registry
        else:
            self.tool_registry = ToolRegistry()
            _register_default_builtin_tools(self.tool_registry)

        self._todo_store: TodoStore = TodoStore()
        self._search_ledger: SearchLedger = SearchLedger()
        self._tool_executor: ToolExecutor = ToolExecutor(self.tool_registry)
        self._mcp_manager: MCPClientManager | None = (
            MCPClientManager(config.mcp_servers, registry=self.tool_registry)
            if config.mcp_servers
            else None
        )
        self._subdir_hints: SubdirectoryHintTracker = SubdirectoryHintTracker(config.workspace_dir)

        # Byte-stable prompt & tool surface caches (populated once per session)
        self._prefix_registry: StablePrefixRegistry = StablePrefixRegistry()
        self._cached_system_prompt: str | None = None
        self._static_system_prefix: str = ""
        self._active_tool_defs: list[dict[str, Any]] = []
        self._raw_tool_defs: list[dict[str, Any]] = []
        self._enabled_tool_names: frozenset[str] = frozenset()
        self._tools_resolved: bool = False

        # Conversation history & cumulative session usage
        self._history: list[dict[str, Any]] = []
        self._transcript_index: TranscriptIndex | None = None
        self._session_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cache_creation_tokens": 0,
            "reasoning_tokens": 0,
        }

        # Initialize or restore session record
        self._init_session()

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def terminal_backend(self) -> TerminalBackend:
        """Return the active :class:`TerminalBackend`, creating it lazily from config if needed."""
        if self._terminal_backend is None:
            with self._state_lock:
                if self._terminal_backend is None:
                    self._terminal_backend = create_terminal_backend(
                        self.config.terminal,
                        process_registry=self.process_registry,
                        cwd=self.config.workspace_dir,
                        task_id=self._task_id,
                    )
        return self._terminal_backend

    @property
    def auxiliary_client(self) -> AuxiliaryClient:
        return self._auxiliary_client

    @property
    def skill_curator(self) -> SkillCurator:
        return self._skill_curator

    @property
    def mcp_manager(self) -> MCPClientManager | None:
        return self._mcp_manager

    @property
    def history(self) -> list[dict[str, Any]]:
        """Return a deep copy of the current conversation transcript."""
        with self._state_lock:
            return _snapshot_history(self._history)

    @property
    def system_prompt(self) -> str | None:
        """Current cached session system prompt (``None`` until first turn or build)."""
        return self._cached_system_prompt

    @property
    def enabled_tool_names(self) -> frozenset[str]:
        self._ensure_tools_resolved()
        return self._enabled_tool_names

    @property
    def session_usage(self) -> dict[str, int]:
        with self._state_lock:
            return dict(self._session_usage)

    # ── Session initialization & event dispatch ──────────────────────────────

    def _init_session(self) -> None:
        existing = self.session_store.get_session(self.session_id)
        if existing is None:
            existing = self.session_store.create_session(
                self.session_id,
                model=self.config.provider.model,
                parent_session_id=self._parent_session_id,
                metadata=self.config.metadata,
            )
        self._message_revision = getattr(existing, "message_revision", None)
        if existing is not None:
            self._history = _snapshot_history(existing.messages)
            self._cached_system_prompt = existing.system_prompt or None
            message = existing.metadata.get("_hermes_system_message")
            self._session_system_message = message if isinstance(message, str) else None
            self._session_usage.update(
                prompt_tokens=existing.input_tokens,
                completion_tokens=existing.output_tokens,
                total_tokens=getattr(existing, "total_tokens", 0) or existing.input_tokens + existing.output_tokens,
                cached_tokens=existing.cache_read_tokens,
                cache_creation_tokens=existing.cache_write_tokens,
                reasoning_tokens=existing.reasoning_tokens,
            )

        try:
            self.context_engine.on_session_start(self.session_id)
        except Exception:
            logger.debug("context_engine.on_session_start failed", exc_info=True)

        if self.hook_registry.has_hooks("on_session_start"):
            self.hook_registry.fire(
                "on_session_start",
                session_id=self.session_id,
                model=self.config.provider.model,
                parent_session_id=self._parent_session_id,
            )

    def _record_persistence_error(self, operation: str, exc: Exception) -> None:
        message = f"{operation}: {type(exc).__name__}"
        if message not in self._persistence_errors:
            self._persistence_errors.append(message)
            logger.warning("Session persistence failed (%s)", message)

    def _emit_event(
        self,
        event: StreamEvent,
        *,
        extra_callback: EventCallback | None = None,
    ) -> None:
        # Gate events originate in tool workers. Prefer their original run context
        # over the current turn, which may have advanced after cancellation.
        if not event.turn_id:
            ctx = current_run_context()
            if ctx is not None and ctx.session_id == self.session_id:
                event = replace(event, turn_id=ctx.turn_id, iteration=ctx.iteration)
            if not event.turn_id and self._current_turn_id:
                event = replace(event, turn_id=self._current_turn_id)
        if (event.turn_id and event.turn_id == self._current_turn_id
                and (not event.session_id or event.session_id == self.session_id)):
            if extra_callback is None:
                extra_callback = self._active_turn_callback
            if not event.session_id:
                event = replace(event, session_id=self.session_id)
        if self.event_callback is not None:
            try:
                self.event_callback(event)
            except Exception:
                logger.debug("Agent event_callback raised", exc_info=True)
        if extra_callback is not None and extra_callback is not self.event_callback:
            try:
                extra_callback(event)
            except Exception:
                logger.debug("Turn event_callback raised", exc_info=True)
        if self.hook_registry.has_hooks("on_event"):
            try:
                self.hook_registry.emit_event(event)
            except Exception:
                logger.debug("HookRegistry.emit_event raised", exc_info=True)

    def _unobserved_deltas(self) -> bool:
        """Check at emission time: callbacks and on_event hooks can change mid-stream."""
        return (
            self._active_turn_callback is None
            and self.event_callback is None
            and self._turn_running
            and type(self) is AIAgent
            and "_emit_event" not in vars(self)
            and type(self)._emit_event is _DEFAULT_EMIT
            and not self.hook_registry.has_hooks("on_event")
        )

    def _record_usage(self, usage_dict: Mapping[str, Any]) -> None:
        with self._state_lock:
            for key in self._session_usage:
                self._session_usage[key] += int(usage_dict.get(key, 0) or 0)

    # ── Byte-stable tool & system prompt assembly ────────────────────────────

    def _make_tool_context(
        self,
        *,
        turn_id: str = "",
        tool_call_id: str = "",
        task_id: str = "",
        include_terminal: bool = True,
        interrupt_token: InterruptToken | None = None,
    ) -> ToolExecutionContext:
        backend: TerminalBackend | None = None
        if include_terminal:
            # Lazily materialize terminal_backend only if already created OR terminal tool exists
            if self._terminal_backend is not None:
                backend = self._terminal_backend
            elif "terminal" in self.tool_registry or "process_manage" in self.tool_registry:
                backend = self.terminal_backend

        effective_token = interrupt_token or self._active_turn_token or self.interrupt_token
        return ToolExecutionContext(
            session_id=self.session_id,
            turn_id=turn_id or self._current_turn_id,
            tool_call_id=tool_call_id,
            task_id=task_id or self._task_id,
            workspace_dir=self.config.workspace_dir,
            terminal_backend=backend,
            process_registry=self.process_registry,
            approval_gate=self.approval_gate,
            approval_handler=self.approval_handler,
            clarify_gate=self.clarify_gate,
            clarify_handler=self.clarify_handler,
            session_store=self.session_store,
            memory_store=self.memory_store,
            skill_source=self.skill_source,
            hook_registry=self.hook_registry,
            interrupt_token=effective_token,
            delegation_runner=self._delegation_runner if self.config.delegation.enabled else None,
            delegation_provider=self.delegation_provider,
            delegation_config=self.config.delegation,
            todo_store=self._todo_store,
            redactor=self._redactor,
            registry=self.tool_registry,
            enabled_tools=self._enabled_tool_names if self._tools_resolved else None,
            enabled_toolsets=self.config.enabled_toolsets,
            disabled_toolsets=self.config.disabled_toolsets,
            redact_secrets=self.config.redact_secrets,
            extra_secrets=self.config.extra_secrets_to_redact,
            agent_config=self.config,
            parent_agent=self,
            metadata=dict(self.config.metadata),
            file_state=self._file_state,
        )

    def _ensure_tools_resolved(self, *, force: bool = False) -> None:
        with self._state_lock:
            if self._tools_resolved and not force:
                return
            probe_ctx = self._make_tool_context(include_terminal=False)
            # Attach terminal backend only if needed so local backend check_fn passes cleanly
            if self._terminal_backend is not None:
                probe_ctx.terminal_backend = self._terminal_backend
            elif "terminal" in self.tool_registry or "process_manage" in self.tool_registry:
                try:
                    probe_ctx.terminal_backend = self.terminal_backend
                except Exception:
                    logger.debug("Terminal backend unavailable during tool probe", exc_info=True)

            surface = resolve_tool_definitions_with_metadata(
                self.tool_registry,
                ctx=probe_ctx,
                enabled_toolsets=self.config.enabled_toolsets,
                disabled_toolsets=self.config.disabled_toolsets,
                defer_tool_search=self.config.defer_tool_search,
                context_length=self.context_engine.context_length,
            )
            tool_defs = list(surface.tool_defs)
            raw_defs = list(surface.raw_tool_defs)
            resolved_names = set(surface.resolved_names)

            # Include any tools dynamically exposed by a custom ContextEngine
            try:
                ce_tools = self.context_engine.get_tools() or []
            except Exception:
                ce_tools = []
            for td in ce_tools:
                if not isinstance(td, dict):
                    continue
                fn = td.get("function") if isinstance(td.get("function"), dict) else td
                name = str(fn.get("name") or "")
                if name and name not in resolved_names:
                    wrapped = td if "function" in td else {"type": "function", "function": td}
                    tool_defs.append(wrapped)
                    raw_defs.append(wrapped)
                    resolved_names.add(name)

            self._active_tool_defs = tool_defs
            self._raw_tool_defs = raw_defs
            self._enabled_tool_names = frozenset(resolved_names)
            self._tools_resolved = True

    def refresh_tools(self) -> frozenset[str]:
        """Explicitly re-resolve the tool surface (e.g. after registering custom tools or MCP)."""
        self._transcript_index = None
        self._ensure_tools_resolved(force=True)
        return self._enabled_tool_names

    # ── Runtime hot-reconfiguration ──────────────────────────────────────────

    def reconfigure(
        self,
        *,
        provider: ProviderConfig | None = None,
        fallback_providers: Sequence[ProviderConfig] | None = None,
        auxiliary_providers: Mapping[str, ProviderConfig] | None = None,
        max_iterations: int | None = None,
        approval: ApprovalConfig | None = None,
        compression: CompressionConfig | None = None,
        delegation: DelegationConfig | None = None,
        skill_curator: SkillCuratorConfig | None = None,
        redact_secrets: bool | None = None,
        extra_secrets_to_redact: Sequence[str] | None = None,
        system_prompt: str | None = _UNSET,
        system_prompt_append: str | None = _UNSET,
        enabled_toolsets: Sequence[str] | None = _UNSET,
        disabled_toolsets: Sequence[str] | None = None,
        defer_tool_search: bool | None = None,
        refresh_prompt: bool = False,
        approval_handler: ApprovalHandler | ApprovalCallable | None = _UNSET,
        clarify_handler: ClarifyHandler | ClarifyCallable | None = _UNSET,
        curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = _UNSET,
        event_callback: EventCallback | None = _UNSET,
        llm_client: LLMClient | None = _UNSET,
        _cancelled: threading.Event | None = None,
    ) -> AgentConfig:
        """Atomically hot-reconfigure this agent at a safe turn boundary.

        Acquires ``_turn_lock`` so active turns complete uninterrupted, validates the
        replacement :class:`AgentConfig` before mutating any live state (atomic
        rollback on invalid inputs), refreshes affected subcomponents, and preserves
        the cached system prompt unless ``refresh_prompt=True`` so prompt KV caches
        are never broken unexpectedly mid-session.
        """
        with self._turn_lock:
            if _cancelled is not None and _cancelled.is_set():
                return self.config
            config, clients_to_close = self._apply_config(
                provider=provider,
                fallback_providers=fallback_providers,
                auxiliary_providers=auxiliary_providers,
                max_iterations=max_iterations,
                approval=approval,
                compression=compression,
                delegation=delegation,
                skill_curator=skill_curator,
                redact_secrets=redact_secrets,
                extra_secrets_to_redact=extra_secrets_to_redact,
                system_prompt=system_prompt,
                system_prompt_append=system_prompt_append,
                enabled_toolsets=enabled_toolsets,
                disabled_toolsets=disabled_toolsets,
                defer_tool_search=defer_tool_search,
                refresh_prompt=refresh_prompt,
                approval_handler=approval_handler,
                clarify_handler=clarify_handler,
                curator_review_handler=curator_review_handler,
                event_callback=event_callback,
                llm_client=llm_client,
            )
            for stale in clients_to_close:
                try:
                    stale.close()
                except Exception:
                    logger.debug("Evicted LLMClient.close() failed during reconfigure()", exc_info=True)
            return config

    def _apply_config(
        self,
        *,
        provider: ProviderConfig | None = None,
        fallback_providers: Sequence[ProviderConfig] | None = None,
        auxiliary_providers: Mapping[str, ProviderConfig] | None = None,
        max_iterations: int | None = None,
        approval: ApprovalConfig | None = None,
        compression: CompressionConfig | None = None,
        delegation: DelegationConfig | None = None,
        skill_curator: SkillCuratorConfig | None = None,
        redact_secrets: bool | None = None,
        extra_secrets_to_redact: Sequence[str] | None = None,
        system_prompt: str | None = _UNSET,
        system_prompt_append: str | None = _UNSET,
        enabled_toolsets: Sequence[str] | None = _UNSET,
        disabled_toolsets: Sequence[str] | None = None,
        defer_tool_search: bool | None = None,
        refresh_prompt: bool = False,
        approval_handler: ApprovalHandler | ApprovalCallable | None = _UNSET,
        clarify_handler: ClarifyHandler | ClarifyCallable | None = _UNSET,
        curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = _UNSET,
        event_callback: EventCallback | None = _UNSET,
        llm_client: LLMClient | None = _UNSET,
    ) -> tuple[AgentConfig, list[LLMClient]]:
        """Validate and install one configuration while the caller owns the turn lock."""
        if self._closed:
            raise RuntimeError("AIAgent has been closed")

        # Validate typed inputs BEFORE mutating any live state.
        if provider is not None and not isinstance(provider, ProviderConfig):
            raise TypeError(f"provider must be ProviderConfig, got {type(provider).__name__}")
        if fallback_providers is not None:
            fb_tuple = tuple(fallback_providers)
            for idx, fb in enumerate(fb_tuple):
                if not isinstance(fb, ProviderConfig):
                    raise TypeError(f"fallback_providers[{idx}] must be ProviderConfig, got {type(fb).__name__}")
        else:
            fb_tuple = None
        if auxiliary_providers is not None:
            aux_dict = dict(auxiliary_providers)
            for k, v in aux_dict.items():
                if not isinstance(v, ProviderConfig):
                    raise TypeError(f"auxiliary_providers[{k!r}] must be ProviderConfig, got {type(v).__name__}")
        else:
            aux_dict = None
        if max_iterations is not None and isinstance(max_iterations, bool):
            raise TypeError("max_iterations must be an int, not bool")
        new_budget = IterationBudget(max_iterations) if max_iterations is not None else None
        for field_name, value in (("system_prompt", system_prompt), ("system_prompt_append", system_prompt_append)):
            if value is not _UNSET and value is not None and not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string or None")
        if approval is not None and not isinstance(approval, ApprovalConfig):
            raise TypeError(f"approval must be ApprovalConfig, got {type(approval).__name__}")
        if compression is not None and not isinstance(compression, CompressionConfig):
            raise TypeError(f"compression must be CompressionConfig, got {type(compression).__name__}")
        if delegation is not None and not isinstance(delegation, DelegationConfig):
            raise TypeError(f"delegation must be DelegationConfig, got {type(delegation).__name__}")
        if skill_curator is not None and not isinstance(skill_curator, SkillCuratorConfig):
            raise TypeError(f"skill_curator must be SkillCuratorConfig, got {type(skill_curator).__name__}")

        updates: dict[str, Any] = {}
        if provider is not None:
            updates["provider"] = provider
        if fb_tuple is not None:
            updates["fallback_providers"] = fb_tuple
        if aux_dict is not None:
            updates["auxiliary_providers"] = aux_dict
        if max_iterations is not None:
            updates["max_iterations"] = max_iterations
        if approval is not None:
            updates["approval"] = approval
        if compression is not None:
            updates["compression"] = compression
        if delegation is not None:
            updates["delegation"] = delegation
        if skill_curator is not None:
            updates["skill_curator"] = skill_curator
        if redact_secrets is not None:
            updates["redact_secrets"] = bool(redact_secrets)
        if extra_secrets_to_redact is not None:
            updates["extra_secrets_to_redact"] = tuple(extra_secrets_to_redact)
        if system_prompt is not _UNSET:
            updates["system_prompt"] = system_prompt
        if system_prompt_append is not _UNSET:
            updates["system_prompt_append"] = system_prompt_append
        if enabled_toolsets is not _UNSET:
            updates["enabled_toolsets"] = enabled_toolsets
        if disabled_toolsets is not None:
            updates["disabled_toolsets"] = disabled_toolsets
        if defer_tool_search is not None:
            updates["defer_tool_search"] = bool(defer_tool_search)

        # Construct & validate replacement AgentConfig atomically before any mutation.
        new_config = replace(self.config, **updates) if updates else self.config
        clients_to_close: list[LLMClient] = []

        with self._state_lock:
            if self._closed:
                raise RuntimeError("AIAgent has been closed")
            old_config = self.config
            self._transcript_index = None
            self.config = new_config

            redaction_changed = (
                new_config.redact_secrets != old_config.redact_secrets
                or new_config.extra_secrets_to_redact != old_config.extra_secrets_to_redact
            )
            if redaction_changed:
                self._secret_redactor = SecretRedactor(
                    enabled=new_config.redact_secrets,
                    extra_secrets=new_config.extra_secrets_to_redact,
                )
                self._redactor._inner = self._secret_redactor

            provider_changed = new_config.provider != old_config.provider
            fallbacks_changed = new_config.fallback_providers != old_config.fallback_providers
            aux_changed = new_config.auxiliary_providers != old_config.auxiliary_providers
            client_swapped = llm_client is not _UNSET

            if fallbacks_changed or provider_changed:
                clients_to_close.extend(self._fallback_clients.values())
                self._fallback_clients.clear()

            if client_swapped:
                if self._owns_llm_client and self._llm_client is not None and self._llm_client is not llm_client:
                    clients_to_close.append(self._llm_client)
                self._llm_client = llm_client
                self._owns_llm_client = llm_client is None
            elif provider_changed and self._owns_llm_client:
                if self._llm_client is not None:
                    clients_to_close.append(self._llm_client)
                self._llm_client = None

            if provider_changed or aux_changed or client_swapped or redaction_changed:
                self._auxiliary_client.reconfigure(
                    new_config,
                    primary_client=self._llm_client,
                    redact_secrets=new_config.redact_secrets,
                    extra_secrets=new_config.extra_secrets_to_redact,
                )

            if provider_changed:
                resolved_ctx_len = get_model_context_length(
                    new_config.provider.model,
                    provider=new_config.provider.api_mode.value,
                    config_context_length=new_config.provider.context_length,
                )
                if isinstance(self.context_engine, ContextCompressor):
                    self.context_engine.provider = new_config.provider.api_mode.value
                self.context_engine.update_model(new_config.provider.model, resolved_ctx_len)

            approval_changed = new_config.approval != old_config.approval
            if approval_handler is not _UNSET:
                self.approval_handler = approval_handler
            if clarify_handler is not _UNSET:
                self.clarify_handler = clarify_handler
                self.clarify_gate.reconfigure(handler=clarify_handler)

            if (
                approval_changed
                or redaction_changed
                or provider_changed
                or aux_changed
                or client_swapped
                or approval_handler is not _UNSET
            ):
                gate_kwargs: dict[str, Any] = {
                    "config": new_config.approval,
                    "workspace_roots": new_config.resolve_workspace_roots(),
                    "redactor": self._secret_redactor,
                }
                if approval_handler is not _UNSET:
                    gate_kwargs["handler"] = approval_handler
                if new_config.approval.mode != "smart":
                    gate_kwargs["smart_evaluator"] = None
                elif (
                    old_config.approval.mode != "smart"
                    or provider_changed
                    or aux_changed
                    or client_swapped
                    or self.approval_gate.smart_evaluator is None
                ):
                    gate_kwargs["smart_evaluator"] = SmartApprovalEvaluator(
                        lambda msgs: self._auxiliary_client.complete_text("smart_approval", msgs)
                    )
                self.approval_gate.reconfigure(**gate_kwargs)

            compression_changed = new_config.compression != old_config.compression
            if compression_changed or redaction_changed:
                if isinstance(self.context_engine, ContextCompressor):
                    self.context_engine.reconfigure(
                        new_config.compression,
                        redact_secrets=new_config.redact_secrets,
                        extra_secrets=new_config.extra_secrets_to_redact,
                    )
                elif compression_changed:
                    self.context_engine.reconfigure(new_config.compression)

            curator_changed = new_config.skill_curator != old_config.skill_curator
            if curator_review_handler is not _UNSET:
                self.curator_review_handler = curator_review_handler
            if curator_changed or curator_review_handler is not _UNSET or redaction_changed:
                curator_kwargs: dict[str, Any] = {}
                if curator_changed:
                    curator_kwargs["config"] = new_config.skill_curator
                if curator_review_handler is not _UNSET:
                    curator_kwargs["review_handler"] = curator_review_handler
                if redaction_changed:
                    curator_kwargs["redactor"] = self._secret_redactor
                self._skill_curator.reconfigure(**curator_kwargs)

            if event_callback is not _UNSET:
                self.event_callback = event_callback

            if new_budget is not None and self._owns_iteration_budget:
                self.iteration_budget = new_budget

            if refresh_prompt:
                self._cached_system_prompt = None
                self._static_system_prefix = ""
                self._tools_resolved = False

        return self.config, clients_to_close

    async def areconfigure(
        self,
        *,
        provider: ProviderConfig | None = None,
        fallback_providers: Sequence[ProviderConfig] | None = None,
        auxiliary_providers: Mapping[str, ProviderConfig] | None = None,
        max_iterations: int | None = None,
        approval: ApprovalConfig | None = None,
        compression: CompressionConfig | None = None,
        delegation: DelegationConfig | None = None,
        skill_curator: SkillCuratorConfig | None = None,
        redact_secrets: bool | None = None,
        extra_secrets_to_redact: Sequence[str] | None = None,
        system_prompt: str | None = _UNSET,
        system_prompt_append: str | None = _UNSET,
        enabled_toolsets: Sequence[str] | None = _UNSET,
        disabled_toolsets: Sequence[str] | None = None,
        defer_tool_search: bool | None = None,
        refresh_prompt: bool = False,
        approval_handler: ApprovalHandler | ApprovalCallable | None = _UNSET,
        clarify_handler: ClarifyHandler | ClarifyCallable | None = _UNSET,
        curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = _UNSET,
        event_callback: EventCallback | None = _UNSET,
        llm_client: LLMClient | None = _UNSET,
    ) -> AgentConfig:
        """Queue updates with turns and close evicted async clients before returning."""
        options = dict(
            provider=provider,
            fallback_providers=fallback_providers,
            auxiliary_providers=auxiliary_providers,
            max_iterations=max_iterations,
            approval=approval,
            compression=compression,
            delegation=delegation,
            skill_curator=skill_curator,
            redact_secrets=redact_secrets,
            extra_secrets_to_redact=extra_secrets_to_redact,
            system_prompt=system_prompt,
            system_prompt_append=system_prompt_append,
            enabled_toolsets=enabled_toolsets,
            disabled_toolsets=disabled_toolsets,
            defer_tool_search=defer_tool_search,
            refresh_prompt=refresh_prompt,
            approval_handler=approval_handler,
            clarify_handler=clarify_handler,
            curator_review_handler=curator_review_handler,
            event_callback=event_callback,
            llm_client=llm_client,
        )
        if getattr(self.reconfigure, "__func__", None) is not _DEFAULT_RECONFIGURE:
            # A host override is allowed to perform blocking work and must
            # observe the same calls and cancellation flag as before.
            cancelled = threading.Event()
            try:
                return await asyncio.to_thread(self.reconfigure, _cancelled=cancelled, **options)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async with self._turn_lock:
            # Never occupy an executor thread while waiting for the current
            # turn: it might need that very thread for its next model call.
            config, stale = self._apply_config(**options)
            await _aclose_clients(stale)
            return config

    def _reconstruct_static_prefix(self, cached_prompt: str, *, system_message: str | None = None) -> str:
        """Reconstruct the cacheable static prefix when resuming a persisted session."""
        if not cached_prompt:
            return ""
        effective_sys = system_message if system_message is not None else self._session_system_message
        try:
            _, candidate = build_system_prompt(
                self.config,
                valid_tool_names=self._enabled_tool_names,
                memory_store=None,
                skill_source=None,
                system_message=effective_sys,
                context_length=self.context_engine.context_length,
                skip_context_files=True,
                skip_memory=True,
                include_steer_note=(self._spawn_depth == 0),
                session_start_date=self._session_start_date,
            )
            if candidate and cached_prompt.startswith(candidate):
                return candidate
        except Exception:
            logger.debug("Could not rebuild candidate static prefix on resume", exc_info=True)
        # Fallback: split before the earliest volatile section marker if present
        for marker in ("\n\n## Available Skills", "\n\n## Persistent Memory", "\n\n# Runtime Environment"):
            idx = cached_prompt.find(marker)
            if idx > 0:
                return cached_prompt[:idx]
        return cached_prompt

    def _save_system_prompt(self, prompt: str) -> None:
        try:
            update = getattr(self.session_store, "update_prompt", None)
            if callable(update):
                update(self.session_id, prompt, system_message=self._session_system_message)
                return
            # Backward compatibility for third-party duck-typed stores.
            rec = self.session_store.get_session(self.session_id)
            if rec is None:
                raise LookupError("Missing session for prompt update")
            rec.system_prompt = prompt
            if self._session_system_message is not None:
                rec.metadata["_hermes_system_message"] = self._session_system_message
            else:
                rec.metadata.pop("_hermes_system_message", None)
            self.session_store.save_session(rec)
        except Exception as exc:
            self._record_persistence_error("update_prompt", exc)

    def _ensure_system_prompt(self, *, system_message: str | None = None, persist: bool = True) -> str:
        """Build the byte-stable system prompt ONCE per session; never rebuild mid-conversation."""
        with self._state_lock:
            self._ensure_tools_resolved()
            if system_message is not None:
                self._session_system_message = system_message
            if self._cached_system_prompt is not None:
                if not self._static_system_prefix:
                    self._static_system_prefix = self._reconstruct_static_prefix(
                        self._cached_system_prompt,
                        system_message=system_message,
                    )
                return self._cached_system_prompt
            effective_sys = system_message if system_message is not None else self._session_system_message
            full_prompt, static_prefix = build_system_prompt(
                self.config,
                valid_tool_names=self._enabled_tool_names,
                memory_store=self.memory_store,
                skill_source=self.skill_source,
                system_message=effective_sys,
                context_length=self.context_engine.context_length,
                skip_memory=(self._spawn_depth > 0),
                include_steer_note=(self._spawn_depth == 0),
                session_start_date=self._session_start_date,
            )
            self._cached_system_prompt = full_prompt
            self._static_system_prefix = static_prefix
            if persist:
                self._save_system_prompt(full_prompt)
            return full_prompt

    def _refresh_system_prompt_after_compression(self, *, system_message: str | None = None, persist: bool = True) -> str:
        """Refresh system prompt strictly at a context-compression boundary (the ONE allowed exception)."""
        with self._state_lock:
            self._ensure_tools_resolved(force=True)
            if system_message is not None:
                self._session_system_message = system_message
            effective_sys = self._session_system_message
            full_prompt, static_prefix = build_system_prompt(
                self.config,
                valid_tool_names=self._enabled_tool_names,
                memory_store=self.memory_store,
                skill_source=self.skill_source,
                system_message=effective_sys,
                context_length=self.context_engine.context_length,
                skip_memory=(self._spawn_depth > 0),
                include_steer_note=(self._spawn_depth == 0),
                session_start_date=self._session_start_date,
            )
            self._cached_system_prompt = full_prompt
            self._static_system_prefix = static_prefix
            if persist:
                self._save_system_prompt(full_prompt)
            return full_prompt

    # ── Provider route client management ─────────────────────────────────────

    def _build_client(self, provider_cfg: ProviderConfig) -> LLMClient:
        return self._client_factory(provider_cfg)

    def _get_route_client(
        self,
        route_idx: int,
        provider_cfg: ProviderConfig,
    ) -> LLMClient:
        with self._state_lock:
            if route_idx == 0:
                if self._llm_client is None:
                    self._llm_client = self._build_client(provider_cfg)
                    self._owns_llm_client = True
                    if self._auxiliary_client._primary_client is None:
                        self._auxiliary_client._primary_client = self._llm_client
                return self._llm_client

            client = self._fallback_clients.get(route_idx)
            if client is None:
                client = self._build_client(provider_cfg)
                self._fallback_clients[route_idx] = client
            return client

    # ── Active child tracking & stop fan-out ─────────────────────────────────

    def _register_active_child(self, child: AIAgent) -> None:
        with self._state_lock:
            self._active_children.append(child)

    def _unregister_active_child(self, child: AIAgent) -> None:
        with self._state_lock:
            self._active_children = [c for c in self._active_children if c is not child]

    def _drain_pending_steers(self) -> list[str]:
        with self._state_lock:
            if not self._pending_steers:
                return []
            drained = list(self._pending_steers)
            self._pending_steers.clear()
            return drained

    # ── Public conversational API ────────────────────────────────────────────

    def chat(
        self,
        message: str,
        *,
        system_message: str | None = None,
        event_callback: EventCallback | None = None,
    ) -> str:
        """Convenience synchronous chat returning only the assistant's final response string."""
        result = self.run_conversation(
            message,
            system_message=system_message,
            event_callback=event_callback,
        )
        return result.final_response

    def _begin_turn(self, event_callback: EventCallback | None) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("AIAgent has been closed")
            if self._owns_iteration_budget:
                self.iteration_budget = IterationBudget(max_total=self.config.max_iterations)
            self._search_ledger = SearchLedger()
            self._persistence_errors.clear()
            self._active_turn_callback = event_callback
            self._turn_running = True

    def _end_turn(self) -> bool:
        """Unbind turn callbacks and claim any teardown deferred by close()."""
        with self._state_lock:
            self._active_turn_callback = None
            self._turn_running = False
            return self._closed

    def run_conversation(
        self,
        user_message: str,
        *,
        conversation_history: Sequence[Mapping[str, Any]] | None = None,
        system_message: str | None = None,
        task_id: str | None = None,
        event_callback: EventCallback | None = None,
    ) -> TurnResult:
        """Run one full synchronous agent turn and return a :class:`TurnResult`."""
        with self._turn_lock:
            self._begin_turn(event_callback)
            try:
                return run_turn_loop(
                    self,
                    user_message,
                    conversation_history=conversation_history,
                    system_message=system_message,
                    task_id=task_id,
                    event_callback=event_callback,
                )
            finally:
                if self._end_turn():
                    self._release_resources()

    async def _arun_conversation_native(
        self,
        user_message: str,
        *,
        conversation_history: list[dict[str, Any]] | None = None,
        system_message: str | None = None,
        task_id: str | None = None,
        event_callback: EventCallback | None = None,
        _acquired_flag: list[bool] | None = None,
    ) -> TurnResult:
        """Execute a turn natively on the event loop while honoring ``_turn_lock`` serialization."""
        async with self._turn_lock:
            self._begin_turn(event_callback)
            if _acquired_flag is not None:
                _acquired_flag[0] = True
            try:
                return await arun_turn_loop(
                    self,
                    user_message,
                    conversation_history=conversation_history,
                    system_message=system_message,
                    task_id=task_id,
                    event_callback=event_callback,
                )
            finally:
                if _acquired_flag is not None:
                    _acquired_flag[0] = False
                if self._end_turn():
                    await self._arelease_resources()

    async def arun_conversation(
        self,
        user_message: str,
        *,
        conversation_history: list[dict[str, Any]] | None = None,
        system_message: str | None = None,
        task_id: str | None = None,
        event_callback: EventCallback | None = None,
    ) -> TurnResult:
        """Execute one conversation turn asynchronously with native event-loop concurrency and cancellation."""
        if self._closed:
            raise RuntimeError("AIAgent has been closed")
        return await _arun_conversation(
            self,
            user_message,
            conversation_history=conversation_history,
            system_message=system_message,
            task_id=task_id,
            event_callback=event_callback,
        )

    def astream(
        self,
        user_message: str,
        *,
        conversation_history: list[dict[str, Any]] | None = None,
        system_message: str | None = None,
        task_id: str | None = None,
        event_callback: EventCallback | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Async iterator yielding real-time typed :class:`StreamEvent`s for one conversation turn."""
        if self._closed:
            raise RuntimeError("AIAgent has been closed")
        return _astream(
            self,
            user_message,
            conversation_history=conversation_history,
            system_message=system_message,
            task_id=task_id,
            event_callback=event_callback,
        )

    def interrupt(self, reason: str | None = None, *, hard_cancel: bool = False) -> None:
        """Interrupt the current turn (and fan out immediately to all active subagents)."""
        msg = reason or "Interrupted by caller"
        self.interrupt_token.trigger(msg, hard_cancel=hard_cancel)
        with self._state_lock:
            children = list(self._active_children)
        for child in children:
            try:
                child.interrupt(reason=msg, hard_cancel=hard_cancel)
            except Exception:
                logger.debug("Child interrupt fan-out failed", exc_info=True)

    def steer(self, message: str) -> bool:
        """Queue a mid-turn user steering message delivered right after the next tool round.

        Preserves the byte-stable system prompt invariant (steers ride standalone
        user rows, never mutating the system prompt).
        """
        cleaned = (message or "").strip()
        if not cleaned:
            return False
        with self._state_lock:
            self._pending_steers.append(cleaned)
        return True

    def compress_now(
        self,
        messages: list[dict[str, Any]] | None = None,
        *,
        focus_topic: str | None = None,
        force: bool = True,
        system_message: str | None = None,
    ) -> list[dict[str, Any]]:
        """Explicitly compact ``messages`` (or this agent's current transcript) right now."""
        with self._turn_lock:
            if self._closed:
                raise RuntimeError("AIAgent has been closed")
            target = copy.deepcopy(messages) if messages is not None else self.history
            if not target:
                return []
            if messages is not None:
                # An explicit transcript is a detached operation. It must not
                # replace the active prompt, compression history or session rows.
                engine = self.context_engine.clone_for_agent()
                return engine.compress(target, focus_topic=focus_topic, force=force)
            compacted, _did = _perform_compression(
                self,
                target,
                turn_id=self._current_turn_id or "manual_compress",
                iteration=0,
                emit=self._emit_event,
                force=force,
                bypass_cooldown=True,
                focus_topic=focus_topic,
                system_message=system_message,
            )
            with self._state_lock:
                self._transcript_index = None
                self._history = _snapshot_history(compacted)
            return compacted

    def curate_skills(
        self,
        *,
        apply: bool | None = None,
        force: bool = True,
    ) -> CurationResult:
        """Distill reusable procedural skills from the current session transcript synchronously."""
        with self._turn_lock:
            if self._closed:
                raise RuntimeError("AIAgent has been closed")
            messages = self.history
            result = self._skill_curator.curate(messages, apply=apply, force=force)
            if result.status != "error":
                fp = _transcript_fingerprint(messages)
                if fp:
                    with self._state_lock:
                        self._last_curated_fingerprint = fp
            return result

    async def acurate_skills(
        self,
        *,
        apply: bool | None = None,
        force: bool = True,
    ) -> CurationResult:
        """Distill reusable procedural skills from the current session transcript asynchronously."""
        if self._closed:
            raise RuntimeError("AIAgent has been closed")
        messages = self.history
        result = await self._skill_curator.acurate(messages, apply=apply, force=force)
        if result.status != "error":
            fp = _transcript_fingerprint(messages)
            if fp:
                with self._state_lock:
                    self._last_curated_fingerprint = fp
        return result

    def _claim_auto_curation_snapshot(self) -> list[dict[str, Any]] | None:
        """Atomically claim the current transcript for session-end curation at most once."""
        with self._state_lock:
            if self._spawn_depth > 0:
                return None
            cfg = self.config.skill_curator
            if not (cfg.enabled and cfg.auto_on_session_end):
                return None
            if self.skill_source is None:
                return None
            if self.interrupt_token.is_set():
                return None
            fp = _transcript_fingerprint(self._history)
            if not fp or fp == self._last_curated_fingerprint:
                return None
            eligible, _reason = self._skill_curator.should_curate(self._history, force=False)
            if not eligible:
                return None
            self._last_curated_fingerprint = fp
            return _snapshot_history(self._history)

    def _auto_curate_on_session_end(self) -> CurationResult | None:
        """Run non-fatal automatic post-session skill distillation if configured and eligible."""
        snapshot = self._claim_auto_curation_snapshot()
        if snapshot is None:
            return None
        try:
            return self._skill_curator.curate(snapshot, force=False)
        except Exception:
            logger.warning("Automatic post-session skill curation failed", exc_info=True)
            return None

    async def _aauto_curate_on_session_end(self) -> CurationResult | None:
        """Async non-fatal automatic post-session skill distillation if configured and eligible."""
        snapshot = self._claim_auto_curation_snapshot()
        if snapshot is None:
            return None
        try:
            return await self._skill_curator.acurate(snapshot, force=False)
        except Exception:
            logger.warning("Automatic async post-session skill curation failed", exc_info=True)
            return None

    def reset_session(self, new_session_id: str | None = None) -> str:
        """Close out the current session cleanly and begin a fresh session ID."""
        with self._turn_lock:
            if self._closed:
                raise RuntimeError("AIAgent has been closed")
            self._auto_curate_on_session_end()
            if self.hook_registry.has_hooks("on_session_end"):
                self.hook_registry.fire(
                    "on_session_end",
                    session_id=self.session_id,
                    messages=self.history,
                )
            try:
                self.context_engine.on_session_end(self.session_id, self.history)
            except Exception:
                pass

            with self._state_lock:
                self.session_id = new_session_id or f"sess_{uuid.uuid4().hex[:16]}"
                self._task_id = self.session_id
                self._session_start_date = datetime.now(UTC).strftime("%Y-%m-%d")
                self._transcript_index = None
                self._history.clear()
                self._last_curated_fingerprint = None
                self._cached_system_prompt = None
                self._static_system_prefix = ""
                self._session_system_message = None
                self._tools_resolved = False
                self._persistence_errors.clear()
                self._pending_steers.clear()
                self._file_state.clear()
                self._todo_store.clear()
                self._search_ledger = SearchLedger()
                self._subdir_hints = SubdirectoryHintTracker(self.config.workspace_dir)
                self._auxiliary_client.set_session_id(self.session_id)
                if self._owns_iteration_budget:
                    self.iteration_budget = IterationBudget(max_total=self.config.max_iterations)
                self.interrupt_token.clear()
                for key in self._session_usage:
                    self._session_usage[key] = 0

            try:
                self.context_engine.on_session_reset()
            except Exception:
                pass

            self._init_session()
            return self.session_id

    # ── MCP convenience lifecycle ────────────────────────────────────────────

    def connect_mcp(self, *, raise_on_error: bool = False) -> dict[str, list[Any]]:
        """Connect all configured MCP servers synchronously and refresh the tool surface."""
        if self._mcp_manager is None:
            return {}
        discovered = self._mcp_manager.connect_all(raise_on_error=raise_on_error)
        self.refresh_tools()
        return discovered

    async def aconnect_mcp(self, *, raise_on_error: bool = False) -> dict[str, list[Any]]:
        """Connect all configured MCP servers asynchronously and refresh the tool surface."""
        if self._mcp_manager is None:
            return {}
        discovered = await self._mcp_manager.aconnect_all(raise_on_error=raise_on_error)
        self.refresh_tools()
        return discovered

    # ── Teardown & context managers ──────────────────────────────────────────

    def _begin_close(self) -> bool:
        """Close admission immediately. Only the active turn may release its resources."""
        with self._state_lock:
            if self._closed:
                return False
            self._transcript_index = None
            self._closed = True
            active = self._turn_running
        if active:
            # The caller may itself be an event callback, tool worker, or a
            # thread needed to unblock an injected client. Never join it here.
            self.interrupt("Agent closing", hard_cancel=True)
        return not active

    def close(self) -> None:
        """Stop admission and cancel any live turn, deferring cleanup until it unwinds."""
        if self._begin_close():
            self._auto_curate_on_session_end()
            self._release_resources()

    def _release_resources(self, *, async_clients: list[LLMClient] | None = None) -> None:
        with self._state_lock:
            children = list(self._active_children)
            owned_clients: list[LLMClient] = list(self._fallback_clients.values())
            if self._owns_llm_client and self._llm_client is not None:
                owned_clients.append(self._llm_client)
            self._fallback_clients.clear()

        for child in children:
            try:
                child.interrupt("Parent agent closing", hard_cancel=True)
            except Exception:
                pass

        if self.hook_registry.has_hooks("on_session_end"):
            try:
                self.hook_registry.fire(
                    "on_session_end",
                    session_id=self.session_id,
                    messages=_snapshot_history(self._history),
                )
            except Exception:
                logger.debug("on_session_end hook raised during close()", exc_info=True)

        try:
            self.context_engine.on_session_end(self.session_id, _snapshot_history(self._history))
        except Exception:
            logger.debug("context_engine.on_session_end failed during close()", exc_info=True)

        if self._mcp_manager is not None:
            try:
                self._mcp_manager.close_all()
            except Exception:
                logger.debug("MCPClientManager.close_all() failed", exc_info=True)

        if self._owns_process_registry:
            try:
                self.process_registry.cleanup()
            except Exception:
                logger.debug("ProcessRegistry.cleanup() failed", exc_info=True)

        if self._owns_terminal_backend and self._terminal_backend is not None:
            try:
                self._terminal_backend.cleanup()
            except Exception:
                logger.debug("TerminalBackend.cleanup() failed", exc_info=True)

        try:
            self._auxiliary_client.close()
        except Exception:
            logger.debug("AuxiliaryClient.close() failed", exc_info=True)

        for client in owned_clients:
            if async_clients is not None and callable(getattr(client, "aclose", None)):
                async_clients.append(client)
                continue
            try:
                client.close()
            except Exception:
                logger.debug("LLMClient.close() failed", exc_info=True)

        if self._owns_session_store:
            try:
                self.session_store.close()
            except Exception:
                logger.debug("SessionStore.close() failed", exc_info=True)

    async def aclose(self) -> None:
        """Cancel a live turn or close idle resources on their owning loop."""
        if self._begin_close():
            try:
                await self._aauto_curate_on_session_end()
            finally:
                await self._arelease_resources()

    async def _arelease_resources(self) -> None:
        try:
            if self._mcp_manager is not None:
                try:
                    await self._mcp_manager.aclose_all()
                except Exception:
                    logger.debug("MCPClientManager.aclose_all() failed", exc_info=True)
        finally:
            clients: list[LLMClient] = []
            self._release_resources(async_clients=clients)
            await _aclose_clients(clients)

    def __enter__(self) -> AIAgent:
        if self._mcp_manager is not None:
            self.connect_mcp()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> AIAgent:
        if self._mcp_manager is not None:
            await self.aconnect_mcp()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()


async def _aclose_clients(clients: list[LLMClient]) -> None:
    if clients:
        await drain_on_cancel(asyncio.create_task(_dispose_clients(clients)))


async def _dispose_clients(clients: list[LLMClient]) -> None:
    for client in clients:
        try:
            if callable(getattr(client, "aclose", None)):
                await client.aclose()
            else:
                client.close()
        except Exception:
            logger.debug("Evicted LLMClient cleanup failed", exc_info=True)


_DEFAULT_RECONFIGURE = AIAgent.reconfigure
_DEFAULT_EMIT = AIAgent._emit_event

__all__ = [
    "AIAgent",
    "TurnResult",
]
