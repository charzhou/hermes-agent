"""Subagent delegation engine for ``hermes-core``.

Faithfully harvests Hermes's subagent architecture into a clean, per-agent,
zero-global subsystem:
- Pluggable :class:`DelegationProvider` routing with :class:`DefaultDelegationProvider`.
- Isolated child :class:`AIAgent` instances sharing the parent's
  :class:`IterationBudget` via :class:`ScopedIterationBudget`.
- Role-based capability scoping (``leaf`` vs ``orchestrator``) and strict
  ``max_spawn_depth`` enforcement with privilege-intersection (children can never
  exceed the parent's tool surface; ``clarify`` and ``memory`` are always blocked).
- Single and concurrent batch execution capped by ``max_concurrent_children``,
  propagating ``contextvars`` into worker threads.
- Structured ``output_schema`` contract enforcement with 1 bounded correction
  retry — raw child text is NEVER discarded on validation miss.
- Linked child :class:`InterruptToken` and stop fan-out via ``_active_children``.
- Background process ownership cleanup and ``handoff`` transfer back to parent
  via :class:`ProcessRegistry`.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from hermes_core.agent.iteration_budget import IterationBudget
from hermes_core.config import DelegationConfig, ProviderConfig
from hermes_core.events import EventType, StreamEvent
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.protocols import (
    DelegationProvider,
    DelegationRoute,
    DelegationRouteError,
)
from hermes_core.tools.toolsets import select_tool_names

if TYPE_CHECKING:
    from hermes_core.agent.core import AIAgent
    from hermes_core.tools.registry import ToolExecutionContext

logger = logging.getLogger(__name__)

DELEGATE_BLOCKED_TOOLSETS: frozenset[str] = frozenset({"clarify", "memory"})
DELEGATE_BLOCKED_TOOLS: frozenset[str] = frozenset({"clarify", "memory", "delegate_task"})
ORCHESTRATOR_BLOCKED_TOOLS: frozenset[str] = frozenset({"clarify", "memory"})

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_CHILD_SYSTEM_PROMPT_ADDENDUM = (
    "You are an isolated subagent executing a focused delegated task.\n"
    "- Work thoroughly using your available tools and return a concise, factual report.\n"
    "- State exact file paths, test/command outputs, and any unresolved blockers.\n"
    "- Do not invent results you did not observe."
)


# ── Scoped shared IterationBudget ────────────────────────────────────────────


class ScopedIterationBudget(IterationBudget):
    """Child iteration budget enforcing BOTH a per-child cap AND the parent's shared budget.

    Every ``consume()`` / ``refund()`` updates both this child's local counter and
    the parent's shared :class:`IterationBudget` atomically.
    """

    def __init__(self, parent: IterationBudget, local_limit: int) -> None:
        super().__init__(max_total=max(1, int(local_limit)))
        self._parent = parent

    @property
    def parent(self) -> IterationBudget:
        return self._parent

    @property
    def remaining(self) -> int:
        with self._lock:
            local_rem = max(0, self.max_total - self._used)
            return min(local_rem, self._parent.remaining)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._used >= self.max_total or self._parent.exhausted

    @property
    def usage_ratio(self) -> float:
        with self._lock:
            local_ratio = 1.0 if self.max_total <= 0 else min(1.0, self._used / self.max_total)
            return max(local_ratio, self._parent.usage_ratio)

    def snapshot(self) -> dict[str, int]:
        """Return an atomic snapshot reflecting both local and parent remaining budgets."""
        with self._lock:
            local_rem = max(0, self.max_total - self._used)
            effective_rem = min(local_rem, self._parent.remaining)
            return {
                "used": self._used,
                "remaining": effective_rem,
                "max_total": self.max_total,
            }

    def consume(self, n: int = 1) -> bool:
        if n <= 0:
            return True
        with self._lock:
            if self._used + n > self.max_total:
                return False
            if not self._parent.consume(n):
                return False
            self._used += n
            return True

    def refund(self, n: int = 1) -> None:
        if n <= 0:
            return
        with self._lock:
            actual = min(n, self._used)
            if actual > 0:
                self._used -= actual
                self._parent.refund(actual)


# ── Default DelegationProvider ───────────────────────────────────────────────


class DefaultDelegationProvider(DelegationProvider):
    """Default delegation router honoring :class:`DelegationConfig`."""

    @property
    def name(self) -> str:
        return "default"

    def resolve_route(
        self,
        task: Mapping[str, Any],
        config: DelegationConfig,
    ) -> DelegationRoute:
        raw_toolsets = task.get("toolsets")
        toolsets: tuple[str, ...] | None = None
        if raw_toolsets is not None:
            if not isinstance(raw_toolsets, (list, tuple)) or not all(
                isinstance(t, str) and t.strip() for t in raw_toolsets
            ):
                raise DelegationRouteError("task.toolsets must be a list of non-empty strings")
            toolsets = tuple(t.strip() for t in raw_toolsets)

        raw_max_iter = task.get("max_iterations")
        max_iter = config.child_max_iterations
        if raw_max_iter is not None:
            try:
                requested = int(raw_max_iter)
                if requested < 1:
                    raise DelegationRouteError("task.max_iterations must be >= 1")
                max_iter = min(requested, config.child_max_iterations)
            except (TypeError, ValueError) as exc:
                raise DelegationRouteError(f"Invalid task.max_iterations: {raw_max_iter!r}") from exc

        return DelegationRoute(
            provider=config.child_provider,
            toolsets=toolsets,
            max_iterations=max_iter,
            timeout_seconds=config.child_timeout_seconds,
            label=str(task.get("role") or "leaf"),
        )


# ── Output schema validation (harvested from agent/subagents/output_schema.py) ─


def coerce_output_schema(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a caller-supplied ``output_schema`` dict."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None
    if not raw:
        return None
    return dict(raw)


def append_output_contract(prompt: str, schema: dict[str, Any]) -> str:
    """Append strict JSON output schema instructions to a child task prompt."""
    schema_json = json.dumps(schema, indent=2, ensure_ascii=False, sort_keys=True)
    return (
        f"{prompt}\n\n"
        "## Required Output Format\n"
        "Your final response MUST be valid JSON conforming to the following JSON Schema. "
        "Output ONLY the JSON value (no prose outside JSON or fenced ```json block):\n"
        f"```json\n{schema_json}\n```"
    )


def extract_json_candidate(text: str) -> tuple[Any, str | None]:
    """Attempt to extract and parse JSON from plain text, fenced code, or outermost braces."""
    stripped = (text or "").strip()
    if not stripped:
        return None, "Response was empty; expected JSON."

    # 1. Direct parse
    try:
        return json.loads(stripped), None
    except ValueError:
        pass

    # 2. Fenced ```json ... ``` blocks (try last block first, then earlier ones)
    fences = _JSON_FENCE_RE.findall(stripped)
    for block in reversed(fences):
        try:
            return json.loads(block.strip()), None
        except ValueError:
            continue

    # 3. Outermost {...} or [...] span
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                return json.loads(candidate), None
            except ValueError:
                continue

    return None, "Could not parse valid JSON from response."


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _validate_schema_stdlib(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Lightweight JSON-Schema validator fallback when ``jsonschema`` is unavailable."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(value, expected_type):
            errors.append(f"{path}: expected type '{expected_type}', got {type(value).__name__}")
            return errors
    elif isinstance(expected_type, list):
        if not any(_matches_json_type(value, str(t)) for t in expected_type):
            errors.append(f"{path}: expected one of types {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} is not in enum {schema['enum']!r}")

    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}, got {value!r}")

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    errors.append(f"{path}: missing required property '{key}'")
        props = schema.get("properties")
        if isinstance(props, dict):
            for key, sub_schema in props.items():
                if key in value and isinstance(sub_schema, dict):
                    errors.extend(_validate_schema_stdlib(value[key], sub_schema, f"{path}.{key}"))
            if schema.get("additionalProperties") is False:
                extra = [k for k in value if k not in props]
                if extra:
                    errors.append(f"{path}: unexpected additional properties {extra}")

    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(_validate_schema_stdlib(item, items_schema, f"{path}[{idx}]"))
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path}: expected at least {min_items} item(s), got {len(value)}")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(f"{path}: expected at most {max_items} item(s), got {len(value)}")

    elif isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string length {len(value)} < minLength {min_len}")

    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(f"{path}: value {value} < minimum {minimum}")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(f"{path}: value {value} > maximum {maximum}")

    return errors


def validate_output(text: str, schema: dict[str, Any]) -> tuple[Any | None, list[str]]:
    """Extract JSON from ``text`` and validate it against ``schema``."""
    parsed, parse_err = extract_json_candidate(text)
    if parse_err is not None:
        return None, [parse_err]

    try:
        import jsonschema  # type: ignore[import-untyped]

        validator = jsonschema.Draft7Validator(schema)
        errs = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
        if errs:
            formatted = [
                f"{'.'.join(map(str, e.path)) or '$'}: {e.message}"
                for e in errs[:10]
            ]
            return None, formatted
        return parsed, []
    except ImportError:
        errs = _validate_schema_stdlib(parsed, schema)
        if errs:
            return None, errs[:10]
        return parsed, []
    except Exception as exc:
        logger.debug("jsonschema validation fell back to stdlib validator: %s", exc)
        errs = _validate_schema_stdlib(parsed, schema)
        if errs:
            return None, errs[:10]
        return parsed, []


# ── Toolset scoping helpers ──────────────────────────────────────────────────


def resolve_child_tool_surface(
    parent_agent: AIAgent,
    *,
    role: str,
    requested_toolsets: Sequence[str] | None,
    delegation_config: DelegationConfig,
    can_spawn_nested: bool,
) -> tuple[str, ...]:
    """Compute exact allowed tool names for a child agent (strictly subset of parent)."""
    parent_registry = parent_agent.tool_registry
    parent_allowed = set(parent_agent.enabled_tool_names)

    # Always strip blocked tools (clarify, memory, and delegate_task for leaves)
    blocked = set(ORCHESTRATOR_BLOCKED_TOOLS if (role == "orchestrator" and can_spawn_nested) else DELEGATE_BLOCKED_TOOLS)

    if requested_toolsets:
        requested_names = select_tool_names(
            parent_registry,
            enabled_toolsets=requested_toolsets,
            disabled_toolsets=DELEGATE_BLOCKED_TOOLSETS,
        )
        # Strict intersection: child may NEVER escalate beyond parent's enabled tools
        allowed = requested_names & parent_allowed
    else:
        allowed = set(parent_allowed)

    if not delegation_config.inherit_mcp_toolsets:
        mcp_tools = {
            e.name
            for e in parent_registry.list_tools()
            if e.toolset == "mcp" or e.toolset.startswith("mcp-")
        }
        allowed -= mcp_tools

    allowed -= blocked
    return tuple(sorted(allowed))


def _build_child_prompt(goal: str, context: str | None, output_schema: dict[str, Any] | None) -> str:
    parts: list[str] = [f"## Task Goal\n{goal.strip()}"]
    if context and context.strip():
        parts.append(f"## Context\n{context.strip()}")
    prompt = "\n\n".join(parts)
    if output_schema is not None:
        prompt = append_output_contract(prompt, output_schema)
    return prompt


def _providers_equal(a: ProviderConfig, b: ProviderConfig) -> bool:
    return a == b


@dataclass
class SubagentTaskOutcome:
    """Structured result for one delegated child agent."""

    task_index: int
    subagent_id: str
    goal: str
    role: str
    depth: int
    status: str  # "completed" | "failed" | "interrupted" | "timed_out" | "rejected"
    summary: str = ""
    error: str | None = None
    iterations_used: int = 0
    duration_ms: float = 0.0
    parsed_output: Any = None
    schema_valid: bool | None = None
    schema_errors: list[str] | None = None
    handed_off_processes: list[str] | None = None
    usage: dict[str, int] | None = None
    correction_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_index": self.task_index,
            "subagent_id": self.subagent_id,
            "goal": self.goal,
            "role": self.role,
            "depth": self.depth,
            "status": self.status,
            "summary": self.summary,
            "iterations_used": self.iterations_used,
            "duration_ms": round(self.duration_ms, 2),
        }
        if self.error:
            payload["error"] = self.error
        if self.schema_valid is not None:
            payload["schema_valid"] = self.schema_valid
        if self.parsed_output is not None:
            payload["parsed_output"] = self.parsed_output
        if self.schema_errors:
            payload["schema_errors"] = list(self.schema_errors)
        if self.correction_status:
            payload["correction_status"] = self.correction_status
        if self.handed_off_processes:
            payload["handed_off_processes"] = list(self.handed_off_processes)
        if self.usage:
            payload["usage"] = dict(self.usage)
        return payload


class DelegationRunner:
    """Per-agent delegation orchestrator wired into ``ToolExecutionContext.delegation_runner``."""

    def __init__(self, parent_agent: AIAgent) -> None:
        self._parent = parent_agent

    def __call__(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        ctx: ToolExecutionContext | None = None,
        parent_agent: AIAgent | None = None,
        config: DelegationConfig | None = None,
        delegation_provider: DelegationProvider | None = None,
        interrupt_token: InterruptToken | None = None,
    ) -> dict[str, Any]:
        parent = parent_agent or self._parent
        cfg = config or parent.config.delegation
        provider = delegation_provider or parent.delegation_provider or DefaultDelegationProvider()
        parent_token = interrupt_token or parent.interrupt_token
        parent_depth = getattr(parent, "_spawn_depth", 0)
        child_depth = parent_depth + 1

        if not cfg.enabled:
            return {"success": False, "error": "Subagent delegation is disabled.", "results": []}
        if child_depth > cfg.max_spawn_depth:
            return {
                "success": False,
                "error": (
                    f"Maximum subagent spawn depth ({cfg.max_spawn_depth}) reached at depth {parent_depth}."
                ),
                "results": [],
            }
        if not tasks:
            return {"success": False, "error": "No tasks provided for delegation.", "results": []}
        if parent.iteration_budget.exhausted:
            return {
                "success": False,
                "error": "Parent iteration budget exhausted; cannot spawn subagents.",
                "results": [],
            }
        if len(tasks) > cfg.max_concurrent_children:
            return {
                "success": False,
                "error": (
                    f"Requested {len(tasks)} tasks, exceeding max_concurrent_children={cfg.max_concurrent_children}."
                ),
                "results": [],
            }

        parent_task_id = (ctx.task_id if ctx is not None and ctx.task_id else parent.session_id)

        if len(tasks) == 1:
            outcomes = [
                self._run_single_task(
                    task=tasks[0],
                    task_index=0,
                    parent=parent,
                    cfg=cfg,
                    provider=provider,
                    parent_token=parent_token,
                    child_depth=child_depth,
                    parent_task_id=parent_task_id,
                )
            ]
        else:
            max_workers = max(1, min(len(tasks), cfg.max_concurrent_children))
            outcomes_by_idx: dict[int, SubagentTaskOutcome] = {}
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="hermes-subagent",
            ) as pool:
                futures: dict[concurrent.futures.Future[SubagentTaskOutcome], int] = {}
                for idx, task in enumerate(tasks):
                    cv_ctx = contextvars.copy_context()
                    fut = pool.submit(
                        cv_ctx.run,
                        self._run_single_task,
                        task=task,
                        task_index=idx,
                        parent=parent,
                        cfg=cfg,
                        provider=provider,
                        parent_token=parent_token,
                        child_depth=child_depth,
                        parent_task_id=parent_task_id,
                    )
                    futures[fut] = idx
                for fut in concurrent.futures.as_completed(futures):
                    idx = futures[fut]
                    try:
                        outcomes_by_idx[idx] = fut.result()
                    except Exception as exc:
                        goal = str(tasks[idx].get("goal") or "")
                        outcomes_by_idx[idx] = SubagentTaskOutcome(
                            task_index=idx,
                            subagent_id=f"sub_{uuid.uuid4().hex[:8]}",
                            goal=goal,
                            role=str(tasks[idx].get("role") or "leaf"),
                            depth=child_depth,
                            status="failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
            outcomes = [outcomes_by_idx[i] for i in range(len(tasks))]

        any_success = any(o.status == "completed" for o in outcomes)
        all_success = all(o.status == "completed" for o in outcomes)
        return {
            "success": all_success,
            "partial_success": any_success and not all_success,
            "results": [o.to_dict() for o in outcomes],
        }

    def _run_single_task(
        self,
        *,
        task: Mapping[str, Any],
        task_index: int,
        parent: AIAgent,
        cfg: DelegationConfig,
        provider: DelegationProvider,
        parent_token: InterruptToken,
        child_depth: int,
        parent_task_id: str,
    ) -> SubagentTaskOutcome:
        from hermes_core.agent.core import AIAgent

        started = time.monotonic()
        subagent_id = f"sub_{uuid.uuid4().hex[:10]}"
        goal = str(task.get("goal") or "").strip()
        context_text = str(task.get("context") or "")
        requested_role = str(task.get("role") or "leaf").strip().lower()
        output_schema = coerce_output_schema(task.get("output_schema"))

        can_spawn_nested = (
            cfg.orchestrator_enabled
            and requested_role == "orchestrator"
            and child_depth < cfg.max_spawn_depth
        )
        effective_role = "orchestrator" if can_spawn_nested else "leaf"

        # Resolve route via DelegationProvider
        try:
            route = provider.resolve_route(task, cfg)
        except DelegationRouteError as exc:
            return SubagentTaskOutcome(
                task_index=task_index,
                subagent_id=subagent_id,
                goal=goal,
                role=effective_role,
                depth=child_depth,
                status="rejected",
                error=str(exc),
                duration_ms=(time.monotonic() - started) * 1000.0,
            )

        if parent_token.is_set():
            return SubagentTaskOutcome(
                task_index=task_index,
                subagent_id=subagent_id,
                goal=goal,
                role=effective_role,
                depth=child_depth,
                status="interrupted",
                error="Parent agent was interrupted before child started.",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )

        if parent.iteration_budget.exhausted:
            return SubagentTaskOutcome(
                task_index=task_index,
                subagent_id=subagent_id,
                goal=goal,
                role=effective_role,
                depth=child_depth,
                status="rejected",
                error="Parent iteration budget exhausted; cannot spawn subagent.",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )

        # Build child ProviderConfig
        base_provider = route.provider or cfg.child_provider or parent.config.provider
        if route.model and route.model != base_provider.model:
            base_provider = replace(base_provider, model=route.model)
        if route.reasoning_effort is not None and route.reasoning_effort != base_provider.reasoning_effort:
            base_provider = replace(base_provider, reasoning_effort=route.reasoning_effort)

        # Compute child iteration cap + scoped shared budget
        child_max_iter = min(
            route.max_iterations or cfg.child_max_iterations,
            cfg.child_max_iterations,
        )
        parent_budget = parent.iteration_budget
        child_budget = ScopedIterationBudget(parent_budget, local_limit=child_max_iter)

        # Scope tools strictly within parent's enabled surface
        requested_ts = route.toolsets or (tuple(task["toolsets"]) if isinstance(task.get("toolsets"), list) else None)
        child_tools = resolve_child_tool_surface(
            parent,
            role=effective_role,
            requested_toolsets=requested_ts,
            delegation_config=cfg,
            can_spawn_nested=can_spawn_nested,
        )

        # Configure nested delegation for child
        child_delegation_cfg = replace(
            cfg,
            enabled=can_spawn_nested,
            orchestrator_enabled=can_spawn_nested,
        )

        existing_append = parent.config.system_prompt_append or ""
        child_append = (
            f"{existing_append}\n\n{_CHILD_SYSTEM_PROMPT_ADDENDUM}".strip()
            if existing_append
            else _CHILD_SYSTEM_PROMPT_ADDENDUM
        )

        # Enforce strict child tool isolation directly on the cloned ToolRegistry
        child_registry = parent.tool_registry.clone()
        allowed_set = set(child_tools)
        for entry in list(child_registry.list_tools()):
            if entry.name not in allowed_set:
                child_registry.unregister(entry.name)

        child_session_id = f"{parent.session_id}:{subagent_id}"
        child_config = replace(
            parent.config,
            provider=base_provider,
            max_iterations=child_max_iter,
            system_prompt_append=child_append,
            enabled_toolsets=None,
            disabled_toolsets=DELEGATE_BLOCKED_TOOLSETS,
            delegation=child_delegation_cfg,
            mcp_servers=(),  # Children inherit scoped registry entries, never open new MCP servers
            session_id=child_session_id,
        )

        child_token = parent_token.create_child()
        child_timeout = route.timeout_seconds or cfg.child_timeout_seconds

        # Isolate terminal backend per subagent (own CWD & env-snapshot path) so concurrent
        # children never mutate each other's or the parent's shell state.
        child_terminal_backend = None
        owns_child_terminal = False
        if parent._terminal_backend is not None or ({"terminal", "process_manage"} & set(child_tools)):
            base_backend = parent.terminal_backend
            clone_fn = getattr(base_backend, "clone_for_subagent", None)
            if callable(clone_fn):
                child_terminal_backend = clone_fn(subagent_id)
                owns_child_terminal = child_terminal_backend is not base_backend
            else:
                child_terminal_backend = base_backend
                owns_child_terminal = False

        # AIAgent binds the compressor to the child's own auxiliary client. A
        # second interrupt-bound client here would have no lifecycle owner.
        child_context_engine = parent.context_engine.clone_for_agent()

        # Reuse parent's LLMClient if provider config matches (critical for mock/injected clients)
        inherited_client = (
            parent._llm_client
            if (parent._llm_client is not None and _providers_equal(base_provider, parent.config.provider))
            else None
        )

        child_agent = AIAgent(
            child_config,
            tool_registry=child_registry,
            hook_registry=parent.hook_registry.clone(),
            session_store=parent.session_store,
            memory_store=None,  # Children never mutate or inject parent memory
            skill_source=parent.skill_source,
            context_engine=child_context_engine,
            delegation_provider=provider if can_spawn_nested else None,
            approval_handler=parent.approval_handler,
            clarify_handler=None,  # Children cannot ask clarifying questions
            terminal_backend=child_terminal_backend,
            process_registry=parent.process_registry,
            llm_client=inherited_client,
            client_factory=parent._client_factory,
            execution_pools=parent.execution_pools,
            event_callback=None,  # Parent emits SUBAGENT_START / SUBAGENT_END
            iteration_budget=child_budget,
            interrupt_token=child_token,
            _spawn_depth=child_depth,
            _parent_session_id=parent.session_id,
            _task_id=subagent_id,
            _owns_terminal_backend=owns_child_terminal,
            _owns_process_registry=False,
            _owns_session_store=False,
            _owns_llm_client=(inherited_client is None),
        )

        parent._emit_event(
            StreamEvent(
                type=EventType.SUBAGENT_START,
                session_id=parent.session_id,
                turn_id=parent._current_turn_id,
                data={
                    "subagent_id": subagent_id,
                    "task_index": task_index,
                    "goal": goal,
                    "role": effective_role,
                    "depth": child_depth,
                    "model": base_provider.model,
                    "tool_count": len(child_tools),
                },
            )
        )

        parent._register_active_child(child_agent)
        timed_out_flag = threading.Event()
        timer: threading.Timer | None = None

        def _on_timeout() -> None:
            timed_out_flag.set()
            child_token.trigger(f"subagent timeout after {child_timeout:g}s", hard_cancel=True)

        if child_timeout and child_timeout > 0:
            timer = threading.Timer(child_timeout, _on_timeout)
            timer.daemon = True
            timer.start()

        outcome: SubagentTaskOutcome
        handoff_completed = False
        try:
            prompt = _build_child_prompt(goal, context_text, output_schema)
            turn = child_agent.run_conversation(prompt, task_id=subagent_id)
            raw_summary = turn.final_response or ""
            iterations_used = turn.api_calls
            usage_totals = dict(turn.usage) if turn.usage else {}

            parsed_output: Any = None
            schema_valid: bool | None = None
            schema_errors: list[str] | None = None
            correction_status: str | None = None
            correction_error: str | None = None

            if output_schema is not None and turn.completed and not timed_out_flag.is_set():
                parsed_output, errs = validate_output(raw_summary, output_schema)
                if not errs:
                    schema_valid = True
                elif child_budget.exhausted:
                    schema_valid = False
                    schema_errors = errs
                    correction_status = "budget_exhausted"
                    correction_error = "Output correction skipped: shared or child iteration budget exhausted."
                else:
                    # 1 bounded correction retry in the same child conversation
                    retry_prompt = (
                        "Your previous response did not match the required JSON Schema:\n"
                        + "\n".join(f"- {e}" for e in errs)
                        + "\n\nPlease reply ONLY with valid JSON conforming strictly to the schema."
                    )
                    retry_turn = child_agent.run_conversation(
                        retry_prompt,
                        conversation_history=turn.messages,
                        task_id=subagent_id,
                    )
                    iterations_used += retry_turn.api_calls
                    for k, v in (retry_turn.usage or {}).items():
                        usage_totals[k] = usage_totals.get(k, 0) + int(v or 0)
                    retry_text = retry_turn.final_response or ""
                    if not retry_turn.completed or retry_turn.failed or retry_turn.interrupted:
                        schema_valid = False
                        schema_errors = errs
                        correction_status = retry_turn.failure_reason or "failed"
                        correction_error = f"Output correction failed: {retry_turn.error or correction_status}"
                    elif retry_text:
                        parsed_retry, retry_errs = validate_output(retry_text, output_schema)
                        if not retry_errs:
                            raw_summary = retry_text
                            parsed_output = parsed_retry
                            schema_valid = True
                            correction_status = "corrected"
                        else:
                            # Preserve raw text on miss (prefer retry text if non-empty, else initial)
                            raw_summary = retry_text or raw_summary
                            schema_valid = False
                            schema_errors = retry_errs
                            correction_status = "invalid"
                    else:
                        schema_valid = False
                        schema_errors = errs
                        correction_status = "invalid"

            # Hand off any child-marked persist_on_release processes to parent before cleanup
            handed_off = self._handoff_child_processes(
                parent=parent,
                child_task_id=subagent_id,
                parent_task_id=parent_task_id,
            )
            handoff_completed = True

            if timed_out_flag.is_set():
                status = "timed_out"
                err_msg = f"Subagent timed out after {child_timeout:g}s"
            elif turn.interrupted or child_token.is_set():
                status = "interrupted"
                err_msg = turn.error or child_token.reason or "Subagent interrupted"
            elif turn.failed or not turn.completed or correction_error:
                status = "failed"
                err_msg = correction_error or turn.error or "Subagent turn failed"
            else:
                status = "completed"
                err_msg = None

            outcome = SubagentTaskOutcome(
                task_index=task_index,
                subagent_id=subagent_id,
                goal=goal,
                role=effective_role,
                depth=child_depth,
                status=status,
                summary=raw_summary,
                error=err_msg,
                iterations_used=iterations_used,
                duration_ms=(time.monotonic() - started) * 1000.0,
                parsed_output=parsed_output,
                schema_valid=schema_valid,
                schema_errors=schema_errors,
                correction_status=correction_status,
                handed_off_processes=handed_off or None,
                usage=usage_totals or None,
            )
        except Exception as exc:
            logger.exception("Subagent %s failed: %s", subagent_id, exc)
            outcome = SubagentTaskOutcome(
                task_index=task_index,
                subagent_id=subagent_id,
                goal=goal,
                role=effective_role,
                depth=child_depth,
                status="timed_out" if timed_out_flag.is_set() else "failed",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
        finally:
            if timer is not None:
                timer.cancel()
            parent._unregister_active_child(child_agent)
            parent_token.detach_child(child_token)
            # Clean up any remaining child-owned background processes; if the child crashed
            # before handoff completed, include persist_on_release processes so none are orphaned.
            if parent.process_registry is not None:
                try:
                    parent.process_registry.cleanup(
                        task_id=subagent_id,
                        include_persisted=not handoff_completed,
                    )
                except Exception:
                    logger.debug("ProcessRegistry cleanup failed for child %s", subagent_id, exc_info=True)
            try:
                child_agent.close()
            except Exception:
                logger.debug("Child AIAgent.close() failed for %s", subagent_id, exc_info=True)

        parent._emit_event(
            StreamEvent(
                type=EventType.SUBAGENT_END,
                session_id=parent.session_id,
                turn_id=parent._current_turn_id,
                data={
                    "subagent_id": subagent_id,
                    "task_index": task_index,
                    "goal": goal,
                    "role": effective_role,
                    "depth": child_depth,
                    "status": outcome.status,
                    "iterations_used": outcome.iterations_used,
                    "duration_ms": round(outcome.duration_ms, 2),
                    "schema_valid": outcome.schema_valid,
                },
                error=outcome.error,
            )
        )
        return outcome

    @staticmethod
    def _handoff_child_processes(
        *,
        parent: AIAgent,
        child_task_id: str,
        parent_task_id: str,
    ) -> list[str]:
        registry = parent.process_registry
        if registry is None:
            return []
        handed_off: list[str] = []
        try:
            running = registry.running_owned_by(child_task_id)
        except Exception:
            return []
        for proc_session in running:
            if getattr(proc_session, "persist_on_release", False):
                transferred = registry.handoff(
                    proc_session.id,
                    from_owner=child_task_id,
                    to_owner=parent_task_id,
                    to_task_id=parent_task_id,
                    to_session_key=parent.session_id,
                    note=f"Handed off from subagent {child_task_id}",
                )
                if transferred is not None:
                    handed_off.append(proc_session.id)
        return handed_off


__all__ = [
    "DELEGATE_BLOCKED_TOOLS",
    "DELEGATE_BLOCKED_TOOLSETS",
    "DefaultDelegationProvider",
    "DelegationProvider",
    "DelegationRoute",
    "DelegationRouteError",
    "DelegationRunner",
    "ORCHESTRATOR_BLOCKED_TOOLS",
    "ScopedIterationBudget",
    "SubagentTaskOutcome",
    "append_output_contract",
    "coerce_output_schema",
    "extract_json_candidate",
    "resolve_child_tool_surface",
    "validate_output",
]
