"""``delegate_task`` tool schema and handler for subagent delegation.

Delegates execution strictly to ``ctx.delegation_runner`` (implemented in
``hermes_core.agent.subagents``), supporting single & batch tasks, ``role``
(``leaf`` / ``orchestrator``), ``output_schema``, and dynamic extra per-task
parameters from an injected ``DelegationProvider``.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any, Optional

from hermes_core.config import DelegationConfig
from hermes_core.runtime.async_utils import resolve_maybe_awaitable
from hermes_core.runtime.protocols import RESERVED_TASK_PARAMETERS
from hermes_core.tools.registry import (
    ToolExecutionContext,
    ToolRegistry,
    _kwargs_accepted_by,
    tool_error,
)

logger = logging.getLogger(__name__)

VALID_ROLES: frozenset[str] = frozenset({"leaf", "orchestrator"})


def _effective_delegation_config(ctx: Optional[ToolExecutionContext]) -> DelegationConfig:
    if ctx is not None:
        if ctx.delegation_config is not None:
            return ctx.delegation_config
        if ctx.agent_config is not None:
            return ctx.agent_config.delegation
    return DelegationConfig()


def _build_description(cfg: DelegationConfig, addendum: str = "") -> str:
    orchestration = cfg.orchestrator_enabled and cfg.max_spawn_depth >= 2
    if orchestration:
        depth_rule = (
            f"- Children with role='orchestrator' may spawn nested subagents up to "
            f"max_spawn_depth={cfg.max_spawn_depth}.\n"
        )
    else:
        depth_rule = "- Children cannot spawn further subagents.\n"

    base = (
        "Spawn one or more isolated subagents in parallel and receive their final summaries.\n\n"
        "USE FOR: reasoning-heavy subtasks, work that would crowd your context, or independent "
        "parallel workstreams.\n"
        "DO NOT USE FOR: single trivial tool calls or tasks requiring direct user interaction.\n\n"
        "RULES:\n"
        "- Children know nothing of this conversation: pass all required file paths, constraints, "
        "and context in each task's 'context' field.\n"
        "- Child summaries are self-reports: verify critical side effects directly.\n"
        f"- Up to {cfg.max_concurrent_children} tasks may be dispatched per call.\n"
        f"{depth_rule}"
    )
    if addendum:
        return f"{base}\n{addendum.strip()}"
    return base


DELEGATE_TASK_SCHEMA: dict[str, Any] = {
    "name": "delegate_task",
    "description": _build_description(DelegationConfig()),
    "parameters": {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "description": (
                    "One or more independent subagent tasks to run (concurrently up to "
                    "max_concurrent_children). A single task may also be passed as a one-item list."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "goal": {
                            "type": "string",
                            "description": "Specific, self-contained objective for this subagent.",
                        },
                        "context": {
                            "type": "string",
                            "description": (
                                "Background this child needs (file paths, error messages, constraints). "
                                "Each child only sees its own context."
                            ),
                        },
                        "role": {
                            "type": "string",
                            "enum": ["leaf", "orchestrator"],
                            "description": (
                                "'leaf' (default): worker without nested delegation. "
                                "'orchestrator': may delegate subtasks when orchestrator_enabled and depth allows."
                            ),
                            "default": "leaf",
                        },
                        "toolsets": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional explicit subset of toolsets granted to this child.",
                        },
                        "output_schema": {
                            "type": "object",
                            "description": (
                                "Optional JSON Schema the child's final answer should satisfy "
                                "(validated with one correction retry; raw text is never discarded)."
                            ),
                        },
                        "max_iterations": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Optional iteration cap for this child.",
                        },
                    },
                    "required": ["goal"],
                },
            },
        },
        "required": [],
    },
}


def _build_dynamic_schema_overrides(
    ctx: Optional[ToolExecutionContext] = None,
) -> dict[str, Any]:
    """Rebuild schema limits and ``DelegationProvider`` extra params deterministically."""
    cfg = _effective_delegation_config(ctx)
    params = copy.deepcopy(DELEGATE_TASK_SCHEMA["parameters"])
    tasks_prop = params["properties"]["tasks"]
    tasks_prop["maxItems"] = cfg.max_concurrent_children

    addendum = ""
    provider = ctx.delegation_provider if ctx is not None else None
    if provider is not None:
        try:
            extra_params = provider.extra_task_schema_params(cfg) or {}
            if isinstance(extra_params, dict):
                item_props = tasks_prop["items"]["properties"]
                for key, spec in extra_params.items():
                    if key in RESERVED_TASK_PARAMETERS:
                        logger.warning(
                            "DelegationProvider %r attempted to override reserved task param %r; ignoring",
                            getattr(provider, "name", type(provider).__name__),
                            key,
                        )
                        continue
                    if isinstance(spec, dict):
                        item_props[key] = copy.deepcopy(spec)
        except Exception:
            logger.warning("DelegationProvider.extra_task_schema_params failed", exc_info=True)
        try:
            addendum = str(provider.description(cfg) or "")
        except Exception:
            logger.warning("DelegationProvider.description failed", exc_info=True)

    return {
        "description": _build_description(cfg, addendum),
        "parameters": params,
    }


def _normalize_tasks(
    args: dict[str, Any], cfg: DelegationConfig
) -> tuple[list[dict[str, Any]], Optional[str]]:
    raw_tasks = args.get("tasks")
    if raw_tasks is None:
        goal = args.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            return [], (
                "delegate_task requires 'tasks' (a non-empty list of {goal, context?, role?, "
                "toolsets?, output_schema?}) or a top-level 'goal'."
            )
        single: dict[str, Any] = {"goal": goal.strip()}
        for key in ("context", "role", "toolsets", "output_schema", "max_iterations"):
            if args.get(key) is not None:
                single[key] = args[key]
        raw_tasks = [single]

    if not isinstance(raw_tasks, list) or not raw_tasks:
        return [], "'tasks' must be a non-empty list of task objects."
    if len(raw_tasks) > cfg.max_concurrent_children:
        return [], (
            f"Requested {len(raw_tasks)} delegated tasks, exceeding max_concurrent_children="
            f"{cfg.max_concurrent_children}. Split into smaller batches."
        )

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_tasks):
        if not isinstance(raw, dict):
            return [], f"tasks[{idx}] must be an object with at least 'goal'."
        goal = raw.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            return [], f"tasks[{idx}].goal must be a non-empty string."
        role = str(raw.get("role") or "leaf").strip().lower()
        if role not in VALID_ROLES:
            return [], f"tasks[{idx}].role must be one of {sorted(VALID_ROLES)}, got {role!r}."
        if role == "orchestrator" and not cfg.orchestrator_enabled:
            return [], (
                f"tasks[{idx}].role='orchestrator' is disabled in DelegationConfig "
                "(orchestrator_enabled=False). Use role='leaf'."
            )
        task_copy = dict(raw)
        task_copy["goal"] = goal.strip()
        task_copy["role"] = role
        if task_copy.get("output_schema") is not None and not isinstance(
            task_copy["output_schema"], dict
        ):
            return [], f"tasks[{idx}].output_schema must be a JSON Schema object."
        if task_copy.get("toolsets") is not None:
            if not isinstance(task_copy["toolsets"], list) or not all(
                isinstance(t, str) for t in task_copy["toolsets"]
            ):
                return [], f"tasks[{idx}].toolsets must be a list of strings."
        normalized.append(task_copy)

    return normalized, None


def _check_delegate(ctx: Optional[ToolExecutionContext] = None) -> bool:
    if ctx is None:
        return True
    cfg = _effective_delegation_config(ctx)
    if not cfg.enabled or cfg.max_spawn_depth <= 0:
        return False
    return ctx.delegation_runner is not None


def _handle_delegate(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    if ctx is None or ctx.delegation_runner is None:
        return tool_error(
            "Subagent delegation is not available in this execution context.",
            success=False,
        )
    cfg = _effective_delegation_config(ctx)
    if not cfg.enabled or cfg.max_spawn_depth <= 0:
        return tool_error("Subagent delegation is disabled or max_spawn_depth reached.", success=False)

    tasks, err = _normalize_tasks(args, cfg)
    if err:
        return tool_error(err, success=False)

    runner = ctx.delegation_runner
    candidate_kwargs: dict[str, Any] = {
        "tasks": tasks,
        "ctx": ctx,
        "parent_agent": ctx.parent_agent,
        "config": cfg,
        "delegation_provider": ctx.delegation_provider,
        "interrupt_token": ctx.interrupt_token,
    }
    accepted = _kwargs_accepted_by(runner, candidate_kwargs)
    try:
        if "tasks" in accepted:
            raw_result = runner(**accepted)
        else:
            raw_result = runner(tasks, **{k: v for k, v in accepted.items() if k != "tasks"})
        result = resolve_maybe_awaitable(raw_result)
    except Exception as exc:
        logger.exception("delegate_task execution failed: %s", exc)
        return tool_error(f"Delegation failed: {exc}", success=False)

    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False, default=str)
    return json.dumps({"success": True, "results": result}, ensure_ascii=False, default=str)


delegate_task_tool = _handle_delegate


def register_delegate_tool(registry: ToolRegistry) -> None:
    """Register the ``delegate_task`` tool into *registry*."""
    registry.register(
        name="delegate_task",
        toolset="delegation",
        schema=DELEGATE_TASK_SCHEMA,
        handler=_handle_delegate,
        check_fn=_check_delegate,
        emoji="🔀",
        dynamic_schema_overrides=_build_dynamic_schema_overrides,
        compat_args=("goal", "context", "role", "toolsets", "output_schema", "max_iterations"),
        is_builtin=True,
    )


__all__ = [
    "DELEGATE_TASK_SCHEMA",
    "VALID_ROLES",
    "delegate_task_tool",
    "register_delegate_tool",
]
