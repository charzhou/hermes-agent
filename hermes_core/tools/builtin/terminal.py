"""``terminal`` and ``process_manage`` tools wired to ``TerminalBackend``, ``ProcessRegistry``, and ``ApprovalGate``.

Zero module-global state, zero ``os.environ`` reads, zero ``~/.hermes`` access.
Cross-toolset steering hints (file tools, ``execute_code``) are NOT embedded in
the static schema; ``hermes_core.tools.schemas`` injects them dynamically only
when those sibling tools are enabled.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any, Callable, Optional

from hermes_core.approval.gate import ApprovalGate, GateResult, preapproval_note
from hermes_core.tools.registry import (
    ToolExecutionContext,
    ToolRegistry,
    _kwargs_accepted_by,
    tool_error,
)

DEFAULT_TERMINAL_TIMEOUT = 120.0
MAX_TERMINAL_TIMEOUT = 1800.0

TERMINAL_SCHEMA: dict[str, Any] = {
    "name": "terminal",
    "description": (
        "Run shell commands in the configured terminal backend (local or custom pluggable sandbox). "
        "Supports foreground execution with timeout/output bounding and background "
        "process execution (set background=true for long-running servers or builds)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "background": {
                "type": "boolean",
                "description": (
                    "Run the command in the background and return a session_id immediately "
                    "(default: false)."
                ),
                "default": False,
            },
            "timeout": {
                "type": "number",
                "description": (
                    f"Foreground timeout in seconds (default {int(DEFAULT_TERMINAL_TIMEOUT)}, "
                    f"max {int(MAX_TERMINAL_TIMEOUT)})."
                ),
            },
            "workdir": {
                "type": "string",
                "description": "Optional working directory for this command.",
            },
            "pty": {
                "type": "boolean",
                "description": (
                    "Allocate a pseudo-terminal for background interactive processes "
                    "(default: false; only used with background=true)."
                ),
                "default": False,
            },
            "persist_on_release": {
                "type": "boolean",
                "description": (
                    "For background processes: keep running when the turn/agent releases "
                    "(default: false)."
                ),
                "default": False,
            },
            "env": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Optional explicit environment variables for this command.",
            },
        },
        "required": ["command"],
    },
}

PROCESS_MANAGE_SCHEMA: dict[str, Any] = {
    "name": "process_manage",
    "description": (
        "Inspect, read output from, send stdin to, wait on, hand off, or terminate "
        "tracked background processes."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "list",
                    "poll",
                    "log",
                    "wait",
                    "kill",
                    "write",
                    "submit",
                    "close",
                    "handoff",
                ],
                "description": "Operation to perform on background process sessions.",
            },
            "session_id": {
                "type": "string",
                "description": "Target background process session_id (required for all actions except 'list').",
            },
            "data": {
                "type": "string",
                "description": "Text to send to process stdin (for 'write' and 'submit').",
            },
            "timeout": {
                "type": "number",
                "description": "Wait timeout in seconds (for 'wait').",
            },
            "offset": {
                "type": "integer",
                "description": "Starting line index for 'log' (omit for tail).",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of lines to return for 'log' (default: 200).",
                "default": 200,
            },
            "to_owner": {
                "type": "string",
                "description": "Target owner task_id (for 'handoff').",
            },
            "note": {
                "type": "string",
                "description": "Optional handoff note (for 'handoff').",
            },
        },
        "required": ["action"],
    },
}


def check_terminal_requirements(ctx: Optional[ToolExecutionContext] = None) -> bool:
    return ctx is None or ctx.terminal_backend is not None


def check_process_requirements(ctx: Optional[ToolExecutionContext] = None) -> bool:
    return (
        ctx is None
        or ctx.process_registry is not None
        or ctx.terminal_backend is not None
    )


def _is_local_backend(backend: Any) -> bool:
    if hasattr(backend, "is_local"):
        return bool(backend.is_local)
    name = str(getattr(backend, "name", "") or "").lower()
    return name in ("", "local")


def _is_sandboxed_backend(backend: Any) -> bool:
    """Return True ONLY for an explicit ephemeral sandbox (never a persistent or local host)."""
    return bool(getattr(backend, "is_ephemeral_sandbox", False))


def _resolve_workdir(
    workdir: Optional[str], ctx: ToolExecutionContext, backend: Any
) -> Optional[str]:
    is_local = _is_local_backend(backend)
    if workdir and isinstance(workdir, str) and workdir.strip():
        wd = workdir.strip()
        if is_local and not os.path.isabs(wd) and ctx.workspace_dir:
            return os.path.normpath(os.path.join(ctx.workspace_dir, wd))
        return wd
    if ctx.workspace_dir and is_local:
        return ctx.workspace_dir
    return None


def _evaluate_command_approval(
    command: str,
    ctx: ToolExecutionContext,
    *,
    is_sandboxed: bool,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[GateResult]:
    gate = ctx.approval_gate
    if gate is None and ctx.approval_handler is not None:
        gate = ApprovalGate(handler=ctx.approval_handler)
    if gate is None:
        return None
    check_fn = getattr(gate, "check_command", None)
    if not callable(check_fn):
        return None
    kwargs = _kwargs_accepted_by(
        check_fn,
        {
            "session_id": ctx.session_id,
            "tool_name": "terminal",
            "tool_call_id": ctx.tool_call_id,
            "is_sandboxed": is_sandboxed,
            "env": env,
        },
    )
    return check_fn(command, **kwargs)


def _get_process_registry(ctx: Optional[ToolExecutionContext]) -> Optional[Any]:
    if ctx is None:
        return None
    if ctx.process_registry is not None:
        return ctx.process_registry
    if ctx.terminal_backend is not None:
        return getattr(ctx.terminal_backend, "_process_registry", None)
    return None


def terminal_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Execute a foreground or background shell command via ``ctx.terminal_backend``."""
    if ctx is None or ctx.terminal_backend is None:
        return tool_error(
            "No terminal_backend is configured on ToolExecutionContext."
        )

    if "code" in args and not args.get("command"):
        return tool_error(
            "terminal accepts 'command' (a shell command), not 'code'."
        )

    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return tool_error("'command' must be a non-empty string.")

    backend = ctx.terminal_backend
    is_local = _is_local_backend(backend)
    is_sandboxed = _is_sandboxed_backend(backend)

    raw_env = args.get("env")
    env: Optional[dict[str, str]] = None
    if isinstance(raw_env, Mapping):
        env = {str(k): str(v) for k, v in raw_env.items()}

    # 1. Approval gate check BEFORE execution (including explicit env overrides).
    gate_result = _evaluate_command_approval(
        command, ctx, is_sandboxed=is_sandboxed, env=env
    )
    if gate_result is not None and not gate_result.approved:
        return tool_error(
            gate_result.message or gate_result.reason or "Command blocked by approval policy.",
            blocked=True,
            risk_level=gate_result.risk_level.value,
            pattern_key=gate_result.pattern_key,
        )
    if ctx.interrupt_token is not None and ctx.interrupt_token.is_set():
        return tool_error("Terminal execution interrupted.", interrupted=True)

    approval_note = (
        preapproval_note(gate_result.pre_approved)
        if gate_result is not None and gate_result.pre_approved
        else ""
    )

    workdir = _resolve_workdir(args.get("workdir"), ctx, backend)

    background = bool(args.get("background", False))
    if background:
        use_pty = bool(args.get("pty", False))
        persist = bool(args.get("persist_on_release", False))
        proc_reg = _get_process_registry(ctx)

        try:
            if proc_reg is not None and is_local:
                session = proc_reg.spawn_local(
                    command,
                    cwd=workdir,
                    task_id=ctx.task_id,
                    owner_task_id=ctx.task_id,
                    session_key=ctx.session_id,
                    env_vars={**(getattr(backend, "env", None) or {}), **(env or {})},
                    allow_host_home=bool(getattr(backend, "_allow_host_home", False)),
                    use_pty=use_pty,
                    persist_on_release=persist,
                )
                payload: dict[str, Any] = {
                    "status": "running",
                    "session_id": session.id,
                    "pid": session.pid,
                    "command": command,
                    "cwd": session.cwd,
                    "background": True,
                }
                if getattr(session, "pty_fallback", ""):
                    payload["pty_fallback"] = session.pty_fallback
                if approval_note:
                    payload["approval_note"] = approval_note
                return json.dumps(payload, ensure_ascii=False)

            start_bg = getattr(backend, "start_background", None)
            if callable(start_bg):
                bg_kwargs = _kwargs_accepted_by(
                    start_bg,
                    {
                        "cwd": workdir,
                        "env": env,
                        "use_pty": use_pty,
                        "owner_task_id": ctx.task_id,
                        "session_key": ctx.session_id,
                        "persist_on_release": persist,
                    },
                )
                handle = start_bg(command, **bg_kwargs)
                session_id = (
                    getattr(handle, "process_id", None)
                    or getattr(handle, "id", None)
                    or (handle.get("session_id") if isinstance(handle, Mapping) else None)
                    or str(handle)
                )
                payload = {
                    "status": "running",
                    "session_id": session_id,
                    "pid": getattr(handle, "pid", None),
                    "command": command,
                    "cwd": getattr(handle, "cwd", workdir),
                    "background": True,
                }
                if approval_note:
                    payload["approval_note"] = approval_note
                return json.dumps(payload, ensure_ascii=False)

            if proc_reg is not None:
                session = proc_reg.spawn_via_env(
                    backend,
                    command,
                    cwd=workdir,
                    task_id=ctx.task_id,
                    owner_task_id=ctx.task_id,
                    session_key=ctx.session_id,
                    env_vars=env,
                    persist_on_release=persist,
                )
                payload = {
                    "status": "running",
                    "session_id": session.id,
                    "pid": session.pid,
                    "command": command,
                    "cwd": session.cwd,
                    "background": True,
                }
                if approval_note:
                    payload["approval_note"] = approval_note
                return json.dumps(payload, ensure_ascii=False)

            return tool_error(
                "Background execution requires either a ProcessRegistry or a backend "
                "implementing start_background()."
            )
        except Exception as exc:
            return tool_error(f"Failed to start background process: {exc}")

    # Foreground execution
    raw_timeout = args.get("timeout")
    timeout: Optional[float] = None
    if raw_timeout is not None:
        try:
            timeout = float(raw_timeout)
        except (TypeError, ValueError):
            return tool_error(f"Invalid timeout value: {raw_timeout!r}")
        if timeout <= 0:
            return tool_error("timeout must be a positive number.")
        timeout = min(timeout, MAX_TERMINAL_TIMEOUT)
    elif ctx.agent_config is not None:
        timeout = float(ctx.agent_config.terminal.timeout_seconds)

    exec_kwargs = _kwargs_accepted_by(
        backend.execute,
        {
            "cwd": workdir,
            "timeout": timeout,
            "env": env,
            "interrupt_token": ctx.interrupt_token,
        },
    )
    try:
        res = backend.execute(command, **exec_kwargs)
    except Exception as exc:
        return tool_error(f"Terminal execution failed: {exc}")

    if isinstance(res, Mapping):
        payload = dict(res)
    else:
        payload = {
            "output": getattr(res, "output", ""),
            "stdout": getattr(res, "stdout", ""),
            "stderr": getattr(res, "stderr", ""),
            "exit_code": getattr(res, "exit_code", 0),
            "timed_out": bool(getattr(res, "timed_out", False)),
            "interrupted": bool(getattr(res, "interrupted", False)),
            "truncated": bool(getattr(res, "truncated", False)),
            "duration_ms": getattr(res, "duration_ms", 0.0),
            "cwd": getattr(res, "cwd", workdir),
        }
    if approval_note:
        payload["approval_note"] = approval_note
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# process_manage action dispatch table
# ---------------------------------------------------------------------------


def _check_process_ownership(
    reg: Any, sid: str, ctx: ToolExecutionContext
) -> Optional[dict[str, Any]]:
    """Enforce per-task/session ownership before inspecting or controlling a process."""
    get_fn = getattr(reg, "get", None)
    if not callable(get_fn):
        return None
    session = get_fn(sid)
    if session is None:
        return None
    owner = str(getattr(session, "owner_task_id", "") or "")
    caller = str(ctx.task_id or "")
    if owner and owner != caller:
        return {
            "status": "error",
            "error": f"Access denied: process '{sid}' is owned by another task.",
            "blocked": True,
        }
    sess_key = str(getattr(session, "session_key", "") or "")
    caller_sess = str(ctx.session_id or "")
    if not owner and sess_key and caller_sess and sess_key != caller_sess:
        return {
            "status": "error",
            "error": f"Access denied: process '{sid}' belongs to another session.",
            "blocked": True,
        }
    return None


def _call_process_op(
    fn: Callable[..., dict[str, Any]],
    sid: str,
    reg: Any,
    ctx: ToolExecutionContext,
    extra_kwargs: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> dict[str, Any]:
    """Invoke a ProcessRegistry method enforcing per-task ownership."""
    caller = str(ctx.task_id or "")
    candidate_kwargs: dict[str, Any] = dict(extra_kwargs) if isinstance(extra_kwargs, Mapping) else {}
    candidate_kwargs["caller_task_id"] = caller
    accepted = _kwargs_accepted_by(fn, candidate_kwargs)
    if "caller_task_id" not in accepted:
        denied = _check_process_ownership(reg, sid, ctx)
        if denied is not None:
            return denied
    return fn(sid, **accepted)


def _pm_list(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    caller = str(ctx.task_id or "")
    list_kwargs = _kwargs_accepted_by(
        reg.list_sessions,
        {
            "task_id": caller or None,
            "session_key": (ctx.session_id or None) if not caller else None,
            "caller_task_id": caller,
        },
    )
    sessions = reg.list_sessions(**list_kwargs)
    if "caller_task_id" not in list_kwargs and caller:
        sessions = [
            s
            for s in sessions
            if not s.get("owner_task_id") or s.get("owner_task_id") == caller
        ]
    return {"sessions": sessions, "count": len(sessions)}


def _pm_poll(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='poll'."}
    return _call_process_op(reg.poll, sid, reg, ctx)


def _pm_log(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='log'."}
    offset = args.get("offset")
    limit = int(args.get("limit", 200))
    return _call_process_op(reg.read_log, sid, reg, ctx, {"offset": offset, "limit": limit})


def _pm_wait(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='wait'."}
    raw_timeout = args.get("timeout")
    timeout = float(raw_timeout) if raw_timeout is not None else None
    return _call_process_op(
        reg.wait,
        sid,
        reg,
        ctx,
        {"timeout": timeout, "interrupt_token": ctx.interrupt_token},
    )


def _pm_kill(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='kill'."}
    return _call_process_op(reg.kill_process, sid, reg, ctx, {"source": "process_manage.kill"})


def _pm_write(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='write'."}
    data = args.get("data")
    if not isinstance(data, str):
        return {"error": "'data' string is required for action='write'."}
    caller = str(ctx.task_id or "")
    kwargs = _kwargs_accepted_by(reg.write_stdin, {"caller_task_id": caller})
    if "caller_task_id" not in kwargs:
        denied = _check_process_ownership(reg, sid, ctx)
        if denied is not None:
            return denied
    return reg.write_stdin(sid, data, **kwargs)


def _pm_submit(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='submit'."}
    data = str(args.get("data") or "")
    caller = str(ctx.task_id or "")
    kwargs = _kwargs_accepted_by(reg.submit_stdin, {"caller_task_id": caller})
    if "caller_task_id" not in kwargs:
        denied = _check_process_ownership(reg, sid, ctx)
        if denied is not None:
            return denied
    return reg.submit_stdin(sid, data, **kwargs)


def _pm_close(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='close'."}
    return _call_process_op(reg.close_stdin, sid, reg, ctx)


def _pm_handoff(reg: Any, args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
    sid = str(args.get("session_id") or "").strip()
    to_owner = str(args.get("to_owner") or "").strip()
    if not sid:
        return {"error": "'session_id' is required for action='handoff'."}
    if not to_owner:
        return {"error": "'to_owner' is required for action='handoff'."}
    note = str(args.get("note") or "")
    transferred = reg.transfer_ownership(
        sid,
        from_owner=ctx.task_id,
        to_owner=to_owner,
        to_task_id=to_owner,
        note=note,
    )
    if transferred is None:
        return {
            "status": "error",
            "error": f"Could not transfer process '{sid}' (not found, exited, or not owned by current task).",
        }
    return {
        "status": "transferred",
        "session_id": transferred.id,
        "owner_task_id": transferred.owner_task_id,
        "handoff_note": transferred.handoff_note,
    }


_PROCESS_ACTIONS: dict[
    str, Callable[[Any, dict[str, Any], ToolExecutionContext], dict[str, Any]]
] = {
    "list": _pm_list,
    "poll": _pm_poll,
    "log": _pm_log,
    "wait": _pm_wait,
    "kill": _pm_kill,
    "write": _pm_write,
    "submit": _pm_submit,
    "close": _pm_close,
    "handoff": _pm_handoff,
}


def process_manage_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Manage background processes via ``ctx.process_registry``."""
    reg = _get_process_registry(ctx)
    if reg is None or ctx is None:
        return tool_error(
            "No process_registry is configured on ToolExecutionContext."
        )

    action = str(args.get("action") or "").strip().lower()
    handler = _PROCESS_ACTIONS.get(action)
    if handler is None:
        valid = ", ".join(sorted(_PROCESS_ACTIONS))
        return tool_error(f"Unknown process_manage action '{action}'. Valid: {valid}.")

    try:
        result = handler(reg, args, ctx)
    except Exception as exc:
        return tool_error(f"process_manage({action}) failed: {exc}")
    return json.dumps(result, ensure_ascii=False)


def _terminal_deadline_floor(args: dict[str, Any]) -> Optional[float]:
    if args.get("background"):
        return None
    raw = args.get("timeout")
    if raw is None:
        return DEFAULT_TERMINAL_TIMEOUT + 15.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return min(max(val, 1.0), MAX_TERMINAL_TIMEOUT) + 15.0


def register_terminal_tools(registry: ToolRegistry) -> None:
    """Register ``terminal`` and ``process_manage`` into *registry*."""
    registry.register(
        name="terminal",
        toolset="terminal",
        schema=TERMINAL_SCHEMA,
        handler=terminal_tool,
        check_fn=check_terminal_requirements,
        description="Run shell commands in foreground or background",
        deadline_floor=_terminal_deadline_floor,
        is_builtin=True,
        deferrable=False,
    )
    registry.register(
        name="process_manage",
        toolset="terminal",
        schema=PROCESS_MANAGE_SCHEMA,
        handler=process_manage_tool,
        check_fn=check_process_requirements,
        description="Manage background terminal processes",
        is_builtin=True,
        deferrable=False,
    )


__all__ = [
    "DEFAULT_TERMINAL_TIMEOUT",
    "MAX_TERMINAL_TIMEOUT",
    "PROCESS_MANAGE_SCHEMA",
    "TERMINAL_SCHEMA",
    "check_process_requirements",
    "check_terminal_requirements",
    "process_manage_tool",
    "register_terminal_tools",
    "terminal_tool",
]
