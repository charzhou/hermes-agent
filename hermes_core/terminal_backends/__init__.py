"""Enterprise terminal execution backends and per-instance process registry for ``hermes-core``.

Modules:
- ``base``: :class:`TerminalBackend` ABC, :class:`CommandResult`,
  :class:`BackgroundProcessHandle`, bounded 40/60 output capture, and POSIX
  selector stream draining.
- ``local``: :class:`LocalTerminalBackend` with strict explicit-env isolation
  and PID-reuse-guarded POSIX/Windows process-group teardown.
- ``process_registry``: Thread-safe, per-instance :class:`ProcessRegistry` with
  parent-first process-tree termination and subagent ownership handoff.
- ``pty_utils``: :class:`PtyQueryResponder`, :class:`PtyLineTracker`, and
  ECMA-48 :func:`strip_ansi`.
- ``factory``: :class:`TerminalBackendFactory` (pluggable custom backend
  registration) and :func:`create_terminal_backend`.
"""

from __future__ import annotations

from hermes_core.terminal_backends.base import (
    SHELL_ENV_NAME_RE,
    BackgroundProcessHandle,
    BoundedOutputCollector,
    CommandResult,
    FdWaiter,
    ForegroundTracker,
    ProcessHandle,
    TerminalBackend,
    drain_process_streams,
    head_tail_split,
    normalize_env_dict,
    open_fd_waiter,
    pipe_stdin,
    popen_bash,
    prepend_exports,
    rewrite_compound_background,
    sanitize_task_id_for_path,
    truncate_head_tail,
    truncation_notice,
)
from hermes_core.terminal_backends.factory import (
    BUILTIN_BACKENDS,
    BackendBuilder,
    TerminalBackendFactory,
    create_terminal_backend,
)
from hermes_core.terminal_backends.local import (
    SENSITIVE_ENV_NAMES,
    LocalTerminalBackend,
    build_minimal_env,
    find_bash,
    find_shell,
    get_process_start_time,
    is_sensitive_env_name,
    pid_exists,
    resolve_safe_cwd,
    scrub_sensitive_env,
)
from hermes_core.terminal_backends.process_registry import (
    ProcessRegistry,
    ProcessSession,
    terminate_host_pid,
)
from hermes_core.terminal_backends.pty_utils import (
    PtyLineTracker,
    PtyQueryResponder,
    pty_backend_available,
    strip_ansi,
)

__all__ = [
    "BUILTIN_BACKENDS",
    "BackendBuilder",
    "BackgroundProcessHandle",
    "BoundedOutputCollector",
    "CommandResult",
    "FdWaiter",
    "ForegroundTracker",
    "LocalTerminalBackend",
    "ProcessHandle",
    "ProcessRegistry",
    "ProcessSession",
    "PtyLineTracker",
    "PtyQueryResponder",
    "SENSITIVE_ENV_NAMES",
    "SHELL_ENV_NAME_RE",
    "TerminalBackend",
    "TerminalBackendFactory",
    "build_minimal_env",
    "create_terminal_backend",
    "drain_process_streams",
    "find_bash",
    "find_shell",
    "get_process_start_time",
    "head_tail_split",
    "is_sensitive_env_name",
    "normalize_env_dict",
    "open_fd_waiter",
    "pid_exists",
    "pipe_stdin",
    "popen_bash",
    "prepend_exports",
    "pty_backend_available",
    "resolve_safe_cwd",
    "rewrite_compound_background",
    "sanitize_task_id_for_path",
    "scrub_sensitive_env",
    "strip_ansi",
    "terminate_host_pid",
    "truncate_head_tail",
    "truncation_notice",
]
