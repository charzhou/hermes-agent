"""Thread-safe, per-instance background process registry with parent-first tree termination.

Harvested from Hermes's ``process_registry.py`` and companion mixins
(``process_registry_termination.py``, ``process_registry_wait.py``,
``process_registry_env_log.py``, ``process_registry_env_scope.py``), refactored
for ``hermes-core``:

- STRICTLY PER-INSTANCE: no module-level singleton registry. Every agent or
  tenant owns its own isolated :class:`ProcessRegistry`.
- Preserves Hermes's parent-first process-tree termination (``psutil`` recursive
  descendant snapshot -> SIGTERM parent -> grace wait -> SIGTERM survivors ->
  grace wait -> re-snapshot -> SIGKILL survivors), PID-reuse start-time guard,
  and post-kill survivor verification.
- Rolling ring-buffered output capture with POSIX selector wait (no ``FD_SETSIZE``
  1024 crash) and orphaned-pipe exit reconciliation.
- Subagent process ownership transfer (:meth:`handoff` / :meth:`transfer_ownership`).
- Zero implicit environment or user-home config reads/writes.
"""

from __future__ import annotations

import codecs
import logging
import os
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from hermes_core.runtime.context import spawn_context_thread
from hermes_core.runtime.subprocess_compat import IS_WINDOWS, windows_hide_flags
from hermes_core.terminal_backends.base import (
    is_token_interrupted,
    open_fd_waiter,
    prepend_exports,
    rewrite_compound_background,
)
from hermes_core.terminal_backends.local import (
    build_minimal_env,
    find_shell,
    get_process_start_time,
    pid_exists,
    resolve_safe_cwd,
    start_time_fingerprints_match,
)
from hermes_core.terminal_backends.pty_utils import (
    PtyLineTracker,
    PtyQueryResponder,
    pty_backend_available,
    strip_ansi,
)

logger = logging.getLogger(__name__)

__all__ = [
    "COMPLETION_OUTPUT_CHARS",
    "DEFAULT_DAEMON_TERM_GRACE_SECONDS",
    "DEFAULT_WAIT_TIMEOUT_SECONDS",
    "FINISHED_TTL_SECONDS",
    "LogDelta",
    "MAX_OUTPUT_CHARS",
    "MAX_PROCESSES",
    "ProcessRegistry",
    "ProcessSession",
    "log_delta_command",
    "parse_log_delta_reply",
    "terminate_host_pid",
]

MAX_OUTPUT_CHARS = 200_000
COMPLETION_OUTPUT_CHARS = 2_000
FINISHED_TTL_SECONDS = 1_800
MAX_PROCESSES = 64
DEFAULT_DAEMON_TERM_GRACE_SECONDS = 5.0
DEFAULT_WAIT_TIMEOUT_SECONDS = 180.0

_FINAL_DRAIN_MAX_CHARS = 1 << 20
_READER_FINAL_DRAIN_WAIT_SECONDS = 1.0
_KILL_SETTLE_SECONDS = 1.0
_MIN_PREFIX_CHARS = 4

_SHELL_NOISE_SUBSTRINGS = (
    "no job control in this shell",
    "cannot set terminal process group",
    "tcsetattr: Inappropriate ioctl for device",
)

_LOG_DELTA_HEADER_RE = re.compile(r"([0-9]{1,20}) ([0-9]{1,20}) (?:(run)|exit:([0-9]{0,9}))")


def _not_found(session_id: str) -> dict[str, Any]:
    return {"status": "not_found", "error": f"No process with ID {session_id}"}


# ── Incremental sandbox log protocol (harvested from process_registry_env_log.py) ─


class LogDelta(NamedTuple):
    size: int
    offset: int
    exit_code: int | None
    delta: str


def log_delta_command(
    quoted_log_path: str,
    offset: int,
    quoted_pid_path: str,
    quoted_exit_path: str,
) -> str:
    """Shell command reading only new log bytes since *offset* plus process status in one exec."""
    return (
        f'if kill -0 "$(cat {quoted_pid_path} 2>/dev/null)" 2>/dev/null; then T=run; '
        f"else T=\"exit:$(cat {quoted_exit_path} 2>/dev/null | tr -dc '0-9')\"; fi; "
        f"O={offset}; "
        f"S=$({{ wc -c < {quoted_log_path}; }} 2>/dev/null | tr -dc '0-9'); "
        f"S=${{S:-0}}; "
        f'if [ "$S" -lt "$O" ]; then O=0; fi; '
        f'case "$T" in exit:*) ;; *) '
        f'N=0; P=$S; while [ "$P" -gt "$O" ] && [ "$N" -lt 3 ]; do '
        f"B=$(tail -c +$P {quoted_log_path} 2>/dev/null | head -c 1 | od -An -to1 | tr -dc '0-9'); "
        f'case "$B" in 2[0-7][0-7]) P=$((P-1)); N=$((N+1));; *) break;; esac; done; '
        f'if [ "$N" -gt 0 ] || [ "$P" -eq "$S" ]; then '
        f"B=$(tail -c +$P {quoted_log_path} 2>/dev/null | head -c 1 | od -An -to1 | tr -dc '0-9'); "
        f'case "$B" in 3[0-3][0-7]) L=2;; 3[4-5][0-7]) L=3;; 3[6-7][0-7]) L=4;; *) L=1;; esac; '
        f'if [ "$L" -gt $((N+1)) ]; then S=$((P-1)); fi; fi; '
        f"esac; "
        f'echo "$S $O $T"; '
        f'if [ "$S" -gt "$O" ]; then '
        f"tail -c +$((O+1)) {quoted_log_path} 2>/dev/null | head -c $((S-O)); fi"
    )


def parse_log_delta_reply(raw: str) -> LogDelta | None:
    header, _, delta = raw.partition("\n")
    match = _LOG_DELTA_HEADER_RE.fullmatch(header.strip())
    if match is None:
        return None
    size, offset, running, code = match.groups()
    exit_code = None if running else (int(code) if code else -1)
    return LogDelta(int(size), int(offset), exit_code, delta)


def _fallback_exit_code(env: Any, quoted_pid_path: str, quoted_exit_path: str) -> int | None:
    check = env.execute(
        f'kill -0 "$(cat {quoted_pid_path} 2>/dev/null)" 2>/dev/null; echo $?',
        cwd="/",
        timeout=5.0,
        bounded_capture=False,
    )
    check_output = (getattr(check, "output", None) or "").strip()
    if not check_output or check_output.splitlines()[-1].strip() == "0":
        return None
    exit_res = env.execute(
        f"cat {quoted_exit_path} 2>/dev/null",
        cwd="/",
        timeout=5.0,
        bounded_capture=False,
    )
    exit_str = (getattr(exit_res, "output", None) or "").strip()
    try:
        return int(exit_str.splitlines()[-1].strip())
    except (ValueError, IndexError):
        return -1


# ── Parent-first process-tree termination (harvested from process_registry_termination.py) ─


def _proc_alive(proc: Any) -> bool:
    """Return True if a ``psutil.Process`` is running and not a zombie."""
    try:
        import psutil  # type: ignore[import-untyped]

        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def _host_pid_is_ours(pid: int | None, expected_start: int | None) -> bool:
    if not pid or not pid_exists(pid):
        return False
    if expected_start is None:
        return True
    current = get_process_start_time(pid)
    if current is None:
        return True
    try:
        return start_time_fingerprints_match(expected_start, current)
    except (TypeError, ValueError):
        return True


def terminate_host_pid(
    pid: int,
    *,
    expected_start: int | None = None,
    grace_seconds: float = DEFAULT_DAEMON_TERM_GRACE_SECONDS,
) -> None:
    """Parent-first termination of *pid* and its recursive descendants.

    1. Re-validates *expected_start* so a recycled PID is never signalled.
    2. Snapshots descendants BEFORE signalling (once a parent exits, orphans reparent).
    3. Sends SIGTERM to the parent ALONE and waits up to *grace_seconds* so self-managing
       parents (Chromium, Electron, supervisors, servers) can perform orderly shutdown.
    4. Sends SIGTERM to any surviving snapshotted descendants.
    5. Waits up to *grace_seconds* across parent + surviving descendants, re-snapshots any
       late-spawned children of a still-alive parent, and escalates survivors to SIGKILL.
    """
    if expected_start is not None and not _host_pid_is_ours(pid, expected_start):
        logger.warning(
            "Refusing to terminate host pid %d: start-time mismatch (PID recycled).",
            pid,
        )
        return

    def _sigterm_quietly() -> None:
        with suppress(OSError, ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)

    if IS_WINDOWS:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                creationflags=windows_hide_flags(),
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            _sigterm_quietly()
        return

    grace = max(0.0, float(grace_seconds))
    try:
        import psutil  # type: ignore[import-untyped]
    except ImportError:
        _terminate_host_pid_stdlib(pid, grace_seconds=grace)
        return

    gone = (psutil.NoSuchProcess, psutil.AccessDenied, OSError)
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    except (OSError, PermissionError):
        _sigterm_quietly()
        return

    # Snapshot descendants BEFORE signalling the parent.
    try:
        descendants = parent.children(recursive=True)
    except gone:
        descendants = []

    # Step 1: SIGTERM parent alone.
    with suppress(gone):
        parent.terminate()

    def _wait_for_exit(targets: Sequence[Any]) -> None:
        if grace <= 0:
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(_proc_alive(p) for p in targets):
            time.sleep(0.05)

    # Step 2: Allow parent its grace window before touching descendants.
    _wait_for_exit([parent])

    # Step 3: SIGTERM only descendants that survived the parent's shutdown.
    remaining = descendants if grace <= 0 else [proc for proc in descendants if _proc_alive(proc)]
    for proc in remaining:
        with suppress(gone):
            proc.terminate()

    if grace <= 0:
        return

    # Step 4: Wait for parent + remaining descendants, then re-snapshot and SIGKILL survivors.
    targets = [parent, *remaining]
    _wait_for_exit(targets)
    with suppress(gone):
        if _proc_alive(parent):
            known = {proc.pid for proc in targets}
            targets.extend(p for p in parent.children(recursive=True) if p.pid not in known)
    for proc in targets:
        with suppress(gone):
            if _proc_alive(proc):
                proc.kill()
                logger.info(
                    "Escalated to SIGKILL for pid %d (ignored SIGTERM within %.1fs grace)",
                    proc.pid,
                    grace,
                )


def _terminate_host_pid_stdlib(pid: int, *, grace_seconds: float) -> None:
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = None
    with suppress(OSError):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline and pid_exists(pid):
        time.sleep(0.05)
    if pgid is not None and pgid != os.getpgrp():
        with suppress(OSError):
            os.killpg(pgid, signal.SIGTERM)
        if grace_seconds > 0:
            group_deadline = time.monotonic() + min(grace_seconds, 1.0)
            while time.monotonic() < group_deadline and pid_exists(pid):
                time.sleep(0.05)
        with suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)
    with suppress(OSError):
        os.kill(pid, signal.SIGKILL)


def _live_descendants(pid: int) -> list[int]:
    try:
        import psutil  # type: ignore[import-untyped]

        children = psutil.Process(pid).children(recursive=True)
    except Exception:
        return []
    return [c.pid for c in children if _proc_alive(c)]


# ── ProcessSession dataclass ─────────────────────────────────────────────────


@dataclass
class ProcessSession:
    """Tracked background process with rolling ring output buffer and lifecycle state."""

    id: str
    command: str
    task_id: str = ""
    owner_task_id: str = ""
    session_key: str = ""
    pid: int | None = None
    process: subprocess.Popen[Any] | None = None
    env_ref: Any = None
    cwd: str | None = None
    started_at: float = 0.0
    host_start_time: int | None = None
    exited: bool = False
    exited_at: float = 0.0
    exit_code: int | None = None
    completion_reason: str = "exited"
    termination_source: str = ""
    output_buffer: str = ""
    max_output_chars: int = MAX_OUTPUT_CHARS
    pid_scope: str = "host"  # "host" | "sandbox"
    handoff_note: str = ""
    persist_on_release: bool = False
    pty_fallback: str = ""

    _completion_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _finish_claimed: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _reader_thread: threading.Thread | None = field(default=None, repr=False)
    _reader_finish_requested: threading.Event = field(default_factory=threading.Event, repr=False)
    _reader_selectable: bool = field(default=False, repr=False)
    _pty: Any = field(default=None, repr=False)
    _pty_tracker: PtyLineTracker = field(default_factory=PtyLineTracker, repr=False)

    def __post_init__(self) -> None:
        if not self.owner_task_id:
            self.owner_task_id = self.task_id

    def append_output(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._append_locked(text)

    def append_output_if_running(self, text: str) -> bool:
        with self._lock:
            if self.exited:
                return False
            self._append_locked(text)
        return True

    def _append_locked(self, text: str) -> None:
        if not text:
            return
        self.output_buffer += text
        if len(self.output_buffer) > self.max_output_chars:
            self.output_buffer = self.output_buffer[-self.max_output_chars :]

    def mark_exited(self, exit_code: int | None, reason: str = "exited", source: str = "") -> bool:
        """Record an exit unless already recorded (caller must hold ``self._lock``)."""
        if self.exited:
            return False
        self.exited = True
        self.exit_code = exit_code
        self.completion_reason = reason
        self.termination_source = source or self.termination_source
        return True


def _output_tail(session: ProcessSession, limit: int) -> str:
    return strip_ansi(session.output_buffer[-limit:])


def _completion_output(session: ProcessSession) -> dict[str, Any]:
    cut = len(session.output_buffer) - COMPLETION_OUTPUT_CHARS
    return {
        "output": _output_tail(session, COMPLETION_OUTPUT_CHARS),
        **({"output_cut": cut} if cut > 0 else {}),
    }


def _already_exited_error(session: ProcessSession) -> str:
    if session.process is None or session.process.stdin is not None:
        return "Process has already finished"
    if session.pty_fallback:
        return (
            f"Process has already finished. It ran without stdin "
            f"(pty=true was requested but {session.pty_fallback})."
        )
    return "Process has already finished. It was started without stdin."


def _stdin_unavailable_error(session: ProcessSession) -> str:
    if session.process is None:
        return "Process stdin not available: process runs inside a remote sandbox backend."
    if session.pty_fallback:
        return f"This process has no stdin: pty=true was requested but {session.pty_fallback}."
    if not pty_backend_available():
        return "This process has no stdin: no PTY library (ptyprocess/pywinpty) is installed."
    return "This process was started without stdin. Relaunch with use_pty=True to send input."


# ── Per-instance ProcessRegistry ─────────────────────────────────────────────


class ProcessRegistry:
    """Thread-safe, per-instance registry for background processes.

    Each agent instance / session creates its own :class:`ProcessRegistry` —
    zero process-global mutable state.
    """

    _LIFECYCLE_KILL_SOURCES: frozenset[str] = frozenset({
        "kill_all",
        "turn_timeout",
        "agent_close",
    })

    def __init__(
        self,
        *,
        daemon_term_grace_seconds: float = DEFAULT_DAEMON_TERM_GRACE_SECONDS,
        max_output_chars: int = MAX_OUTPUT_CHARS,
        max_processes: int = MAX_PROCESSES,
        default_wait_timeout: float = DEFAULT_WAIT_TIMEOUT_SECONDS,
        finished_ttl_seconds: float = FINISHED_TTL_SECONDS,
        on_output: Callable[[ProcessSession, str], None] | None = None,
        redactor: Callable[[str], str] | None = None,
    ) -> None:
        self.daemon_term_grace_seconds = max(0.0, float(daemon_term_grace_seconds))
        self.max_output_chars = max(1, int(max_output_chars))
        self.max_processes = max(1, int(max_processes))
        self.default_wait_timeout = max(1.0, float(default_wait_timeout))
        self.finished_ttl_seconds = max(0.0, float(finished_ttl_seconds))
        self.on_output = on_output
        self._redactor = redactor

        self._running: dict[str, ProcessSession] = {}
        self._finished: dict[str, ProcessSession] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> ProcessRegistry:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.cleanup()

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _redact(self, text: str) -> str:
        if self._redactor is None or not text:
            return text
        try:
            return self._redactor(text)
        except Exception:
            return text

    @staticmethod
    def _clean_shell_noise(text: str) -> str:
        lines = text.split("\n")
        while lines and any(noise in lines[0] for noise in _SHELL_NOISE_SUBSTRINGS):
            lines.pop(0)
        return "\n".join(lines)

    def _new_session(
        self,
        command: str,
        *,
        task_id: str,
        owner_task_id: str,
        session_key: str,
        cwd: str | None,
        **extra: Any,
    ) -> ProcessSession:
        return ProcessSession(
            id=f"proc_{uuid.uuid4().hex[:12]}",
            command=command,
            task_id=task_id,
            owner_task_id=owner_task_id or task_id,
            session_key=session_key,
            cwd=cwd,
            started_at=time.time(),
            max_output_chars=self.max_output_chars,
            **extra,
        )

    def _track_started(
        self,
        session: ProcessSession,
        reader_target: Callable[..., Any],
        reader_name: str,
        extra_args: tuple[Any, ...] = (),
    ) -> None:
        reader = spawn_context_thread(
            reader_target,
            name=reader_name,
            daemon=True,
            args=(session, *extra_args),
        )
        session._reader_thread = reader
        with self._lock:
            pruned = self._prune_if_needed()
            reader.start()
            self._running[session.id] = session
        for old in pruned:
            self._release_finished_handles(old)

    # ── Spawning (local pipe / local PTY / remote env) ───────────────────────

    def _spawn_local_pty(
        self,
        session: ProcessSession,
        safe_command: str,
        env_vars: Mapping[str, str] | None,
        *,
        allow_host_home: bool = False,
    ) -> ProcessSession:
        if IS_WINDOWS:
            from winpty import PtyProcess as _PtyProcessCls  # type: ignore[import-not-found]
        else:
            from ptyprocess import PtyProcess as _PtyProcessCls  # type: ignore[import-not-found]

        shell = find_shell()
        pty_argv = [shell, "-c", safe_command]
        pty_env = build_minimal_env(
            env_vars,
            cwd=session.cwd,
            pty=True,
            allow_host_home=allow_host_home,
        )
        pty_env["PYTHONUNBUFFERED"] = "1"
        pty_proc = _PtyProcessCls.spawn(pty_argv, cwd=session.cwd, env=pty_env, dimensions=(30, 120))
        session.pid = pty_proc.pid
        session.host_start_time = get_process_start_time(session.pid)
        session._pty = pty_proc
        self._track_started(session, self._pty_reader_loop, f"proc-pty-reader-{session.id}")
        return session

    def spawn_local(
        self,
        command: str,
        *,
        cwd: str | None = None,
        task_id: str = "",
        session_key: str = "",
        env_vars: Mapping[str, str] | None = None,
        use_pty: bool = False,
        owner_task_id: str = "",
        persist_on_release: bool = False,
        allow_host_home: bool = False,
    ) -> ProcessSession:
        """Spawn a local background process with strict minimal+explicit env isolation."""
        safe_command = rewrite_compound_background(command)
        base_cwd = cwd
        if not base_cwd:
            try:
                base_cwd = os.getcwd()
            except OSError:
                base_cwd = tempfile.gettempdir()
        resolved_cwd = resolve_safe_cwd(base_cwd)

        session = self._new_session(
            command,
            task_id=task_id,
            owner_task_id=owner_task_id,
            session_key=session_key,
            cwd=resolved_cwd,
            persist_on_release=persist_on_release,
        )

        if use_pty:
            try:
                return self._spawn_local_pty(
                    session,
                    safe_command,
                    env_vars,
                    allow_host_home=allow_host_home,
                )
            except ImportError:
                session.pty_fallback = "the PTY library (ptyprocess/pywinpty) is not installed"
                logger.debug("PTY library not installed; falling back to pipe mode")
            except Exception as exc:
                session.pty_fallback = f"the PTY spawn failed ({exc})"
                logger.warning("PTY spawn failed (%s); falling back to pipe mode", exc)

        shell = find_shell()
        spawn_argv = [shell, "-c", safe_command]
        spawn_env = build_minimal_env(
            env_vars,
            cwd=session.cwd,
            pty=False,
            allow_host_home=allow_host_home,
        )
        spawn_env["PYTHONUNBUFFERED"] = "1"

        popen_kwargs: dict[str, Any] = {
            "text": True,
            "cwd": session.cwd,
            "env": spawn_env,
            "encoding": "utf-8",
            "errors": "replace",
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "creationflags": windows_hide_flags(),
        }
        if not IS_WINDOWS:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(spawn_argv, **popen_kwargs)
        session.process = proc
        session.pid = proc.pid
        session.host_start_time = get_process_start_time(session.pid)
        try:
            self._track_started(session, self._reader_loop, f"proc-reader-{session.id}")
        except Exception:
            with suppress(Exception):
                terminate_host_pid(
                    proc.pid,
                    expected_start=session.host_start_time,
                    grace_seconds=self.daemon_term_grace_seconds,
                )
            with suppress(Exception):
                proc.wait(timeout=5)
            for stream in (proc.stdout, proc.stderr, proc.stdin):
                if stream is not None:
                    with suppress(OSError, ValueError):
                        stream.close()
            raise
        return session

    def adopt_local(
        self,
        proc: subprocess.Popen[Any],
        *,
        command: str,
        cwd: str | None = None,
        task_id: str = "",
        session_key: str = "",
        owner_task_id: str = "",
        output_so_far: str = "",
    ) -> ProcessSession:
        """Adopt a still-running foreground ``Popen`` as a tracked background session."""
        session = self._new_session(
            command,
            task_id=task_id,
            owner_task_id=owner_task_id,
            session_key=session_key,
            cwd=cwd,
        )
        session.process = proc
        session.pid = proc.pid
        session.host_start_time = get_process_start_time(session.pid)
        if output_so_far:
            session.append_output(output_so_far)
        self._track_started(session, self._reader_loop, f"proc-reader-{session.id}")
        return session

    @staticmethod
    def _env_temp_dir(env: Any) -> str:
        get_temp_dir = getattr(env, "get_temp_dir", None)
        if callable(get_temp_dir):
            with suppress(Exception):
                temp_dir = get_temp_dir()
                if isinstance(temp_dir, str) and temp_dir.startswith("/"):
                    return temp_dir.rstrip("/") or "/"
        return "/tmp"

    def spawn_via_env(
        self,
        env: Any,
        command: str,
        *,
        cwd: str | None = None,
        task_id: str = "",
        session_key: str = "",
        timeout: float = 10.0,
        owner_task_id: str = "",
        env_vars: Mapping[str, str] | None = None,
        persist_on_release: bool = False,
        allow_cwd_fallback: bool = False,
    ) -> ProcessSession:
        """Spawn a background process inside a non-local sandbox backend."""
        session = self._new_session(
            command,
            task_id=task_id,
            owner_task_id=owner_task_id,
            session_key=session_key,
            cwd=cwd,
            env_ref=env,
            pid_scope="sandbox",
            persist_on_release=persist_on_release,
        )
        temp_dir = self._env_temp_dir(env)
        log_path, pid_path, exit_path = (
            f"{temp_dir}/hermes_bg_{session.id}.{ext}" for ext in ("log", "pid", "exit")
        )
        inner_cmd = prepend_exports(command, env_vars) if env_vars else command
        q = shlex.quote
        bg_command = (
            f"mkdir -p {q(temp_dir)} && {{ set -m; "
            f"( nohup bash -c {q(inner_cmd)} > {q(log_path)} 2>&1; "
            f'rc=$?; printf \'%s\\n\' "$rc" > {q(exit_path)} ) </dev/null >/dev/null 2>&1 & '
            f"echo $! > {q(pid_path)} && cat {q(pid_path)}; }}"
        )
        result = env.execute(
            bg_command,
            cwd=cwd,
            timeout=timeout,
            bounded_capture=False,
            rewrite_compound_background=False,
            allow_cwd_fallback=allow_cwd_fallback,
        )
        output = (getattr(result, "output", None) or "").strip()
        session.pid = next(
            (int(ln) for ln in map(str.strip, output.splitlines()) if ln.isdigit()),
            None,
        )
        if session.pid is None:
            rc = getattr(result, "exit_code", None)
            raise RuntimeError(
                f"Background launch wrapper exited {rc} without a PID: {output or '(no output)'}"
            )
        self._track_started(
            session,
            self._env_poller_loop,
            f"proc-poller-{session.id}",
            (env, log_path, pid_path, exit_path),
        )
        return session

    # ── Reader & poller loops ────────────────────────────────────────────────

    def _reader_loop(self, session: ProcessSession) -> None:
        head_noise = True
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def _append_chunk(chunk: str) -> None:
            nonlocal head_noise
            if head_noise:
                chunk = self._clean_shell_noise(chunk)
                head_noise = not chunk.strip()
            self._ingest_output(session, chunk)

        waiter = None
        try:
            proc = session.process
            if proc is None or proc.stdout is None:
                return
            stdout = proc.stdout
            raw_read = getattr(getattr(stdout, "buffer", None), "read1", None)

            def _read_once() -> str | None:
                if raw_read is None:
                    return stdout.read(4096) or None
                raw = raw_read(4096)
                return decoder.decode(raw) if raw else None

            fd: int | None = None
            if raw_read is not None and not IS_WINDOWS:
                with suppress(Exception):
                    candidate = stdout.fileno()
                    if isinstance(candidate, int) and candidate >= 0:
                        fd = candidate
            waiter = open_fd_waiter(fd) if fd is not None else None
            session._reader_selectable = waiter is not None

            idle_after_exit = 0
            drained_after_request = 0
            while True:
                if waiter is not None:
                    wait_s = 0.0 if session._reader_finish_requested.is_set() else 0.2
                    ready = waiter.wait(wait_s)
                    if not ready:
                        if session._reader_finish_requested.is_set():
                            break
                        if proc.poll() is not None:
                            idle_after_exit += 1
                        if idle_after_exit >= 3:
                            break
                        continue
                chunk = _read_once()
                if chunk is None:
                    break
                if chunk:
                    _append_chunk(chunk)
                if session._reader_finish_requested.is_set():
                    drained_after_request += len(chunk)
                    if drained_after_request >= _FINAL_DRAIN_MAX_CHARS:
                        break
                idle_after_exit = 0
        except Exception as exc:
            logger.debug("Process stdout reader ended for %s: %s", session.id, exc)
        finally:
            if waiter is not None:
                with suppress(Exception):
                    waiter.close()
            try:
                if session.process is not None:
                    self._finish_reader(
                        session,
                        decoder,
                        _append_chunk,
                        "Process",
                        session.process.wait,
                        lambda: session.process.returncode if session.process else -1,
                    )
            finally:
                # Close stdout/stderr on the reader thread itself after waiter.close().
                self._release_finished_handles(session, join_reader=False)

    def _pty_reader_loop(self, session: ProcessSession) -> None:
        pty = session._pty
        if pty is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        responder = None if IS_WINDOWS else PtyQueryResponder(rows=30, cols=120)

        def _ingest(text: str) -> None:
            self._ingest_output(session, text, unless_exited=True)

        try:
            while pty.isalive():
                try:
                    chunk = pty.read(4096)
                    if chunk:
                        if responder is not None and isinstance(chunk, bytes):
                            chunk, replies = responder.process(chunk)
                            if replies:
                                with suppress(Exception):
                                    session._pty_tracker.write(pty, replies)
                        text = chunk if isinstance(chunk, str) else decoder.decode(chunk)
                        if text:
                            _ingest(text)
                except Exception:
                    break
        except Exception as exc:
            logger.debug("PTY reader ended for %s: %s", session.id, exc)
        finally:
            if responder is not None:
                with suppress(Exception):
                    tail = decoder.decode(responder.flush())
                    if tail:
                        _ingest(tail)
            try:
                self._finish_reader(
                    session,
                    decoder,
                    _ingest,
                    "PTY",
                    pty.wait,
                    lambda: getattr(pty, "exitstatus", -1),
                )
            finally:
                self._release_finished_handles(session, join_reader=False)

    def _env_poller_loop(
        self,
        session: ProcessSession,
        env: Any,
        log_path: str,
        pid_path: str,
        exit_path: str,
    ) -> None:
        q = shlex.quote
        prev_output_bytes = 0
        while not session.exited:
            time.sleep(2.0)
            if session.exited:
                return
            try:
                res = env.execute(
                    log_delta_command(q(log_path), prev_output_bytes, q(pid_path), q(exit_path)),
                    cwd="/",
                    timeout=10.0,
                    bounded_capture=False,
                    rewrite_compound_background=False,
                )
                raw_out = getattr(res, "output", None) or ""
                reply = parse_log_delta_reply(raw_out)
                delta = reply.delta if reply else ""
                if reply is not None:
                    if reply.offset < prev_output_bytes:
                        with session._lock:
                            if session.exited:
                                return
                            session.output_buffer = ""
                    prev_output_bytes = reply.size
                if delta:
                    self._ingest_output(session, delta, unless_exited=True)
                exit_code = (
                    reply.exit_code
                    if reply is not None
                    else _fallback_exit_code(env, q(pid_path), q(exit_path))
                )
                if exit_code is not None:
                    self._finish_exited(session, exit_code)
                    return
            except Exception:
                self._finish_exited(session, -1, reason="lost", source="backend_lost")
                return

    def _finish_reader(
        self,
        session: ProcessSession,
        decoder: codecs.IncrementalDecoder,
        append: Callable[[str], None],
        label: str,
        wait_fn: Callable[[], Any],
        exit_code_fn: Callable[[], int | None],
    ) -> None:
        with suppress(Exception):
            tail = decoder.decode(b"", final=True)
            if tail:
                append(tail)
        try:
            wait_fn()
        except Exception as exc:
            if exit_code_fn() is None:
                logger.warning("%s wait failed for %s; leaving tracked: %s", label, session.id, exc)
                return
        self._finish_exited(session, exit_code_fn())

    def _ingest_output(self, session: ProcessSession, text: str, *, unless_exited: bool = False) -> None:
        if not text:
            return
        if unless_exited:
            if not session.append_output_if_running(text):
                return
        else:
            session.append_output(text)
        sink = self.on_output
        if sink is not None:
            with suppress(Exception):
                sink(session, text)

    # ── Completion lifecycle ─────────────────────────────────────────────────

    def _finish_exited(
        self,
        session: ProcessSession,
        exit_code: int | None,
        reason: str = "exited",
        source: str = "",
    ) -> bool:
        with session._lock:
            recorded = session.mark_exited(exit_code, reason, source)
        self._move_to_finished(session)
        return recorded

    def _move_to_finished(self, session: ProcessSession) -> bool:
        with self._lock:
            was_running = session.id in self._running
            if was_running:
                session._finish_claimed = True
                session.exited_at = time.time()
                self._running.pop(session.id)
            self._finished[session.id] = session
        try:
            self._release_finished_handles(session)
        finally:
            if was_running or not session._finish_claimed:
                session._completion_event.set()
        return was_running

    def _release_finished_handles(
        self,
        session: ProcessSession,
        *,
        join_reader: bool = True,
    ) -> None:
        reader = session._reader_thread
        is_foreign_reader = (
            reader is not None
            and reader.is_alive()
            and reader is not threading.current_thread()
        )
        if is_foreign_reader:
            session._reader_finish_requested.set()
            if join_reader:
                reader.join(timeout=_READER_FINAL_DRAIN_WAIT_SECONDS)
            is_foreign_reader = reader.is_alive()

        proc = session.process
        if proc is not None:
            for stream in (proc.stdout, proc.stderr, proc.stdin):
                if stream is not None and not (is_foreign_reader and stream is not proc.stdin):
                    with suppress(OSError, ValueError):
                        stream.close()
        if session._pty is not None:
            if not IS_WINDOWS and is_foreign_reader:
                return
            with suppress(Exception):
                session._pty.close()

    # ── Orphaned-pipe reconciliation ─────────────────────────────────────────

    @staticmethod
    def _reader_finalizing(session: ProcessSession) -> bool:
        reader = session._reader_thread
        return (
            session._reader_finish_requested.is_set()
            and not session._completion_event.is_set()
            and reader is not None
            and reader.is_alive()
        )

    def _reconcile_local_exit(self, session: ProcessSession) -> None:
        if session is None or session.exited:
            return
        proc = session.process
        if proc is None:
            return
        try:
            rc = proc.poll()
        except Exception:
            return
        if rc is None:
            return
        reader = session._reader_thread
        if not IS_WINDOWS and session._reader_selectable and reader is not None and reader.is_alive():
            session._reader_finish_requested.set()
            if session._completion_event.wait(_READER_FINAL_DRAIN_WAIT_SECONDS):
                return
            with session._lock:
                session.mark_exited(rc)
            return
        with session._lock:
            session.mark_exited(rc)
        self._move_to_finished(session)

    # ── Query, Poll, Read Log, Wait, Stdin ───────────────────────────────────

    @staticmethod
    def _resolve_allowed_owners(
        caller_task_id: str | None,
        allowed_owner_ids: Collection[str] | None,
    ) -> frozenset[str] | None:
        if caller_task_id is None and allowed_owner_ids is None:
            return None
        allowed: set[str] = set()
        if caller_task_id is not None:
            allowed.add(caller_task_id)
        if allowed_owner_ids is not None:
            allowed.update(str(owner) for owner in allowed_owner_ids)
        return frozenset(allowed)

    def get(
        self,
        session_id: str,
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> ProcessSession | None:
        """Fetch a session by full ID or unique >=4-char suffix prefix, honoring owner scoping."""
        if not isinstance(session_id, str) or not session_id:
            return None
        allowed = self._resolve_allowed_owners(caller_task_id, allowed_owner_ids)
        with self._lock:
            session = self._running.get(session_id) or self._finished.get(session_id)
            if session is not None:
                if allowed is not None and session.owner_task_id not in allowed:
                    return None
                return session
            query = session_id.strip()
            if not query.startswith("proc_"):
                query = f"proc_{query}"
            if len(query) - len("proc_") < _MIN_PREFIX_CHARS:
                return None
            matches = [
                s
                for store in (self._running, self._finished)
                for sid, s in store.items()
                if sid.startswith(query) and (allowed is None or s.owner_task_id in allowed)
            ]
            return matches[0] if len(matches) == 1 else None

    def _status_head(self, session: ProcessSession) -> dict[str, Any]:
        return {
            "session_id": session.id,
            "command": self._redact(session.command),
            "status": "exited" if session.exited else "running",
        }

    def _exit_fields(self, session: ProcessSession) -> dict[str, Any]:
        return {
            "exit_code": session.exit_code,
            "completion_reason": session.completion_reason,
            "termination_source": session.termination_source,
        }

    def _exit_snapshot(self, session: ProcessSession, status: str) -> dict[str, Any]:
        out = _completion_output(session)
        return {
            "status": status,
            "session_id": session.id,
            "command": self._redact(session.command),
            **self._exit_fields(session),
            "output": self._redact(out["output"]),
            **({"output_cut": out["output_cut"]} if "output_cut" in out else {}),
        }

    def poll(
        self,
        session_id: str,
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Return status and recent output tail for *session_id*."""
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        self._reconcile_local_exit(session)
        with session._lock:
            preview = self._redact(_output_tail(session, 1000))
            exited = session.exited
            head = self._status_head(session)
            exit_fields = self._exit_fields(session) if exited else None
        result: dict[str, Any] = {
            **head,
            "pid": session.pid,
            "uptime_seconds": int(time.time() - session.started_at),
            "output_preview": preview,
        }
        if exited and exit_fields is not None:
            result.update(exit_fields)
        return result

    def read_log(
        self,
        session_id: str,
        *,
        offset: int | None = None,
        limit: int = 200,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Read output lines from *session_id* (``offset=None`` returns tail; ``offset=0`` returns head)."""
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        self._reconcile_local_exit(session)
        with session._lock:
            full_output = strip_ansi(session.output_buffer)
            head = self._status_head(session)
        lines = full_output.splitlines()
        total_lines = len(lines)
        if offset is None and limit > 0:
            selected = lines[-limit:]
        else:
            start = max(0, int(offset or 0))
            selected = lines[start : start + max(0, int(limit))]
        return {
            **head,
            "output": self._redact("\n".join(selected)),
            "total_lines": total_lines,
            "showing": f"{len(selected)} lines",
        }

    def wait(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
        interrupt_token: Any = None,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Block until *session_id* exits, *timeout* elapses, or *interrupt_token* triggers."""
        if timeout is not None and timeout <= 0:
            return {"status": "error", "error": f"timeout must be positive (got {timeout})"}
        max_timeout = self.default_wait_timeout
        timeout_note: str | None = None
        effective_timeout = float(timeout) if timeout is not None else max_timeout
        if effective_timeout > max_timeout:
            effective_timeout = max_timeout
            timeout_note = f"Requested wait of {timeout}s was clamped to limit of {max_timeout}s"

        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)

        deadline = time.monotonic() + effective_timeout
        while True:
            self._reconcile_local_exit(session)
            result: dict[str, Any] | None = None
            with session._lock:
                exited_ready = session.exited and not self._reader_finalizing(session)
                if exited_ready:
                    result = self._exit_snapshot(session, "exited")
                elif is_token_interrupted(interrupt_token):
                    tail = self._redact(_output_tail(session, 1000))
                    result = {
                        "status": "interrupted",
                        "session_id": session.id,
                        "command": self._redact(session.command),
                        "output": tail,
                        "process_running": not session.exited,
                        "note": "Wait interrupted",
                    }
            if result is not None:
                if timeout_note:
                    result["timeout_note"] = timeout_note
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            session._completion_event.wait(timeout=min(0.25, remaining))

        with session._lock:
            tail = self._redact(_output_tail(session, 1000))
        result = {
            "status": "timeout",
            "session_id": session.id,
            "command": self._redact(session.command),
            "output": tail,
            "process_running": True,
        }
        base_note = f"Wait window of {effective_timeout}s elapsed — process is still running."
        result["timeout_note"] = f"{timeout_note}. {base_note}" if timeout_note else base_note
        return result

    def _stdin_op(
        self,
        session_id: str,
        pty_op: Callable[[ProcessSession, Any], None],
        pipe_op: Callable[[Any], None],
        ok: dict[str, Any],
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        with session._lock:
            already_exited = session.exited
        if already_exited:
            return {"status": "already_exited", "error": _already_exited_error(session)}
        try:
            if session._pty is not None:
                pty_op(session, session._pty)
            elif session.process is None or session.process.stdin is None:
                return {"status": "error", "error": _stdin_unavailable_error(session)}
            else:
                pipe_op(session.process.stdin)
            return ok
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def write_stdin(
        self,
        session_id: str,
        data: str,
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        def _via_pty(session: ProcessSession, pty: Any) -> None:
            if IS_WINDOWS:
                pty.write(data.decode("utf-8") if isinstance(data, bytes) else str(data))
            else:
                raw = data.encode("utf-8", "surrogateescape") if isinstance(data, str) else data
                session._pty_tracker.write(pty, raw)

        def _via_pipe(stdin: Any) -> None:
            stdin.write(data)
            stdin.flush()

        return self._stdin_op(
            session_id,
            _via_pty,
            _via_pipe,
            {"status": "ok", "bytes_written": len(data)},
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )

    def submit_stdin(
        self,
        session_id: str,
        data: str = "",
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        pty_enter = "\r\n" if IS_WINDOWS else "\r"
        suffix = pty_enter if session._pty is not None else "\n"
        return self.write_stdin(
            session.id,
            data + suffix,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )

    def close_stdin(
        self,
        session_id: str,
        *,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        msg = "EOF sent" if session._pty is not None else "stdin closed"
        return self._stdin_op(
            session.id,
            lambda s, pty: s._pty_tracker.send_eof(pty),
            lambda stdin: stdin.close(),
            {"status": "ok", "message": msg},
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )

    # ── Kill & post-kill survivor verification ───────────────────────────────

    def _probe_survivors(self, session: ProcessSession) -> list[int]:
        survivors: list[int] = []
        proc = session.process
        if proc is not None:
            try:
                root_alive = proc.poll() is None
            except Exception:
                root_alive = True
            if root_alive:
                survivors.append(proc.pid or session.pid or 0)
        pty = session._pty
        if pty is not None:
            try:
                pty_alive = bool(pty.isalive())
            except Exception:
                pty_alive = bool(session.pid and pid_exists(session.pid))
            if pty_alive and session.pid:
                survivors.append(session.pid)
        if session.pid_scope == "host" and session.pid:
            if _host_pid_is_ours(session.pid, session.host_start_time):
                if session.pid not in survivors:
                    survivors.append(session.pid)
                for dpid in _live_descendants(session.pid):
                    if dpid not in survivors:
                        survivors.append(dpid)
        return [pid for pid in survivors if pid]

    def _post_kill_survivors(self, session: ProcessSession) -> list[int]:
        if session.pid_scope != "host":
            return []
        deadline = time.monotonic() + _KILL_SETTLE_SECONDS
        while True:
            survivors = self._probe_survivors(session)
            if not survivors or time.monotonic() >= deadline:
                return survivors
            time.sleep(0.05)

    def _signal_kill(self, session: ProcessSession) -> dict[str, Any] | None:
        if session._pty is not None:
            try:
                if session.pid:
                    terminate_host_pid(
                        session.pid,
                        expected_start=session.host_start_time,
                        grace_seconds=self.daemon_term_grace_seconds,
                    )
                with suppress(Exception):
                    if session._pty.isalive():
                        session._pty.terminate(force=True)
            except Exception:
                if session.pid:
                    with suppress(OSError):
                        os.kill(session.pid, signal.SIGTERM)
        elif session.process is not None:
            terminate_host_pid(
                session.process.pid,
                expected_start=session.host_start_time,
                grace_seconds=self.daemon_term_grace_seconds,
            )
            with suppress(Exception):
                session.process.wait(timeout=0.5)
        elif session.env_ref is not None and session.pid:
            session.env_ref.execute(
                f"kill -- -{session.pid} 2>/dev/null || kill {session.pid} 2>/dev/null",
                cwd="/",
                timeout=5.0,
                bounded_capture=False,
            )
        else:
            return {"status": "error", "error": "Process has no active runtime handle to kill"}
        return None

    def kill_process(
        self,
        session_id: str,
        *,
        source: str = "process.kill",
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Terminate a background process tree (parent-first) and verify no survivors remain."""
        session = self.get(
            session_id,
            caller_task_id=caller_task_id,
            allowed_owner_ids=allowed_owner_ids,
        )
        if session is None:
            return _not_found(session_id)
        self._reconcile_local_exit(session)
        with session._lock:
            already_exited = session.exited
            if already_exited:
                result = self._exit_snapshot(session, "already_exited")
        if already_exited:
            return result

        try:
            early = self._signal_kill(session)
            if early is not None:
                return early

            # Always verify descendants are gone even if the wrapper exited during signalling.
            survivors = self._post_kill_survivors(session)
            if survivors:
                alive_str = ", ".join(map(str, survivors))
                logger.warning(
                    "Kill incomplete for %s: %d process(es) still alive (%s)",
                    session.id,
                    len(survivors),
                    alive_str,
                )
                return {
                    "status": "error",
                    "error": f"Kill incomplete: {len(survivors)} process(es) still alive ({alive_str})",
                    "session_id": session.id,
                    "survivors": survivors,
                    "process_running": True,
                }

            with session._lock:
                signal_race_exited = session.exited
                clean_race_exit = (
                    signal_race_exited
                    and not IS_WINDOWS
                    and session.exit_code is not None
                    and session.exit_code >= 0
                    and session.exit_code not in (137, 143)
                )
                if clean_race_exit:
                    # Preserve clean exit_code / completion_reason recorded before kill landed.
                    race_result = self._exit_snapshot(session, "already_exited")
                else:
                    out_data = _completion_output(session)
                    if not signal_race_exited:
                        session.mark_exited(-15, reason="killed", source=source)
                    else:
                        if session.exit_code is None:
                            session.exit_code = -15
                        session.completion_reason = "killed"
                        session.termination_source = source
                    completion_reason = session.completion_reason
                    termination_source = session.termination_source

            if clean_race_exit:
                self._move_to_finished(session)
                return race_result

            self._move_to_finished(session)
            return {
                "status": "killed",
                "session_id": session.id,
                "completion_reason": completion_reason,
                "termination_source": termination_source,
                "output": self._redact(out_data["output"]),
                **({"output_cut": out_data["output_cut"]} if "output_cut" in out_data else {}),
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    # ── Ownership transfer (subagent handoff), listing, & bulk cleanup ───────

    def transfer_ownership(
        self,
        session_id: str,
        *,
        from_owner: str,
        to_owner: str,
        to_task_id: str = "",
        to_session_key: str = "",
        note: str = "",
    ) -> ProcessSession | None:
        """Atomically transfer a RUNNING process from *from_owner* to *to_owner*."""
        session = self.get(session_id)
        if session is None:
            return None
        with self._lock:
            if session.id not in self._running:
                return None
            with session._lock:
                if session.exited or session.owner_task_id != from_owner:
                    return None
                session.owner_task_id = to_owner
                if to_task_id:
                    session.task_id = to_task_id
                if to_session_key:
                    session.session_key = to_session_key
                session.handoff_note = note
                return session

    handoff = transfer_ownership

    def list_sessions(
        self,
        *,
        task_id: str | None = None,
        session_key: str | None = None,
        caller_task_id: str | None = None,
        allowed_owner_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List running and recently-finished processes owned by this registry."""
        allowed = self._resolve_allowed_owners(caller_task_id, allowed_owner_ids)
        with self._lock:
            sessions = list(self._finished.values()) + list(self._running.values())
        if allowed is not None:
            sessions = [s for s in sessions if s.owner_task_id in allowed]
        if task_id or session_key:
            sessions = [
                s
                for s in sessions
                if (task_id and s.owner_task_id == task_id)
                or (session_key and s.session_key == session_key)
            ]
        result: list[dict[str, Any]] = []
        for s in sessions:
            self._reconcile_local_exit(s)
            with s._lock:
                preview = self._redact(strip_ansi(s.output_buffer[-200:])) if s.output_buffer else ""
            entry: dict[str, Any] = {
                "session_id": s.id,
                "command": self._redact(s.command[:200]),
                "cwd": s.cwd,
                "pid": s.pid,
                "owner_task_id": s.owner_task_id,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(s.started_at)),
                "uptime_seconds": int(time.time() - s.started_at),
                "status": "exited" if s.exited else "running",
                "output_preview": preview,
            }
            if s.persist_on_release:
                entry["persist_on_release"] = True
            if s.handoff_note:
                entry["handoff_note"] = s.handoff_note
            if s.exited:
                entry["exit_code"] = s.exit_code
                entry["exited_at"] = s.exited_at
                entry["completion_reason"] = s.completion_reason
            result.append(entry)
        return result

    def count_running(self) -> int:
        with self._lock:
            return len(self._running)

    def running_owned_by(self, owner_task_id: str) -> list[ProcessSession]:
        with self._lock:
            return [
                s for s in self._running.values() if s.owner_task_id == owner_task_id and not s.exited
            ]

    def kill_all(
        self,
        task_id: str | None = None,
        *,
        exclude_ids: frozenset[str] = frozenset(),
        source: str = "kill_all",
    ) -> int:
        """Kill all running processes (optionally filtered by *task_id*), skipping ``persist_on_release`` on lifecycle sweeps."""
        lifecycle = source in self._LIFECYCLE_KILL_SOURCES
        with self._lock:
            targets = [
                s
                for s in self._running.values()
                if (task_id is None or s.owner_task_id == task_id)
                and s.id not in exclude_ids
                and not s.exited
                and not (lifecycle and s.persist_on_release)
            ]
        stopped = 0
        for s in targets:
            res = self.kill_process(s.id, source=source)
            if res.get("status") in {"killed", "already_exited"}:
                stopped += 1
        return stopped

    def cleanup(self, task_id: str | None = None, *, include_persisted: bool = True) -> int:
        """Full cleanup on session/agent end: kill tracked processes and release handles."""
        source = "shutdown" if include_persisted else "agent_close"
        stopped = self.kill_all(task_id=task_id, source=source)
        if task_id is None:
            with self._lock:
                finished = list(self._finished.values())
            for s in finished:
                self._release_finished_handles(s)
        return stopped

    def _prune_if_needed(self) -> list[ProcessSession]:
        """Prune expired/over-cap finished sessions (caller MUST hold ``self._lock``).

        Returns pruned sessions so the caller can release handles outside ``self._lock``.
        """
        now = time.time()
        expired = [
            sid
            for sid, s in self._finished.items()
            if (now - s.started_at) > self.finished_ttl_seconds
        ]
        over_cap = len(self._running) + len(self._finished) - len(expired) >= self.max_processes
        if over_cap:
            survivors = [sid for sid in self._finished if sid not in expired]
            if survivors:
                expired.append(min(survivors, key=lambda sid: self._finished[sid].started_at))
        pruned: list[ProcessSession] = []
        for sid in expired:
            pruned.append(self._finished.pop(sid))
        return pruned
