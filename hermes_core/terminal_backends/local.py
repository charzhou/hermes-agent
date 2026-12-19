"""Local terminal execution backend with explicit-env isolation and process-group teardown.

Harvested from Hermes's ``terminal_backends/local.py`` and ``local_env_policy.py``.

Environment invariant:
    This backend NEVER copies ``os.environ`` into child processes and NEVER reads
    ``HERMES_*``, ``TERMINAL_*``, or host secrets from ``os.environ``. Instead it
    constructs a minimal clean baseline environment (resolving only ``PATH`` from
    the host for executable discovery) and overlays caller-supplied
    :attr:`TerminalConfig.env` and per-call ``env`` overrides on top.
"""

from __future__ import annotations

import contextlib
import logging
import ntpath
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hermes_core.config import TerminalConfig
from hermes_core.runtime.subprocess_compat import IS_WINDOWS, windows_hide_flags
from hermes_core.terminal_backends.base import (
    BackgroundProcessHandle,
    ProcessHandle,
    TerminalBackend,
    pipe_stdin,
)

if TYPE_CHECKING:
    from hermes_core.terminal_backends.process_registry import ProcessRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "LocalTerminalBackend",
    "SANE_POSIX_PATH",
    "SENSITIVE_ENV_NAMES",
    "START_TIME_DRIFT_TOLERANCE",
    "build_minimal_env",
    "find_bash",
    "find_shell",
    "get_process_start_time",
    "is_sensitive_env_name",
    "msys_drive_to_windows",
    "pid_exists",
    "resolve_safe_cwd",
    "scrub_sensitive_env",
    "start_time_fingerprints_match",
]

# Standard POSIX executable search path appended after any host PATH entries.
SANE_POSIX_PATH = (
    "/opt/homebrew/bin:/opt/homebrew/sbin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)

# Static set of known provider/messaging/tool secret env names (harvested from local_env_policy.py).
SENSITIVE_ENV_NAMES: frozenset[str] = frozenset({
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_TOKEN",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_BASE_URL",
    "VERTEX_CREDENTIALS_PATH",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AZURE_OPENAI_API_KEY",
    "AZURE_ANTHROPIC_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "PERPLEXITY_API_KEY",
    "COHERE_API_KEY",
    "FIREWORKS_API_KEY",
    "XAI_API_KEY",
    "HELICONE_API_KEY",
    "FIRECRAWL_API_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GITHUB_APP_PRIVATE_KEY_PATH",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "DAYTONA_API_KEY",
    "VERCEL_TOKEN",
    "VERCEL_OIDC_TOKEN",
    "BWS_ACCESS_TOKEN",
    "OP_SERVICE_ACCOUNT_TOKEN",
    "SUDO_PASSWORD",
})

_NUMBERED_SIBLING_RE = re.compile(r"_\d+$")
_OP_SESSION_RE = re.compile(r"^OP_(?:SESSION_[A-Z0-9_]+|CONNECT_TOKEN)$")
_STAGED_COMMAND_VAR = "__hermes_staged_command"

# Drift tolerance (2.0s in centiseconds / Linux clock ticks) for same-host PID-reuse checks.
START_TIME_DRIFT_TOLERANCE = 200


# ── Static env-name sensitivity policy (pure functions, zero os.environ) ─────


def is_sensitive_env_name(name: str) -> bool:
    """Return True if *name* matches a known credential/secret variable pattern."""
    upper = name.upper()
    if upper in SENSITIVE_ENV_NAMES:
        return True
    base = _NUMBERED_SIBLING_RE.sub("", upper)
    if base != upper and base in SENSITIVE_ENV_NAMES:
        return True
    if _OP_SESSION_RE.fullmatch(upper):
        return True
    if upper.startswith("AUXILIARY_") and upper.endswith(("_API_KEY", "_BASE_URL")):
        return True
    if upper in {"HERMES_MODEL_API_KEY", "HERMES_DELEGATION_API_KEY"}:
        return True
    if upper.startswith(("HERMES_CUSTOM_", "HERMES_PROVIDER_")) and upper.endswith("_API_KEY"):
        return True
    if upper.startswith("GATEWAY_RELAY_") and upper.endswith(("_SECRET", "_KEY", "_TOKEN")):
        return True
    return False


def scrub_sensitive_env(
    env: Mapping[str, str],
    *,
    allow: Iterable[str] = (),
) -> dict[str, str]:
    """Return a copy of *env* with known credential names removed unless listed in *allow*."""
    allow_folded = {str(k).upper() for k in allow}
    return {
        str(k): str(v)
        for k, v in env.items()
        if str(k).upper() in allow_folded or not is_sensitive_env_name(str(k))
    }


# ── Minimal clean baseline environment construction ──────────────────────────


def _build_baseline_path() -> str:
    """Resolve executable search PATH cleanly without copying any other host env vars."""
    raw_path = os.environ.get("PATH", "")
    if IS_WINDOWS:
        return raw_path or r"C:\Windows\System32;C:\Windows"
    ordered = dict.fromkeys(entry for entry in raw_path.split(":") if entry)
    ordered.update(dict.fromkeys(SANE_POSIX_PATH.split(":")))
    return ":".join(ordered)


def _resolve_default_home(fallback_cwd: str | None = None) -> str:
    """Resolve user home directory from OS passwd/Path without leaking arbitrary env vars."""
    if not IS_WINDOWS:
        with contextlib.suppress(Exception):
            import pwd

            return pwd.getpwuid(os.getuid()).pw_dir
    with contextlib.suppress(Exception):
        return str(Path.home())
    return fallback_cwd or tempfile.gettempdir()


def build_minimal_env(
    caller_env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
    temp_dir: str | None = None,
    cwd: str | None = None,
    pty: bool = False,
    allow_host_home: bool = False,
    scrub_secrets: bool = True,
    allow_sensitive_env: Iterable[str] = (),
) -> dict[str, str]:
    """Construct a minimal, clean child environment from an explicit baseline + caller overrides.

    NEVER copies ``os.environ``; host secrets, ``HERMES_*``, ``TERMINAL_*``,
    and active virtualenv markers cannot leak into child commands.
    Defaults POSIX ``HOME`` to the isolated workspace ``cwd`` (or ``temp_dir``)
    unless ``allow_host_home=True`` is explicitly requested, and scrubs known
    credential names via :func:`scrub_sensitive_env` unless explicitly allowed.
    """
    tmp = temp_dir or tempfile.gettempdir()
    env: dict[str, str] = {
        "PATH": _build_baseline_path(),
        "PAGER": "cat",
        "GIT_PAGER": "cat",
        "TERM": "xterm-256color" if pty else "dumb",
    }
    if IS_WINDOWS:
        env["TMP"] = tmp
        env["TEMP"] = tmp
        env["PYTHONUTF8"] = "1"
        env["MSYS_NO_PATHCONV"] = "1"
        env["MSYS2_ARG_CONV_EXCL"] = "*"
        env["SYSTEMROOT"] = r"C:\Windows"
        env["COMSPEC"] = r"C:\Windows\System32\cmd.exe"
        env["PATHEXT"] = ".COM;.EXE;.BAT;.CMD;.VBS;.JS;.WS;.MSC"
    else:
        if allow_host_home:
            env["HOME"] = _resolve_default_home(cwd)
        else:
            host_home = _resolve_default_home(None)
            if cwd and os.path.abspath(cwd) != os.path.abspath(host_home):
                env["HOME"] = cwd
            else:
                env["HOME"] = tmp
        env["TMPDIR"] = tmp
        env["LANG"] = "en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8"

    if caller_env:
        for key, value in caller_env.items():
            env[str(key)] = str(value)
    if extra_env:
        for key, value in extra_env.items():
            env[str(key)] = str(value)
    if scrub_secrets:
        env = scrub_sensitive_env(env, allow=allow_sensitive_env)
    return env


# ── Shell discovery ──────────────────────────────────────────────────────────


def find_bash() -> str:
    """Locate a usable ``bash`` executable on this host."""
    search_path = _build_baseline_path()
    found = shutil.which("bash", path=search_path)
    if found:
        return found
    candidates = (
        (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        )
        if IS_WINDOWS
        else ("/bin/bash", "/usr/bin/bash", "/usr/local/bin/bash", "/opt/homebrew/bin/bash")
    )
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("No bash executable found in PATH or standard system locations.")


def find_shell() -> str:
    """Locate a POSIX-sh-compatible shell for background spawning (defaults to :func:`find_bash`)."""
    return find_bash()


# ── Windows / MSYS path translation & safe CWD resolution ────────────────────


def msys_drive_to_windows(cwd: str) -> str:
    """Convert ``/c/Users/x``, ``/cygdrive/c/..``, or ``/mnt/c/..`` to ``C:\\Users\\x``."""
    match = cwd and re.match(r"^/(?:(?:cygdrive|mnt)/)?([a-zA-Z])(/.*)?$", cwd)
    if not match:
        return cwd
    tail = (match.group(2) or "").replace("/", "\\")
    return f"{match.group(1).upper()}:{tail or chr(92)}"


def _msys_to_windows_path(cwd: str) -> str:
    return msys_drive_to_windows(cwd) if IS_WINDOWS else cwd


def _windows_to_msys_path(cwd: str) -> str:
    match = IS_WINDOWS and cwd and re.match(r"^([a-zA-Z]):[\\/]*(.*)$", cwd)
    if not match:
        return cwd
    tail = (match.group(2) or "").replace("\\", "/").lstrip("/")
    return f"/{match.group(1).lower()}/{tail}"


def _bash_safe_path(path: str) -> str:
    return _windows_to_msys_path(path).replace("\\", "/") if IS_WINDOWS and path else path


def _quote_bash_path(path: str) -> str:
    return shlex.quote(_bash_safe_path(path))


def _cwd_usable(path: str) -> bool:
    return os.path.isdir(path) and os.access(path, os.X_OK)


def resolve_safe_cwd(cwd: str) -> str:
    """Return *cwd* if enterable, else the nearest usable ancestor, else ``tempfile.gettempdir()``."""
    normalized = _msys_to_windows_path(cwd)
    if normalized and _cwd_usable(normalized):
        return normalized
    parent = os.path.dirname(normalized) if normalized else ""
    while parent and not _cwd_usable(parent):
        next_parent = os.path.dirname(parent)
        if next_parent == parent:
            return tempfile.gettempdir()
        parent = next_parent
    return parent or tempfile.gettempdir()


def _resolve_initial_cwd(cwd: str | None) -> str:
    if cwd:
        expanded = os.path.expanduser(cwd)
        if IS_WINDOWS:
            expanded = _msys_to_windows_path(expanded)
            if ntpath.isabs(expanded):
                return expanded
        if os.path.isabs(expanded):
            return expanded
        try:
            base = os.getcwd()
        except OSError:
            base = tempfile.gettempdir()
        return os.path.normpath(os.path.join(base, expanded))
    try:
        return os.getcwd()
    except OSError:
        return tempfile.gettempdir()


def _stage_bash_command(cmd_string: str, temp_dir: str) -> tuple[str, str]:
    """Stage long scripts (>8K chars) to a file on Windows Git Bash to avoid ``-c`` truncation."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        delete=False,
        dir=temp_dir,
        prefix="hermes-command-",
        suffix=".sh",
    ) as script:
        try:
            quoted = _quote_bash_path(script.name)
            script.write(f"unset {_STAGED_COMMAND_VAR}; command rm -f -- {quoted}\n{cmd_string}")
        except BaseException:
            script.close()
            os.unlink(script.name)
            raise
    unreadable = shlex.quote(f"hermes: staged command {script.name} is missing or unreadable")
    wrapper = (
        f'if {_STAGED_COMMAND_VAR}="$(< {quoted})"; then eval "${_STAGED_COMMAND_VAR}"; '
        f"else printf '%s\\n' {unreadable} >&2; (exit 126); fi"
    )
    return script.name, wrapper


# ── Cross-platform PID identity & liveness helpers ───────────────────────────


def start_time_fingerprints_match(
    recorded: Any,
    current: Any,
    tolerance: int = START_TIME_DRIFT_TOLERANCE,
) -> bool:
    """Return True when two process start-time fingerprints agree within *tolerance*."""
    return abs(int(current) - int(recorded)) <= tolerance


def _process_start_time_procfs(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_bytes()
        return int(raw.rsplit(b")", 1)[1].split()[19])
    except (IndexError, ValueError, OSError):
        return None


def get_process_start_time(pid: int) -> int | None:
    """Return a stable per-process start-time fingerprint for PID-reuse detection, or None."""
    if not pid or pid <= 0:
        return None
    ticks = _process_start_time_procfs(pid)
    if ticks is not None:
        return ticks
    try:
        import psutil  # type: ignore[import-untyped]

        return round(psutil.Process(int(pid)).create_time() * 100)
    except Exception:
        return None


def _posix_is_zombie(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_bytes()
        return raw.rsplit(b")", 1)[1].split()[0] == b"Z"
    except (IndexError, OSError):
        return False


def pid_exists(pid: int) -> bool:
    """Cross-platform liveness check that reports zombies as dead and never signals on Windows."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        import psutil  # type: ignore[import-untyped]

        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                return False
        except psutil.NoSuchProcess:
            return False
        except Exception:
            pass
        return bool(psutil.pid_exists(pid))
    except ImportError:
        pass

    if IS_WINDOWS:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        WAIT_TIMEOUT = 0x00000102
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
            finally:
                kernel32.CloseHandle(handle)
        except (OSError, AttributeError):
            return False

    try:
        os.kill(pid, 0)
    except PermissionError:
        return not _posix_is_zombie(pid)
    except (OSError, OverflowError):
        return False
    return not _posix_is_zombie(pid)


# ── POSIX process-group teardown (PID-reuse guarded + setsid escapee sweep) ──


def _leader_is_ours(pgid: int | None, expected_start: int | None) -> bool:
    """Confirm *pgid*'s leader still matches *expected_start* before signalling the group."""
    if pgid is None:
        return False
    if expected_start is None:
        return True
    current = get_process_start_time(pgid)
    if current is None:
        return True
    try:
        return start_time_fingerprints_match(expected_start, current)
    except (TypeError, ValueError):
        return True


def _snapshot_descendants(pid: int) -> list[Any]:
    try:
        import psutil  # type: ignore[import-untyped]

        return psutil.Process(pid).children(recursive=True)
    except Exception:
        return []


def _group_is_alive(proc: Any, pgid: int) -> bool:
    with contextlib.suppress(Exception):
        proc.poll()
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_known_pids(proc: Any, descendants: list[Any]) -> None:
    for target in (proc, *descendants):
        with contextlib.suppress(Exception):
            target.kill()


def _sweep_escaped_descendants(descendants: list[Any], pgid: int) -> None:
    """SIGKILL snapshotted survivors that escaped the process group via ``setsid``."""
    for child in descendants:
        try:
            if not child.is_running():
                continue
            try:
                if os.getpgid(child.pid) == pgid:
                    continue
            except OSError:
                pass
            child.kill()
        except Exception:
            continue


@dataclass
class _PendingPosixGroupKill:
    proc: Any
    pgid: int
    expected_start: int | None
    descendants: list[Any]
    term_sent_at: float


def _start_posix_group_term(proc: Any) -> _PendingPosixGroupKill | None:
    expected_start = getattr(proc, "_hermes_pgid_start", None)
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        if (pgid := getattr(proc, "_hermes_pgid", None)) is None:
            raise
    descendants = _snapshot_descendants(proc.pid)
    if not _leader_is_ours(pgid, expected_start):
        _sweep_escaped_descendants(descendants, pgid)
        return None
    if pgid == os.getpgrp():
        _kill_known_pids(proc, descendants)
        _sweep_escaped_descendants(descendants, pgid)
        return None
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        _sweep_escaped_descendants(descendants, pgid)
        return None
    except PermissionError:
        # macOS answers killpg with EPERM when only unreaped zombies remain in the group.
        _kill_known_pids(proc, descendants)
        _sweep_escaped_descendants(descendants, pgid)
        return None
    return _PendingPosixGroupKill(proc, pgid, expected_start, descendants, time.monotonic())


def _finish_posix_group_kill(
    item: _PendingPosixGroupKill,
    *,
    term_grace_s: float = 1.0,
    kill_wait_s: float = 2.0,
) -> None:
    deadline = item.term_sent_at + max(0.0, term_grace_s)
    while _group_is_alive(item.proc, item.pgid) and time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    if not _group_is_alive(item.proc, item.pgid):
        _sweep_escaped_descendants(item.descendants, item.pgid)
        return

    if not _leader_is_ours(item.pgid, item.expected_start):
        return

    try:
        os.killpg(item.pgid, signal.SIGKILL)
    except ProcessLookupError:
        _sweep_escaped_descendants(item.descendants, item.pgid)
        return
    except PermissionError:
        _kill_known_pids(item.proc, item.descendants)
        _sweep_escaped_descendants(item.descendants, item.pgid)
        return

    kill_deadline = time.monotonic() + max(0.0, kill_wait_s)
    while _group_is_alive(item.proc, item.pgid) and time.monotonic() < kill_deadline:
        time.sleep(min(0.05, max(0.0, kill_deadline - time.monotonic())))
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        item.proc.wait(timeout=0.2)
    _sweep_escaped_descendants(item.descendants, item.pgid)


def _kill_process_group_posix(proc: Any, *, term_grace_s: float = 1.0) -> None:
    pending = _start_posix_group_term(proc)
    if pending is not None:
        _finish_posix_group_kill(pending, term_grace_s=term_grace_s)


def _kill_process_windows(proc: Any) -> None:
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
            creationflags=windows_hide_flags(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        with contextlib.suppress(Exception):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=2.0)


# ── LocalTerminalBackend ─────────────────────────────────────────────────────


class LocalTerminalBackend(TerminalBackend):
    """Execute shell commands directly on the local host with strict explicit-env isolation.

    Features:
    - Minimal baseline environment + caller-supplied ``TerminalConfig.env`` ONLY
      (never copies ``os.environ`` or leaks host secrets / ``HERMES_*`` / ``TERMINAL_*``).
    - Non-login ``bash -c`` execution (never sources host dotfiles that might leak secrets).
    - Per-instance temp directory for session env snapshots (cleaned up in :meth:`cleanup`).
    - Persistent CWD across commands via in-band markers.
    - Process-group isolation + PID-reuse-guarded TERM->KILL teardown + setsid escapee sweep.
    - Background pipe and optional PTY execution via :class:`ProcessRegistry`.
    """

    is_local: bool = True
    uses_host_filesystem: bool = True
    is_ephemeral_sandbox: bool = False
    _injects_env_via_process: bool = True

    def __init__(
        self,
        config: TerminalConfig | None = None,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        max_output_chars: int | None = None,
        env: Mapping[str, str] | None = None,
        persist_env: bool = True,
        daemon_term_grace_seconds: float | None = None,
        allow_host_home: bool | None = None,
        task_id: str | None = None,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        cfg = config or TerminalConfig(backend="local")
        effective_cwd = _resolve_initial_cwd(cwd)
        effective_timeout = float(timeout if timeout is not None else cfg.timeout_seconds)
        effective_max_chars = int(max_output_chars if max_output_chars is not None else cfg.max_output_chars)
        merged_env = {**cfg.env, **(dict(env) if env else {})}

        self._owns_registry = process_registry is None
        self._daemon_term_grace = float(
            daemon_term_grace_seconds
            if daemon_term_grace_seconds is not None
            else cfg.daemon_term_grace_seconds
        )
        self._allow_host_home = bool(
            cfg.allow_host_home if allow_host_home is None else allow_host_home
        )
        self._task_id = task_id or ""
        self._bash_exe: str | None = None
        self._temp_dir_path: Path | None = None

        super().__init__(
            cwd=effective_cwd,
            timeout=effective_timeout,
            max_output_chars=effective_max_chars,
            env=merged_env,
            persist_env=persist_env,
            process_registry=process_registry,
        )
        # Never run login bash for local enterprise execution (keeps host rc files isolated).
        self._prefer_nonlogin = True

    def clone_for_subagent(self, task_id: str) -> LocalTerminalBackend:
        """Return an isolated subagent handle with independent CWD, temp dir, and env snapshot."""
        with self._state_lock:
            parent_cwd = self.cwd
        clone = LocalTerminalBackend(
            cwd=parent_cwd,
            timeout=self.timeout,
            max_output_chars=self.max_output_chars,
            env=dict(self.env),
            persist_env=self._persist_env,
            daemon_term_grace_seconds=self._daemon_term_grace,
            allow_host_home=self._allow_host_home,
            task_id=task_id,
            process_registry=self._process_registry,
        )
        clone._owns_registry = False
        clone._bash_exe = self._bash_exe
        clone._apply_session_id(self._make_clone_session_id(task_id))
        return clone

    def _snapshot_excluded_env_names(self) -> tuple[str, ...]:
        return tuple(self.env.keys())

    @property
    def name(self) -> str:
        return "local"

    def _should_use_login_shell(self) -> bool:
        return False

    def get_temp_dir(self) -> str:
        """Return this backend instance's private temp directory (created lazily)."""
        with self._state_lock:
            if self._temp_dir_path is None:
                self._temp_dir_path = Path(tempfile.mkdtemp(prefix="hermes-local-"))
            path_str = str(self._temp_dir_path)
        return path_str.replace("\\", "/") if IS_WINDOWS else path_str

    def _resolve_bash(self) -> str:
        if self._bash_exe is None:
            self._bash_exe = find_bash()
        return self._bash_exe

    def build_run_env(
        self,
        extra_env: Mapping[str, str] | None = None,
        *,
        pty: bool = False,
    ) -> dict[str, str]:
        """Build the exact clean environment passed to a child process."""
        temp_dir = self.get_temp_dir() if self._temp_dir_path is not None else tempfile.gettempdir()
        return build_minimal_env(
            self.env,
            extra_env=extra_env,
            temp_dir=temp_dir,
            cwd=self.cwd,
            pty=pty,
            allow_host_home=self._allow_host_home,
        )

    @staticmethod
    def _quote_cwd_for_cd(cwd: str) -> str:
        return TerminalBackend._quote_cwd_for_cd(_windows_to_msys_path(cwd))

    def _quote_shell_path(self, path: str) -> str:
        return _quote_bash_path(path)

    def _usable_cwd(self, cwd: str) -> tuple[str, dict[str, str] | None]:
        resolved = os.path.expanduser(cwd)
        if resolved and not os.path.isabs(_msys_to_windows_path(resolved)):
            resolved = os.path.join(self.cwd, resolved)
        safe_cwd = resolve_safe_cwd(resolved)
        if safe_cwd == resolved or safe_cwd == _msys_to_windows_path(resolved):
            return (cwd if resolved != cwd else safe_cwd), None
        return safe_cwd, {"requested": cwd, "used": safe_cwd}

    def _spawn_cwd(self) -> str:
        return resolve_safe_cwd(self.cwd)

    def _parse_observed_cwd(self, raw_cwd: str | None) -> str | None:
        if not raw_cwd:
            return None
        normalized = _msys_to_windows_path(raw_cwd)
        return normalized if normalized and os.path.isdir(normalized) else None

    def _run_bash(
        self,
        cmd_string: str,
        *,
        login: bool = False,
        timeout: float = 120.0,
        stdin_data: str | None = None,
        env_override: Mapping[str, str] | None = None,
    ) -> ProcessHandle:
        bash = self._resolve_bash()
        run_env = self.build_run_env(env_override, pty=False)
        command_file: str | None = None
        try:
            if IS_WINDOWS and len(cmd_string) > 8_000:
                command_file, cmd_string = _stage_bash_command(cmd_string, self.get_temp_dir())
            args = [bash, "-c", cmd_string]
            popen_kwargs: dict[str, Any] = {
                "text": True,
                "env": run_env,
                "encoding": "utf-8",
                "errors": "replace",
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "stdin": subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                "cwd": self._spawn_cwd(),
                "creationflags": windows_hide_flags(),
            }
            if not IS_WINDOWS:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(args, **popen_kwargs)
        except BaseException:
            if command_file is not None:
                with contextlib.suppress(OSError):
                    os.unlink(command_file)
            raise

        proc._hermes_command_file = command_file  # type: ignore[attr-defined]
        if not IS_WINDOWS:
            proc._hermes_pgid = proc.pid  # type: ignore[attr-defined]
            proc._hermes_pgid_start = get_process_start_time(proc.pid)  # type: ignore[attr-defined]
        if stdin_data is not None:
            pipe_stdin(proc, stdin_data)
        return proc

    def _wait_for_process(self, proc: ProcessHandle, *args: Any, **kwargs: Any):
        try:
            return super()._wait_for_process(proc, *args, **kwargs)
        finally:
            command_file = getattr(proc, "_hermes_command_file", None)
            if command_file is not None and proc.poll() is not None:
                with contextlib.suppress(OSError):
                    os.unlink(command_file)

    def _kill_process(self, proc: ProcessHandle) -> None:
        grace = min(1.0, max(0.1, self._daemon_term_grace))
        try:
            if IS_WINDOWS:
                _kill_process_windows(proc)
            else:
                _kill_process_group_posix(proc, term_grace_s=grace)
        except Exception as exc:
            with contextlib.suppress(Exception):
                proc.kill()
            if not isinstance(exc, OSError):
                raise

    def _force_kill_process(self, proc: ProcessHandle) -> None:
        if IS_WINDOWS:
            _kill_process_windows(proc)
            return
        with contextlib.suppress(OSError):
            pgid = getattr(proc, "_hermes_pgid", None) or os.getpgid(getattr(proc, "pid", 0))
            if pgid and pgid != os.getpgrp() and _leader_is_ours(pgid, getattr(proc, "_hermes_pgid_start", None)):
                os.killpg(pgid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            proc.kill()

    def start_background(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        use_pty: bool = False,
        owner_task_id: str = "",
        session_key: str = "",
        persist_on_release: bool = False,
    ) -> BackgroundProcessHandle:
        """Spawn a local background process (pipe or PTY) using this backend's explicit env policy."""
        registry = self._get_or_create_registry()
        merged_env = {**self.env, **(dict(env) if env else {})}
        session = registry.spawn_local(
            command,
            cwd=cwd or self.cwd,
            env_vars=merged_env,
            use_pty=use_pty,
            owner_task_id=owner_task_id,
            session_key=session_key,
            persist_on_release=persist_on_release,
            allow_host_home=self._allow_host_home,
        )
        return BackgroundProcessHandle(
            process_id=session.id,
            command=session.command,
            backend_name=self.name,
            pid=session.pid,
            cwd=session.cwd,
            started_at=session.started_at,
            use_pty=bool(session._pty),
            owner_task_id=session.owner_task_id,
            session_key=session.session_key,
            _registry=registry,
        )

    def cleanup(self) -> None:
        """Terminate in-flight foreground commands and remove this instance's private temp dir."""
        self._foreground.kill_all(self._kill_process, self._force_kill_process, close=True)
        if self._owns_registry and self._process_registry is not None:
            self._process_registry.cleanup()
        with self._state_lock:
            temp_dir = self._temp_dir_path
            self._temp_dir_path = None
            self._snapshot_path = None
            self._snapshot_ready = False
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
