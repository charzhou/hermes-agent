"""Base terminal execution backend, output bounding, stream draining, and process helpers.

Harvested from Hermes's ``environment.py``, ``environment_foreground.py``,
``environment_output.py``, ``environment_session_env.py``, ``fd_wait.py``,
and ``sudo.py`` (compound-background rewriter), refactored to be 100%
per-instance, thread-safe, and free of implicit environment or user-home
config state.
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import hashlib
import logging
import os
import re
import selectors
import shlex
import stat
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any, Protocol

from hermes_core.runtime.context import current_run_context
from hermes_core.runtime.protocols import CommandResult
from hermes_core.runtime.subprocess_compat import windows_hide_flags

if TYPE_CHECKING:
    from hermes_core.terminal_backends.process_registry import ProcessRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "BackgroundProcessHandle",
    "BoundedOutputCollector",
    "CommandResult",
    "FdWaiter",
    "ForegroundTracker",
    "HEAD_RATIO",
    "ProcessHandle",
    "SHELL_ENV_NAME_RE",
    "TerminalBackend",
    "cd_with_fallback",
    "cwd_fallback_marker",
    "cwd_marker",
    "drain_process_streams",
    "head_tail_split",
    "is_token_interrupted",
    "normalize_env_dict",
    "open_fd_waiter",
    "pipe_marker",
    "pipe_stdin",
    "popen_bash",
    "prepend_exports",
    "rewrite_compound_background",
    "sanitize_task_id_for_path",
    "split_cwd_marker",
    "truncate_head_tail",
    "truncation_notice",
    "wrap_command_script",
]

# Shell environment variable name and path-safe task ID helpers.
SHELL_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SANDBOX_DIR_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")
_SANDBOX_DIR_MAX_LEN = 128
_SANDBOX_DIR_HASH_LEN = 12


def sanitize_task_id_for_path(task_id: str) -> str:
    """Map *task_id* to a collision-safe, filesystem-safe identifier."""
    value = task_id if isinstance(task_id, str) else ""
    if not value:
        return "default"

    cleaned = _SANDBOX_DIR_UNSAFE_RE.sub("_", value)
    if (
        cleaned == value
        and len(value) <= _SANDBOX_DIR_MAX_LEN
        and value not in {".", ".."}
        and not value.endswith((".", " "))
    ):
        return value

    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:_SANDBOX_DIR_HASH_LEN]
    stem = cleaned[: _SANDBOX_DIR_MAX_LEN - _SANDBOX_DIR_HASH_LEN - 1].strip("._")
    return f"{stem or 'task'}-{digest}"


def normalize_env_dict(env: Mapping[str, Any] | None) -> dict[str, str]:
    """Validate an environment mapping to ``{valid_shell_name: str}``."""
    if not env:
        return {}
    if not isinstance(env, Mapping):
        logger.warning("Ignoring non-mapping env value: %s", type(env).__name__)
        return {}
    normalized: dict[str, str] = {}
    for raw_key, value in env.items():
        if not isinstance(raw_key, str):
            logger.warning("Ignoring non-string env key: %r", raw_key)
            continue
        key = raw_key.strip()
        if not SHELL_ENV_NAME_RE.fullmatch(key):
            logger.warning("Ignoring invalid shell env key: %r", raw_key)
            continue
        if not isinstance(value, (str, int, float, bool)):
            logger.warning("Ignoring non-scalar env value for %r: %s", key, type(value).__name__)
            continue
        normalized[key] = value if isinstance(value, str) else str(value)
    return normalized


def prepend_exports(cmd_string: str, env: Mapping[str, str] | None) -> str:
    """Prefix ``cmd_string`` with ``export KEY='VALUE'`` lines for explicit env overrides."""
    normalized = normalize_env_dict(env)
    if not normalized:
        return cmd_string
    lines = [f"export {key}={shlex.quote(value)}" for key, value in sorted(normalized.items())]
    return "\n".join(lines) + "\n" + cmd_string


# Sentinel capacity for unbounded full-fidelity capture.
_UNBOUNDED_CAPTURE_CHARS = 2**63 - 1
_SNAP_TMP_SUFFIX = ".tmp.XXXXXXXXXX"
_SNAP_TMP = '"$__hermes_snap_tmp"'

HEAD_RATIO = 0.4


# ── Truncation helpers ───────────────────────────────────────────────────────


def truncation_notice(omitted: int, total: int, *, label: str = "OUTPUT", unit: str = "chars") -> str:
    """Canonical head/tail truncation notice matching Hermes's output contract."""
    return f"\n\n... [{label} TRUNCATED - {omitted:,} {unit} omitted out of {total:,} total] ...\n\n"


def head_tail_split(budget: int) -> tuple[int, int]:
    """Return ``(head_chars, tail_chars)`` using a 40/60 split."""
    head = int(budget * HEAD_RATIO)
    return head, budget - head


def truncate_head_tail(text: str, max_chars: int, *, label: str = "OUTPUT") -> str:
    """Return *text* unchanged when it fits *max_chars*, else 40% head + notice + 60% tail."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head, tail = head_tail_split(max_chars)
    omitted = len(text) - head - tail
    tail_str = text[-tail:] if tail > 0 else ""
    return text[:head] + truncation_notice(omitted, len(text), label=label) + tail_str


# ── POSIX fd-readiness helper (no FD_SETSIZE 1024 ceiling) ───────────────────


class FdWaiter:
    """Readability wait on one fd using epoll/kqueue (no ``FD_SETSIZE`` limit)."""

    def __init__(self, fd: int, selector_cls: type[selectors.BaseSelector]) -> None:
        self._selector = selector_cls()
        try:
            self._selector.register(fd, selectors.EVENT_READ)
        except BaseException:
            self._selector.close()
            raise

    def wait(self, timeout_s: float) -> bool:
        """Return True when the fd is readable (EOF/hangup included), False on idle timeout."""
        return bool(self._selector.select(max(timeout_s, 0.0)))

    def close(self) -> None:
        self._selector.close()


def open_fd_waiter(fd: int) -> FdWaiter | None:
    """Return an :class:`FdWaiter` for *fd*, or None if *fd* is closed/invalid."""
    try:
        return FdWaiter(fd, selectors.DefaultSelector)
    except ValueError:
        return None
    except OSError as exc:
        if exc.errno == errno.EBADF:
            return None
        # EMFILE fallback to poll() (no extra fd); never use poll() on macOS PTY char devices.
        if sys.platform == "darwin" and stat.S_ISCHR(os.fstat(fd).st_mode):
            raise
    return FdWaiter(fd, selectors.PollSelector)


def _open_multi_selector(fds: Mapping[int, str]) -> selectors.BaseSelector | None:
    """Create a selector monitoring multiple fds, falling back to PollSelector on EMFILE."""
    for selector_cls in (selectors.DefaultSelector, selectors.PollSelector):
        if selector_cls is selectors.PollSelector and sys.platform == "darwin":
            if any(stat.S_ISCHR(os.fstat(fd).st_mode) for fd in fds):
                raise OSError(errno.EMFILE, "Cannot poll character device on macOS")
        sel = selector_cls()
        try:
            for fd, label in fds.items():
                sel.register(fd, selectors.EVENT_READ, data=label)
            return sel
        except ValueError:
            sel.close()
            return None
        except OSError as exc:
            sel.close()
            if exc.errno == errno.EBADF:
                return None
            if selector_cls is selectors.PollSelector:
                raise
    return None


# ── Bounded 40/60 output collector ───────────────────────────────────────────


class BoundedOutputCollector:
    """Thread-safe bounded 40/60 head-tail output collector with in-band marker stripping.

    Leading ``control_marker`` lines and trailing ``trailing_markers`` lines
    (``\\n<marker>value<marker>\\n``) are extracted before entering the head/tail
    window so internal CWD/PIPESTATUS markers never leak into captured output
    even when ``max_chars`` is tiny.
    """

    _CONTROL_SCAN_CHARS = 4096

    def __init__(
        self,
        max_chars: int,
        *,
        control_marker: str = "",
        trailing_markers: tuple[str, ...] = (),
    ) -> None:
        self.max_chars = max(1, int(max_chars))
        self._control_marker = control_marker
        self._pending: str | None = "" if control_marker else None
        self.control_value: str | None = None

        self._openers = tuple("\n" + marker for marker in trailing_markers if marker)
        self._trail = ""
        self.control_lines: dict[str, str | None] = {}

        self._head_limit = int(self.max_chars * HEAD_RATIO)
        self._tail_limit = self.max_chars - self._head_limit
        self._head: list[str] = []
        self._tail: deque[str] = deque()
        self._head_chars = 0
        self._tail_chars = 0
        self._total_chars = 0
        self._truncated = False
        self._lock = threading.Lock()

    @property
    def buffered_chars(self) -> int:
        with self._lock:
            return self._head_chars + self._tail_chars

    @property
    def total_chars(self) -> int:
        with self._lock:
            return self._total_chars

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._truncated or self._total_chars > self.max_chars

    def _take_control_line(self, final: bool) -> bool:
        pending, opener = self._pending or "", "\n" + self._control_marker
        if not pending.startswith(opener):
            return final or not opener.startswith(pending)
        close = pending.find(self._control_marker, len(opener))
        line_end = pending.find("\n", close + len(self._control_marker)) if close != -1 else -1
        if line_end == -1:
            return final or len(pending) > self._CONTROL_SCAN_CHARS
        self.control_value = pending[len(opener) : close] or None
        self._pending = pending[line_end + 1 :]
        return True

    def _release_pending(self, final: bool) -> None:
        if self._pending is not None and self._take_control_line(final):
            held, self._pending = self._pending, None
            self._append_locked(held)

    def append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._pending is not None:
                self._pending += text
                self._release_pending(final=False)
                return
            self._append_locked(text)

    def _append_locked(self, text: str) -> None:
        if not text:
            return
        if not self._openers:
            self._store_locked(text)
            return
        raw = self._trail + text
        cut = self._trailer_start(raw)
        self._trail = raw[cut:]
        if cut:
            self._store_locked(raw[:cut])

    def _next_opener(self, text: str, start: int) -> int:
        found = [at for opener in self._openers if (at := text.find(opener, start)) != -1]
        return min(found, default=-1)

    def _trailer_start(self, raw: str) -> int:
        if not self._openers:
            return len(raw)
        bound = 2 * (self._CONTROL_SCAN_CHARS + 2 * max(len(o) for o in self._openers))
        start = self._next_opener(raw, 0)
        while start != -1 and len(raw) - start > bound:
            start = self._next_opener(raw, start + 1)
        if start != -1:
            return start
        held = 0
        for opener in self._openers:
            tail = raw[-(len(opener) - 1) :] if len(opener) > 1 else ""
            at = tail.find("\n")
            while at != -1 and not opener.startswith(tail[at:]):
                at = tail.find("\n", at + 1)
            held = max(held, len(tail) - at if at != -1 else 0)
        return len(raw) - held

    def _release_trail(self) -> None:
        if not self._trail:
            return
        segments, self._trail = [self._trail], ""
        for opener in self._openers:
            segments = self._cut_control_line(segments, opener)
        for segment in segments:
            if segment:
                self._store_locked(segment)

    def _cut_control_line(self, segments: list[str], opener: str) -> list[str]:
        marker = opener[1:]
        for index in range(len(segments) - 1, -1, -1):
            text = segments[index]
            at = text.rfind(opener)
            while at != -1:
                line_end = text.find("\n", at + len(opener))
                line = text[at + len(opener) : line_end if line_end != -1 else len(text)]
                if line.find(marker) == len(line) - len(marker) >= 0:
                    self.control_lines[marker] = line[: -len(marker)] or None
                    after = text[line_end + 1 :] if line_end != -1 else ""
                    return [*segments[:index], text[:at], after, *segments[index + 1 :]]
                at = text.rfind(opener, 0, at)
        return segments

    def _store_locked(self, text: str) -> None:
        if not text:
            return
        text_len = len(text)
        self._total_chars += text_len
        start = 0

        if self._head_chars < self._head_limit:
            take = min(self._head_limit - self._head_chars, text_len)
            if take:
                self._head.append(text[:take])
                self._head_chars += take
                start = take

        remaining = text_len - start
        if remaining <= 0 or self._tail_limit <= 0:
            return
        if remaining >= self._tail_limit:
            self._tail.clear()
            self._tail.append(text[-self._tail_limit :])
            self._tail_chars = self._tail_limit
            return

        chunk = text[start:]
        self._tail.append(chunk)
        self._tail_chars += len(chunk)
        while (excess := self._tail_chars - self._tail_limit) > 0:
            first = self._tail[0]
            if len(first) <= excess:
                self._tail.popleft()
                self._tail_chars -= len(first)
            else:
                self._tail[0] = first[excess:]
                self._tail_chars -= excess

    def render(self, *, suffix: str = "", final: bool = True) -> str:
        """Render retained output within ``max_chars``, preserving *suffix*."""
        with self._lock:
            self._release_pending(final=True)
            if final:
                self._release_trail()
            if len(suffix) >= self.max_chars:
                if self._total_chars > 0:
                    self._truncated = True
                return suffix[-self.max_chars :]

            head = "".join(self._head)
            tail = "".join(self._tail)
            available = self.max_chars - len(suffix)
            if self._total_chars <= available:
                return head + tail + suffix

            self._truncated = True
            notice = ""
            for _ in range(4):
                omitted = max(0, self._total_chars - max(0, available - len(notice)))
                updated = truncation_notice(omitted, self._total_chars)
                if updated == notice:
                    break
                notice = updated

            content_budget = max(0, available - len(notice))
            head_chars, tail_chars = head_tail_split(content_budget)
            rendered_tail = tail[-tail_chars:] if tail_chars else ""
            return head[:head_chars] + notice[:available] + rendered_tail + suffix


# ── ProcessHandle protocol & async stdin/drain plumbing ──────────────────────


class ProcessHandle(Protocol):
    """Duck type returned by every backend's ``_run_bash()``."""

    def poll(self) -> int | None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int | None: ...

    @property
    def stdout(self) -> IO[str] | None: ...

    @property
    def returncode(self) -> int | None: ...


def pipe_stdin(proc: subprocess.Popen[Any], data: str) -> None:
    """Write *data* to ``proc.stdin`` on a daemon thread using UTF-8 ``surrogateescape``."""
    errors: list[BaseException] = []
    proc._hermes_stdin_errors = errors  # type: ignore[attr-defined]

    def _write() -> None:
        if proc.stdin is None:
            errors.append(RuntimeError("process stdin unavailable"))
            return
        target = getattr(proc.stdin, "buffer", proc.stdin)
        try:
            raw = data.encode("utf-8", "surrogateescape") if isinstance(data, str) else data
            written = target.write(raw)
            if written is not None and written != len(raw):
                raise RuntimeError(f"short stdin write: {written} of {len(raw)} bytes")
        except (BrokenPipeError, OSError, ValueError):
            pass
        except Exception as exc:
            errors.append(exc)
        finally:
            with contextlib.suppress(Exception):
                target.close()

    thread = threading.Thread(target=_write, daemon=True, name="hermes-stdin-writer")
    proc._hermes_stdin_thread = thread  # type: ignore[attr-defined]
    thread.start()


def popen_bash(
    cmd: list[str],
    stdin_data: str | None = None,
    *,
    merge_stderr: bool = False,
    **kwargs: Any,
) -> subprocess.Popen[str]:
    """Spawn a subprocess with standard pipe configuration and optional async stdin piping."""
    kwargs.setdefault("creationflags", windows_hide_flags())
    stderr_target = subprocess.STDOUT if merge_stderr else subprocess.PIPE
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=stderr_target,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )
    if stdin_data is not None:
        pipe_stdin(proc, stdin_data)
    return proc


def _stream_fd(stream: IO[Any] | None) -> int | None:
    if stream is None:
        return None
    try:
        fd = stream.fileno()
    except Exception:
        return None
    return fd if isinstance(fd, int) and fd >= 0 else None


def _drain_fd_windows(
    proc: ProcessHandle,
    fd: int,
    collectors: tuple[BoundedOutputCollector, ...],
    decoder: codecs.IncrementalDecoder,
    stop: threading.Event | None = None,
) -> None:
    """Windows pipe drain using ``PeekNamedPipe`` (avoids blocking forever on grandchild pipes)."""
    import ctypes
    import msvcrt

    try:
        raw_handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return
    if raw_handle in (-1, 0):
        return

    handle = ctypes.c_void_p(raw_handle)
    kernel32 = ctypes.windll.kernel32
    available = ctypes.c_ulong(0)
    idle_after_exit = 0
    while True:
        if stop is not None and stop.is_set():
            return
        try:
            ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None)
        except OSError:
            return
        if not ok:
            return
        if available.value:
            try:
                chunk = os.read(fd, min(int(available.value), 4096))
            except (ValueError, OSError):
                return
            if not chunk:
                return
            text = decoder.decode(chunk)
            if text:
                for col in collectors:
                    col.append(text)
            idle_after_exit = 0
            continue
        if proc.poll() is not None:
            idle_after_exit += 1
            if idle_after_exit >= 3:
                return
        time.sleep(0.1)


def _drain_single_fallback(
    stream: IO[Any],
    collectors: tuple[BoundedOutputCollector, ...],
    decoder: codecs.IncrementalDecoder,
    stop: threading.Event | None = None,
) -> None:
    try:
        for piece in stream:
            if stop is not None and stop.is_set():
                break
            if piece is not None:
                text = decoder.decode(piece) if isinstance(piece, bytes) else str(piece)
                if text:
                    for col in collectors:
                        col.append(text)
    except Exception:
        pass
    finally:
        with contextlib.suppress(Exception):
            tail = decoder.decode(b"", final=True)
            if tail:
                for col in collectors:
                    col.append(tail)


def drain_process_streams(
    proc: ProcessHandle,
    stdout_collector: BoundedOutputCollector,
    stderr_collector: BoundedOutputCollector,
    combined_collector: BoundedOutputCollector,
    stop: threading.Event | None = None,
) -> None:
    """Drain ``proc.stdout`` (and ``proc.stderr`` when separate) into the collectors.

    Uses a single POSIX ``DefaultSelector`` when both pipes have real fds so
    ``combined_collector`` preserves true chronological interleaving and stops
    ~300ms after the direct child exits even if a backgrounded grandchild keeps
    a pipe open.
    """
    stdout_stream = getattr(proc, "stdout", None)
    stderr_stream = getattr(proc, "stderr", None)
    if stdout_stream is None and stderr_stream is None:
        return

    stdout_fd = _stream_fd(stdout_stream)
    stderr_fd = _stream_fd(stderr_stream)

    stdout_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    stderr_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    # Fast POSIX selector path when at least one real fd is present and all present streams have fds.
    has_only_fds = (
        os.name != "nt"
        and (stdout_stream is None or stdout_fd is not None)
        and (stderr_stream is None or stderr_fd is not None)
        and (stdout_fd is not None or stderr_fd is not None)
    )
    if has_only_fds:
        fd_map: dict[int, str] = {}
        if stdout_fd is not None:
            fd_map[stdout_fd] = "stdout"
        if stderr_fd is not None and stderr_fd != stdout_fd:
            fd_map[stderr_fd] = "stderr"
        selector = _open_multi_selector(fd_map)
        if selector is None:
            return
        try:
            active = dict(fd_map)
            idle_after_exit = 0
            while active:
                if stop is not None and stop.is_set():
                    break
                events = selector.select(0.1)
                if events:
                    for key, _ in events:
                        fd = key.fd
                        label = key.data
                        try:
                            chunk = os.read(fd, 4096)
                        except (ValueError, OSError):
                            with contextlib.suppress(Exception):
                                selector.unregister(fd)
                            active.pop(fd, None)
                            continue
                        if not chunk:
                            with contextlib.suppress(Exception):
                                selector.unregister(fd)
                            active.pop(fd, None)
                            continue
                        dec = stdout_dec if label == "stdout" else stderr_dec
                        text = dec.decode(chunk)
                        if text:
                            if label == "stdout":
                                stdout_collector.append(text)
                            else:
                                stderr_collector.append(text)
                            combined_collector.append(text)
                    idle_after_exit = 0
                elif proc.poll() is not None:
                    idle_after_exit += 1
                    if idle_after_exit >= 3:
                        break
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                selector.close()
            for dec, target in ((stdout_dec, stdout_collector), (stderr_dec, stderr_collector)):
                with contextlib.suppress(Exception):
                    tail = dec.decode(b"", final=True)
                    if tail:
                        target.append(tail)
                        combined_collector.append(tail)
        return

    # Windows or non-fd (mock/in-memory) streams: drain stderr on a helper thread so pipes never deadlock.
    def _drain_one(
        stream: IO[Any],
        fd: int | None,
        collectors: tuple[BoundedOutputCollector, ...],
        dec: codecs.IncrementalDecoder,
    ) -> None:
        try:
            if os.name == "nt" and fd is not None:
                _drain_fd_windows(proc, fd, collectors, dec, stop)
            else:
                _drain_single_fallback(stream, collectors, dec, stop)
        finally:
            with contextlib.suppress(Exception):
                tail = dec.decode(b"", final=True)
                if tail:
                    for col in collectors:
                        col.append(tail)

    stderr_thread: threading.Thread | None = None
    if stderr_stream is not None:
        stderr_thread = threading.Thread(
            target=_drain_one,
            args=(stderr_stream, stderr_fd, (stderr_collector, combined_collector), stderr_dec),
            daemon=True,
            name="hermes-stderr-drain",
        )
        stderr_thread.start()
    if stdout_stream is not None:
        _drain_one(stdout_stream, stdout_fd, (stdout_collector, combined_collector), stdout_dec)
    if stderr_thread is not None:
        stderr_thread.join(timeout=2.0)


# ── Quote-aware compound-background rewriter (harvested from sudo.py) ────────

_SHELL_WORD_RE = re.compile(r"""(?:'[^']*'?|"(?:\\.|[^"])*"?|\\.|[^\s;|&()])*""", re.DOTALL)


def _read_shell_token(command: str, start: int) -> tuple[str, int]:
    match = _SHELL_WORD_RE.match(command, start)
    end = match.end() if match is not None else start
    return command[start:end], end


def _looks_like_env_assignment(token: str) -> bool:
    if "=" not in token or token.startswith("="):
        return False
    name, _ = token.split("=", 1)
    return bool(SHELL_ENV_NAME_RE.fullmatch(name))


def _scan_shell(command: str, *, background: bool = False) -> Iterator[tuple[str, int, int, bool]]:
    """Quote-aware shell scanner tracking ``(...)`` / ``{ ... }`` nesting."""
    i, n = 0, len(command)
    at_start = True
    parens = braces = 0
    two_char_ops = ("&&", "||", "&>") if background else ("&&", "||", ";;")
    while i < n:
        ch = command[i]
        grouped = parens or braces
        was_start = at_start
        if ch.isspace():
            kind, end = ("skip" if grouped else "ws"), i + 1
            at_start = at_start or ch == "\n"
        elif ch == "#":
            end = command.find("\n", i)
            kind, end = "comment", (n if end == -1 else end)
        elif background and ch == "\\" and i + 1 < n:
            kind, end = "escape", i + 2
        elif background and ch in "'\"":
            kind, end = "word", _read_shell_token(command, i)[1]
        elif background and (
            ch in "()"
            or (ch == "{" and i + 1 < n and command[i + 1].isspace())
            or (ch == "}" and braces)
        ):
            parens = max(0, parens + (ch == "(") - (ch == ")"))
            braces += (ch == "{") - (ch == "}")
            kind, end = "op", i + 1
        elif background and grouped:
            kind, end = "skip", i + 1
        elif command.startswith(two_char_ops, i):
            kind, end, at_start = "op", i + 2, True
        elif ch in ";|&()":
            kind, end, at_start = "op", i + 1, ch != ")"
        else:
            token, end = _read_shell_token(command, i)
            kind, at_start = "word", bool(at_start and _looks_like_env_assignment(token))
        yield kind, i, end, was_start
        i = end


def rewrite_compound_background(command: str) -> str:
    """Rewrite ``A && B &`` (or ``A || B &``) at depth 0 to ``A && { B & }``.

    Bash binds ``&&`` tighter than ``&``, causing ``A && B &`` to fork a subshell
    that waits on ``B`` while keeping stdout pipes open. Wrapping ``B &`` in a
    brace group preserves ``&&`` semantics without a waiting subshell.
    """
    chain_end = -1
    rewrites: list[tuple[int, int]] = []
    for kind, start, end, _ in _scan_shell(command, background=True):
        text = command[start:end]
        if kind == "op" and text in ("&&", "||"):
            chain_end = end
        elif (kind == "ws" and text == "\n") or (kind == "op" and text in (";", "|", "}")):
            chain_end = -1
        elif kind == "op" and text == "&":
            j = start - 1
            while j >= 0 and command[j].isspace():
                j -= 1
            if j >= 0 and command[j] in "<>":
                continue
            if chain_end >= 0:
                rewrites.append((chain_end, start))
            chain_end = -1

    result = command
    for chain_end, amp_pos in reversed(rewrites):
        insert_pos = chain_end
        while insert_pos < amp_pos and result[insert_pos].isspace():
            insert_pos += 1
        suffix = result[amp_pos + 1 :]
        tail = suffix.lstrip(" \t")
        needs_separator = bool(tail) and (tail[0] not in ";\n&|)}" or tail.startswith("&>"))
        separator = " ;" if needs_separator else ""
        result = result[:insert_pos] + "{ " + result[insert_pos:amp_pos] + "& }" + separator + suffix
    return result


_rewrite_compound_bg = rewrite_compound_background


# ── Bash session snapshot & CWD marker builders ──────────────────────────────


def cwd_marker(session_id: str) -> str:
    return f"__HERMES_CWD_{session_id}__"


def cwd_fallback_marker(session_id: str) -> str:
    return f"__HERMES_CWDFB_{session_id}__"


def pipe_marker(session_id: str) -> str:
    return f"__HERMES_PIPE_{session_id}__"


def cd_with_fallback(quoted_cwd: str, fallback_marker: str) -> str:
    """Build wrapper ``cd`` that walks up to the nearest usable ancestor when *fallback_marker* is set."""
    if not fallback_marker:
        return f"builtin cd -- {quoted_cwd} || exit 126"
    return (
        f"builtin cd -- {quoted_cwd} 2>/dev/null || {{ __hermes_d={quoted_cwd}\n"
        'while [ -n "$__hermes_d" ] && ! builtin cd -- "$__hermes_d" 2>/dev/null; do\n'
        '  case $__hermes_d in /*/*|[!/]*/*) __hermes_d=${__hermes_d%/*};; /?*) __hermes_d=/;; *) __hermes_d=;; esac\n'
        "done\n"
        '[ -n "$__hermes_d" ] || builtin cd -- "$HOME" 2>/dev/null || builtin cd / || exit 126\n'
        f"printf '\\n{fallback_marker}%s{fallback_marker}\\n' \"$(pwd -P)\"; }}"
    )


def _can_capture_pipestatus(command: str) -> bool:
    return "<<" not in command and not command.endswith("\\")


def _eval_capturing_pipestatus(escaped: str) -> str:
    return f"eval '{escaped}\n\n__hermes_rc=$? __hermes_ps=(\"${{PIPESTATUS[@]}}\"); (exit $__hermes_rc) && :'"


def _export_dump_snippet(tmp_path: str, excluded_names: Iterable[str] = ()) -> str:
    safe_names = sorted({n for n in excluded_names if isinstance(n, str) and SHELL_ENV_NAME_RE.fullmatch(n)})
    extra_unset = "".join(f" {shlex.quote(n)}" for n in safe_names)
    return (
        "{ ( unset ${!HERMES_SESSION_*} AI_AGENT HERMES_AGENT"
        f"{extra_unset} 2>/dev/null; "
        "builtin export -n SHELLOPTS BASHOPTS 2>/dev/null; "
        "export -p; ) || true; } "
        f">| {tmp_path}"
    )


def wrap_command_script(
    command: str,
    *,
    quoted_cwd: str,
    quoted_snap: str,
    snap_tmp_template: str,
    snapshot_ready: bool,
    cwd_marker_str: str,
    pipe_marker_str: str = "",
    persist_env: bool = True,
    cwd_fallback_marker_str: str = "",
    excluded_names: Iterable[str] = (),
    reapply_env: Mapping[str, str] | None = None,
    preserve_env_names: Iterable[str] = (),
) -> str:
    """Build per-command bash wrapper: source snapshot, reapply explicit env, cd, run, dump, emit markers."""
    escaped = command.replace("'", "'\\''")
    capture = bool(pipe_marker_str) and _can_capture_pipestatus(command)
    parts: list[str] = []
    safe_preserve = sorted(
        {str(k) for k in preserve_env_names if isinstance(k, str) and SHELL_ENV_NAME_RE.fullmatch(k)}
    )
    if snapshot_ready:
        for idx, key in enumerate(safe_preserve):
            parts.append(
                f'if [ "${{{key}+x}}" = x ]; then __hermes_pres_{idx}="${{{key}}}"; '
                f"__hermes_pres_set_{idx}=1; else __hermes_pres_set_{idx}=0; fi"
            )
        parts.append(f"source {quoted_snap} >/dev/null 2>&1 || true")
        for idx, key in enumerate(safe_preserve):
            parts.append(
                f'if [ "$__hermes_pres_set_{idx}" = 1 ]; then export {key}="$__hermes_pres_{idx}"; fi; '
                f"unset __hermes_pres_{idx} __hermes_pres_set_{idx}"
            )
    if reapply_env:
        for key, value in sorted(reapply_env.items()):
            if SHELL_ENV_NAME_RE.fullmatch(key):
                parts.append(f"export {key}={shlex.quote(value)}")
    run = _eval_capturing_pipestatus(escaped) if capture else f"eval '{escaped}'"
    parts += [
        'export GIT_PAGER="${GIT_PAGER:-cat}" PAGER="${PAGER:-cat}"',
        cd_with_fallback(quoted_cwd, cwd_fallback_marker_str),
        run,
        "__hermes_ec=$?",
        "umask 077",
    ]
    if persist_env and quoted_snap:
        dump = _export_dump_snippet(_SNAP_TMP, excluded_names)
        parts.append(
            f"__hermes_snap_tmp=$(mktemp {snap_tmp_template}) && "
            f"{{ {dump} && mv -f {_SNAP_TMP} {quoted_snap}; }} "
            f"2>/dev/null || rm -f {_SNAP_TMP} 2>/dev/null || true"
        )
    if capture:
        parts.append(f"printf '\\n{pipe_marker_str}%s{pipe_marker_str}\\n' \"${{__hermes_ps[*]-}}\"")
    parts += [
        f"printf '\\n{cwd_marker_str}%s{cwd_marker_str}\\n' \"$(pwd -P)\"",
        "exit $__hermes_ec",
    ]
    return "\n".join(parts)


def split_cwd_marker(output: str, marker: str) -> tuple[str | None, str] | None:
    """Locate and strip the last ``marker<value>marker`` line in *output*."""
    if not marker or not output:
        return None
    last = output.rfind(marker)
    if last == -1:
        return None
    search_start = max(0, last - 4096)
    first = output.rfind(marker, search_start, last)
    if first == -1 or first == last:
        return None
    value = output[first + len(marker) : last] or None
    line_start = output.rfind("\n", 0, first)
    if line_start == -1:
        line_start = first
    line_end = output.find("\n", last + len(marker))
    line_end = line_end + 1 if line_end != -1 else len(output)
    return value, output[:line_start] + output[line_end:]


# ── Per-instance foreground process tracker ──────────────────────────────────


class ForegroundTracker:
    """Thread-safe, per-backend-instance tracker of in-flight foreground processes."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._live: dict[int, ProcessHandle] = {}
        self._closed = False
        self._spawns_in_flight = 0
        self._cleanup_epoch = 0

    def enter_spawn(self) -> int | None:
        with self._cond:
            if self._closed:
                return None
            self._spawns_in_flight += 1
            return self._cleanup_epoch

    def leave_spawn(self, spawned: ProcessHandle | None, entered_epoch: int) -> str:
        with self._cond:
            self._spawns_in_flight = max(0, self._spawns_in_flight - 1)
            if spawned is not None:
                self._live[id(spawned)] = spawned
            self._cond.notify_all()
            if spawned is None:
                return ""
            if self._closed:
                return "force"
            return "graceful" if self._cleanup_epoch > entered_epoch else ""

    def unregister(self, spawned: ProcessHandle) -> None:
        with self._cond:
            self._live.pop(id(spawned), None)

    def kill_all(
        self,
        kill_fn: Callable[[ProcessHandle], None],
        force_kill_fn: Callable[[ProcessHandle], None] | None = None,
        *,
        close: bool = False,
        wait_in_flight_s: float = 0.5,
    ) -> int:
        """Kill every in-flight foreground command tracked by this backend instance."""
        fn = (force_kill_fn or kill_fn) if close else kill_fn
        killed: set[int] = set()
        deadline = time.monotonic() + max(0.0, wait_in_flight_s)

        with self._cond:
            if close:
                self._closed = True
            self._cleanup_epoch += 1
            while True:
                pending = [(k, p) for k, p in self._live.items() if k not in killed]
                if pending:
                    for key, _ in pending:
                        killed.add(key)
                    break
                if self._spawns_in_flight == 0 or time.monotonic() >= deadline:
                    return len(killed)
                self._cond.wait(timeout=max(0.0, deadline - time.monotonic()))

        for _, proc in pending:
            with contextlib.suppress(Exception):
                fn(proc)

        # Drain any spawns that finished registering while we were signalling.
        while True:
            with self._cond:
                more = [(k, p) for k, p in self._live.items() if k not in killed]
                if more:
                    for key, _ in more:
                        killed.add(key)
                elif self._spawns_in_flight == 0 or time.monotonic() >= deadline:
                    return len(killed)
                else:
                    self._cond.wait(timeout=max(0.0, deadline - time.monotonic()))
                    continue
            for _, proc in more:
                with contextlib.suppress(Exception):
                    fn(proc)


# ── Interrupt-token bridge ───────────────────────────────────────────────────


def is_token_interrupted(token: Any) -> bool:
    """Check an :class:`InterruptToken`, ``threading.Event``, callable, or bound ``RunContext``."""
    if token is None:
        ctx = current_run_context()
        token = ctx.interrupt_token if ctx is not None else None
    if token is None:
        return False
    is_set = getattr(token, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    is_int = getattr(token, "is_interrupted", None)
    if callable(is_int):
        return bool(is_int())
    if isinstance(is_int, bool):
        return is_int
    if callable(token):
        return bool(token())
    return False


# ── Background process handle ────────────────────────────────────────────────


@dataclass
class BackgroundProcessHandle:
    """Handle to a background process spawned through a :class:`TerminalBackend`."""

    process_id: str
    command: str
    backend_name: str
    pid: int | None = None
    cwd: str | None = None
    started_at: float = 0.0
    use_pty: bool = False
    owner_task_id: str = ""
    session_key: str = ""
    _registry: ProcessRegistry | None = field(default=None, repr=False, compare=False)

    @property
    def id(self) -> str:
        """Alias for :attr:`process_id`."""
        return self.process_id

    def poll(self) -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.poll(self.process_id)

    def read_log(self, *, offset: int | None = None, limit: int = 200) -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.read_log(self.process_id, offset=offset, limit=limit)

    def wait(self, *, timeout: float | None = None, interrupt_token: Any = None) -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.wait(self.process_id, timeout=timeout, interrupt_token=interrupt_token)

    def write_stdin(self, data: str) -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.write_stdin(self.process_id, data)

    def submit_stdin(self, data: str = "") -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.submit_stdin(self.process_id, data)

    def close_stdin(self) -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.close_stdin(self.process_id)

    def kill(self, *, source: str = "process.kill") -> dict[str, Any]:
        if self._registry is None:
            raise RuntimeError("BackgroundProcessHandle is not bound to a ProcessRegistry")
        return self._registry.kill_process(self.process_id, source=source)


# ── TerminalBackend ABC ──────────────────────────────────────────────────────


class TerminalBackend(ABC):
    """Abstract base class for all ``hermes-core`` terminal execution backends.

    Structurally satisfies :class:`hermes_core.runtime.protocols.TerminalBackend`.
    Uses Hermes's spawn-per-call model with optional session-env snapshots,
    persistent CWD tracking via in-band markers, bounded 40/60 output capture,
    cooperative interrupt checking, and per-instance foreground tracking.
    """

    is_local: bool = False
    uses_host_filesystem: bool = False
    is_ephemeral_sandbox: bool = False
    _injects_env_via_process: bool = False

    def __init__(
        self,
        *,
        cwd: str,
        timeout: float = 120.0,
        max_output_chars: int = 50_000,
        env: Mapping[str, str] | None = None,
        persist_env: bool = True,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        self.cwd = cwd
        self.timeout = float(timeout)
        self.max_output_chars = max(1, int(max_output_chars))
        self.env: dict[str, str] = {str(k): str(v) for k, v in (env or {}).items()}
        self._persist_env = bool(persist_env)
        self._process_registry = process_registry

        self._session_id = uuid.uuid4().hex[:12]
        self._cwd_marker = cwd_marker(self._session_id)
        self._pipe_marker = pipe_marker(self._session_id)
        self._cwd_fallback_marker = cwd_fallback_marker(self._session_id)
        self._snapshot_ready = False
        self._prefer_nonlogin = False
        self._state_lock = threading.Lock()
        self._foreground = ForegroundTracker()
        self._snapshot_path: str | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier (e.g. ``'local'`` or a custom registered sandbox name)."""

    def get_temp_dir(self) -> str:
        """Return the writable temp directory inside this backend's execution target."""
        return "/tmp"

    def _ensure_snapshot_path(self) -> str:
        if self._snapshot_path is None:
            temp_dir = self.get_temp_dir().rstrip("/") or "/"
            self._snapshot_path = f"{temp_dir}/hermes-snap-{self._session_id}.sh"
        return self._snapshot_path

    @staticmethod
    def _make_clone_session_id(task_id: str) -> str:
        safe = sanitize_task_id_for_path(task_id) if task_id else "subagent"
        return f"{safe}-{uuid.uuid4().hex[:6]}"

    def _apply_session_id(self, session_id: str) -> None:
        self._session_id = session_id
        self._cwd_marker = cwd_marker(session_id)
        self._pipe_marker = pipe_marker(session_id)
        self._cwd_fallback_marker = cwd_fallback_marker(session_id)
        self._snapshot_path = None
        self._snapshot_ready = False

    def clone_for_subagent(self, task_id: str) -> TerminalBackend:
        """Return an isolated handle for a concurrent subagent with independent CWD and env snapshot.

        Concrete backends (such as :class:`LocalTerminalBackend` and custom sandbox
        backends) override this to return an isolated clone sharing the underlying
        execution target and process registry without mutating the parent.
        """
        return self

    def _snapshot_excluded_env_names(self) -> Iterable[str]:
        return ()

    @abstractmethod
    def _run_bash(
        self,
        cmd_string: str,
        *,
        login: bool = False,
        timeout: float = 120.0,
        stdin_data: str | None = None,
        env_override: Mapping[str, str] | None = None,
    ) -> ProcessHandle:
        """Spawn a bash process running *cmd_string* and return a :class:`ProcessHandle`."""

    @abstractmethod
    def cleanup(self) -> None:
        """Release all backend-owned resources (containers, connections, temp files)."""

    def __enter__(self) -> TerminalBackend:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.cleanup()

    # ── Quoting & path helpers ───────────────────────────────────────────────

    @staticmethod
    def _quote_cwd_for_cd(cwd: str) -> str:
        if cwd == "~":
            return cwd
        if cwd == "~/":
            return "$HOME"
        if cwd.startswith("~/"):
            return f"$HOME/{shlex.quote(cwd[2:])}"
        return shlex.quote(cwd)

    def _quote_shell_path(self, path: str) -> str:
        return shlex.quote(path)

    def _usable_cwd(self, cwd: str) -> tuple[str, dict[str, str] | None]:
        return cwd, None

    def _before_execute(self) -> None:
        """Subclass hook invoked before every command."""

    def _should_use_login_shell(self) -> bool:
        """Whether commands without a snapshot should invoke ``bash -l``."""
        return not self._snapshot_ready and not self._prefer_nonlogin

    def _wrap_command(
        self,
        command: str,
        cwd: str,
        *,
        cwd_fallback: bool = False,
        reapply_env: Mapping[str, str] | None = None,
        preserve_env_names: Iterable[str] = (),
        extra_excluded_names: Iterable[str] = (),
    ) -> str:
        snap = self._ensure_snapshot_path() if self._persist_env else ""
        excluded = (*self._snapshot_excluded_env_names(), *extra_excluded_names)
        return wrap_command_script(
            command,
            quoted_cwd=self._quote_cwd_for_cd(cwd),
            quoted_snap=self._quote_shell_path(snap) if snap else "",
            snap_tmp_template=self._quote_shell_path(snap + _SNAP_TMP_SUFFIX) if snap else "",
            snapshot_ready=self._snapshot_ready and bool(snap),
            cwd_marker_str=self._cwd_marker,
            pipe_marker_str=self._pipe_marker,
            persist_env=self._persist_env,
            cwd_fallback_marker_str=self._cwd_fallback_marker if cwd_fallback else "",
            excluded_names=excluded,
            reapply_env=reapply_env,
            preserve_env_names=preserve_env_names,
        )

    # ── Process termination hooks ────────────────────────────────────────────

    def _kill_process(self, proc: ProcessHandle) -> None:
        """Terminate a foreground process (subclasses override for process-group/remote kill)."""
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            proc.kill()

    def _force_kill_process(self, proc: ProcessHandle) -> None:
        """Force-kill without grace wait."""
        self._kill_process(proc)

    # ── Foreground execution & wait loop ─────────────────────────────────────

    def execute(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
        interrupt_token: Any = None,
        max_output_chars: int | None = None,
        stdin_data: str | None = None,
        bounded_capture: bool = True,
        allow_cwd_fallback: bool = False,
        rewrite_compound_background: bool = True,
        on_activity: Callable[[str], None] | None = None,
    ) -> CommandResult:
        """Execute a foreground shell command and return a normalized :class:`CommandResult`."""
        self._before_execute()
        started = time.monotonic()

        if is_token_interrupted(interrupt_token):
            return CommandResult(
                stdout="",
                stderr="",
                output="[Command interrupted]",
                exit_code=130,
                interrupted=True,
                duration_ms=0.0,
                cwd=self.cwd,
            )

        exec_command = _rewrite_compound_bg(command) if rewrite_compound_background else command
        effective_timeout = float(self.timeout if timeout is None else timeout)
        if effective_timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {effective_timeout}")
        effective_max_chars = (
            max(1, int(max_output_chars))
            if max_output_chars is not None
            else self.max_output_chars
        )

        with self._state_lock:
            base_cwd = self.cwd
        requested_cwd = cwd or base_cwd
        effective_cwd, _cwd_fallback = (
            self._usable_cwd(requested_cwd) if allow_cwd_fallback else (requested_cwd, None)
        )
        moves_session = allow_cwd_fallback or not cwd or cwd == base_cwd

        merged_override: dict[str, str] | None = None
        if env:
            merged_override = {str(k): str(v) for k, v in env.items()}

        reapply = {**self.env, **(merged_override or {})} if (self.env or merged_override) else None
        if self._snapshot_ready and reapply:
            if self._injects_env_via_process:
                reapply_arg = None
                preserve_names: Iterable[str] = tuple(reapply.keys())
            else:
                reapply_arg = reapply
                preserve_names = ()
        else:
            reapply_arg = None
            preserve_names = ()
        wrapped = self._wrap_command(
            exec_command,
            effective_cwd,
            cwd_fallback=allow_cwd_fallback,
            reapply_env=reapply_arg,
            preserve_env_names=preserve_names,
            extra_excluded_names=tuple(merged_override.keys()) if (merged_override and self._injects_env_via_process) else (),
        )
        login = self._should_use_login_shell()

        entered_epoch = self._foreground.enter_spawn()
        if entered_epoch is None:
            return CommandResult(
                stdout="",
                stderr="",
                output="[Backend is closed: command not started]",
                exit_code=130,
                interrupted=True,
                duration_ms=(time.monotonic() - started) * 1000.0,
                cwd=base_cwd,
            )

        spawned: ProcessHandle | None = None
        kill_mode = ""
        try:
            spawned = self._run_bash(
                wrapped,
                login=login,
                timeout=effective_timeout,
                stdin_data=stdin_data,
                env_override=merged_override,
            )
        finally:
            kill_mode = self._foreground.leave_spawn(spawned, entered_epoch)

        assert spawned is not None
        try:
            if kill_mode == "force":
                with contextlib.suppress(Exception):
                    self._force_kill_process(spawned)
            elif kill_mode == "graceful":
                with contextlib.suppress(Exception):
                    self._kill_process(spawned)

            result = self._wait_for_process(
                spawned,
                timeout=effective_timeout,
                bounded_capture=bounded_capture,
                max_output_chars=effective_max_chars,
                interrupt_token=interrupt_token,
                control_marker=self._cwd_fallback_marker if allow_cwd_fallback else "",
                started_monotonic=started,
                on_activity=on_activity,
            )
        finally:
            self._foreground.unregister(spawned)

        if result.cwd and moves_session:
            with self._state_lock:
                self.cwd = result.cwd
        if self._persist_env and not self._snapshot_ready and result.exit_code == 0 and not result.timed_out and not result.interrupted:
            snap = self._ensure_snapshot_path()
            if self.is_local and os.path.isfile(snap):
                self._snapshot_ready = True
            elif not self.is_local:
                self._snapshot_ready = True
        return result

    def _parse_observed_cwd(self, raw_cwd: str | None) -> str | None:
        return raw_cwd or None

    def _wait_for_process(
        self,
        proc: ProcessHandle,
        *,
        timeout: float = 120.0,
        bounded_capture: bool = True,
        max_output_chars: int | None = None,
        interrupt_token: Any = None,
        control_marker: str = "",
        started_monotonic: float | None = None,
        on_activity: Callable[[str], None] | None = None,
    ) -> CommandResult:
        """Poll *proc* with concurrent stream draining, timeout enforcement, and interrupt checks."""
        start_time = started_monotonic if started_monotonic is not None else time.monotonic()
        cap = (
            max(1, int(max_output_chars or self.max_output_chars))
            if bounded_capture
            else _UNBOUNDED_CAPTURE_CHARS
        )
        trailing = (self._pipe_marker, self._cwd_marker)
        stdout_col = BoundedOutputCollector(cap, control_marker=control_marker, trailing_markers=trailing)
        stderr_col = BoundedOutputCollector(cap)
        combined_col = BoundedOutputCollector(cap, control_marker=control_marker, trailing_markers=trailing)

        drain_stop = threading.Event()
        drain_thread = threading.Thread(
            target=drain_process_streams,
            args=(proc, stdout_col, stderr_col, combined_col, drain_stop),
            daemon=True,
            name="hermes-stream-drain",
        )
        drain_thread.start()

        deadline = time.monotonic() + timeout
        last_activity = time.monotonic()

        def _kill_and_join() -> None:
            drain_stop.set()
            self._kill_process(proc)
            stdin = getattr(proc, "stdin", None)
            if stdin is not None:
                with contextlib.suppress(Exception):
                    stdin.close()
            drain_thread.join(timeout=2.0)
            if not drain_thread.is_alive():
                self._close_proc_pipes(proc)
            stdin_thread = getattr(proc, "_hermes_stdin_thread", None)
            if stdin_thread is not None:
                stdin_thread.join(timeout=2.0)

        try:
            poll_sleep = 0.002
            fast_until = time.monotonic() + 0.05
            while proc.poll() is None:
                if is_token_interrupted(interrupt_token):
                    _kill_and_join()
                    return self._assemble_result(
                        stdout_col,
                        stderr_col,
                        combined_col,
                        exit_code=130,
                        timed_out=False,
                        interrupted=True,
                        suffix="\n[Command interrupted]",
                        start_time=start_time,
                    )
                now = time.monotonic()
                if now > deadline:
                    _kill_and_join()
                    timeout_label = int(timeout) if float(timeout).is_integer() else round(timeout, 2)
                    return self._assemble_result(
                        stdout_col,
                        stderr_col,
                        combined_col,
                        exit_code=124,
                        timed_out=True,
                        interrupted=False,
                        suffix=f"\n[Command timed out after {timeout_label}s]",
                        start_time=start_time,
                    )
                if on_activity is not None and (now - last_activity) >= 10.0:
                    last_activity = now
                    with contextlib.suppress(Exception):
                        on_activity(f"terminal command running ({int(now - start_time)}s elapsed)")
                time.sleep(poll_sleep)
                if poll_sleep < 0.05 and time.monotonic() >= fast_until:
                    poll_sleep = min(poll_sleep * 1.5, 0.05)
        except (KeyboardInterrupt, SystemExit):
            with contextlib.suppress(Exception):
                _kill_and_join()
            raise

        drain_thread.join(timeout=2.0)
        if drain_thread.is_alive():
            drain_stop.set()
            drain_thread.join(timeout=0.5)
        if not drain_thread.is_alive():
            self._close_proc_pipes(proc)

        stdin_thread = getattr(proc, "_hermes_stdin_thread", None)
        if stdin_thread is not None:
            stdin_thread.join(timeout=5.0)
        stdin = getattr(proc, "stdin", None)
        if stdin is not None:
            with contextlib.suppress(Exception):
                stdin.close()

        stdin_errors = getattr(proc, "_hermes_stdin_errors", None)
        stdin_suffix = f"\n[stdin write failed: {stdin_errors[0]}]" if stdin_errors else ""
        exit_code = int(proc.returncode) if proc.returncode is not None else 0
        return self._assemble_result(
            stdout_col,
            stderr_col,
            combined_col,
            exit_code=exit_code,
            timed_out=False,
            interrupted=False,
            suffix=stdin_suffix,
            start_time=start_time,
        )

    @staticmethod
    def _close_proc_pipes(proc: ProcessHandle) -> None:
        for attr in ("stdout", "stderr"):
            stream = getattr(proc, attr, None)
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()

    def _assemble_result(
        self,
        stdout_col: BoundedOutputCollector,
        stderr_col: BoundedOutputCollector,
        combined_col: BoundedOutputCollector,
        *,
        exit_code: int,
        timed_out: bool,
        interrupted: bool,
        suffix: str,
        start_time: float,
    ) -> CommandResult:
        stdout_text = stdout_col.render(final=True)
        stderr_text = stderr_col.render(final=True)
        output_text = combined_col.render(suffix=suffix, final=True)
        if (timed_out or interrupted) and combined_col.total_chars == 0:
            output_text = output_text.lstrip("\n")

        # Extract observed CWD from collector control_lines (preferred) or fallback split.
        observed_cwd = stdout_col.control_lines.get(self._cwd_marker) or combined_col.control_lines.get(
            self._cwd_marker
        )
        if observed_cwd is None:
            if split := split_cwd_marker(stdout_text, self._cwd_marker):
                observed_cwd, stdout_text = split
            if split := split_cwd_marker(output_text, self._cwd_marker):
                observed_cwd = observed_cwd or split[0]
                output_text = split[1]
        if split := split_cwd_marker(stdout_text, self._pipe_marker):
            stdout_text = split[1]
        if split := split_cwd_marker(output_text, self._pipe_marker):
            output_text = split[1]

        parsed_cwd = self._parse_observed_cwd(observed_cwd)
        truncated = combined_col.truncated or stdout_col.truncated or stderr_col.truncated
        duration_ms = round((time.monotonic() - start_time) * 1000.0, 3)

        return CommandResult(
            stdout=stdout_text,
            stderr=stderr_text,
            output=output_text,
            exit_code=exit_code,
            timed_out=timed_out,
            interrupted=interrupted,
            truncated=truncated,
            duration_ms=duration_ms,
            cwd=parsed_cwd or self.cwd,
        )

    # ── Background process API ───────────────────────────────────────────────

    def _get_or_create_registry(self) -> ProcessRegistry:
        if self._process_registry is None:
            from hermes_core.terminal_backends.process_registry import ProcessRegistry

            self._process_registry = ProcessRegistry()
        return self._process_registry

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
        """Start a background command inside this backend and return its handle."""
        registry = self._get_or_create_registry()
        session = registry.spawn_via_env(
            self,
            command,
            cwd=cwd or self.cwd,
            env_vars=dict(env) if env else None,
            owner_task_id=owner_task_id,
            session_key=session_key,
            persist_on_release=persist_on_release,
        )
        return BackgroundProcessHandle(
            process_id=session.id,
            command=session.command,
            backend_name=self.name,
            pid=session.pid,
            cwd=session.cwd,
            started_at=session.started_at,
            use_pty=False,
            owner_task_id=session.owner_task_id,
            session_key=session.session_key,
            _registry=registry,
        )
