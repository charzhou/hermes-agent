"""Programmatic Python execution tool (``execute_code``) with an authenticated local tool bridge.

Harvested from Hermes's ``tools/code_execution_tool.py`` and ``tools/code_execution_rpc.py``:
- Runs user/model Python scripts in an isolated child interpreter with a minimal
  clean environment (ZERO host secret leakage, ZERO ``os.environ`` reads, ZERO
  ``~/.hermes`` disk writes — all scratch files live in a private ephemeral temp dir).
- Exposes a local UDS (or loopback TCP fallback on Windows / long temp paths)
  JSON-line RPC bridge authenticated by a per-call 256-bit constant-time token.
- Child scripts import ``hermes_tools`` to invoke ONLY the intersection of
  ``SANDBOX_ALLOWED_TOOLS`` with the session's enabled tools; every nested tool call
  dispatches back through ``ToolExecutor`` so hooks, approvals, workspace guards,
  and secret redaction apply uniformly.
- Enforces call budget (default 50), wall-clock timeout, ``InterruptToken`` polling,
  parent-first process-tree teardown, and bounded stdout/stderr capture.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from hermes_core.approval.gate import ApprovalGate
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.subprocess_compat import (
    IS_WINDOWS,
    terminate_process_tree,
    windows_hide_flags,
)
from hermes_core.terminal_backends.base import (
    BoundedOutputCollector,
    drain_process_streams,
)
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

logger = logging.getLogger(__name__)

SANDBOX_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"read_file", "write_file", "patch", "search_files", "terminal"}
)

DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 300
DEFAULT_MAX_TOOL_CALLS = 50
MAX_STDOUT_CHARS = 50_000
MAX_STDERR_CHARS = 10_000
_MAX_RPC_LINE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap per RPC frame

_TOOL_SIGNATURES: dict[str, str] = {
    "read_file": "read_file(path: str, offset: int = 1, limit: int = 500) -> dict",
    "write_file": "write_file(path: str, content: str) -> dict",
    "patch": "patch(path: str = '', old_string: str = '', new_string: str = '', replace_all: bool = False, mode: str = 'replace', patch_text: str = '') -> dict",
    "search_files": "search_files(pattern: str, target: str = 'content', path: str = '.', file_glob: str = None, output_mode: str = 'content', limit: int = 50) -> dict",
    "terminal": "terminal(command: str, timeout: int = None, workdir: str = None) -> dict",
}


def build_execute_code_schema(
    enabled_sandbox_tools: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Build the ``execute_code`` tool schema advertising ONLY *enabled_sandbox_tools*."""
    if enabled_sandbox_tools is None:
        tools_section = (
            "Pure Python standard library execution plus helper utilities "
            "(`json_parse`, `shell_quote`, `retry`) from `hermes_tools`."
        )
    else:
        allowed = sorted(SANDBOX_ALLOWED_TOOLS & set(enabled_sandbox_tools))
        if allowed:
            sigs = "\n".join(f"  - { _TOOL_SIGNATURES[t] }" for t in allowed)
            tools_section = (
                "Available functions in `from hermes_tools import ...`:\n"
                f"{sigs}\n"
                "  - Utility helpers: `json_parse(text)`, `shell_quote(text)`, `retry(fn, max_attempts=3)`"
            )
        else:
            tools_section = (
                "No workspace tool bridges are enabled in this session; Python standard library "
                "and `hermes_tools` helpers (`json_parse`, `shell_quote`, `retry`) are available."
            )

    description = (
        "Run a Python 3 script in an isolated subprocess to chain multiple tool calls, "
        "filter or aggregate large data in memory, and print only the concise final result.\n\n"
        f"{tools_section}\n\n"
        "Only stdout printed by your script is returned to you (bounded to 50KB). "
        "Prefer this for multi-step loops, batch file transforms, or data reduction."
    )
    return {
        "name": "execute_code",
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python 3 source code to execute. Use print() to return results.",
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        f"Optional timeout in seconds (default {DEFAULT_TIMEOUT_SECONDS}, "
                        f"max {MAX_TIMEOUT_SECONDS})."
                    ),
                },
            },
            "required": ["code"],
        },
    }


EXECUTE_CODE_SCHEMA: dict[str, Any] = build_execute_code_schema(None)


def _generate_hermes_tools_stub(
    transport: str,
    addr: str,
    token: str,
    allowed_tools: list[str],
) -> str:
    """Generate ephemeral ``hermes_tools.py`` imported by the child Python script."""
    fn_blocks: list[str] = []
    if "read_file" in allowed_tools:
        fn_blocks.append(
            """
def read_file(path, offset=1, limit=500):
    return _rpc_call("read_file", {"path": path, "offset": offset, "limit": limit})
"""
        )
    if "write_file" in allowed_tools:
        fn_blocks.append(
            """
def write_file(path, content):
    return _rpc_call("write_file", {"path": path, "content": content})
"""
        )
    if "patch" in allowed_tools:
        fn_blocks.append(
            """
def patch(path="", old_string="", new_string="", replace_all=False, mode="replace", patch_text=""):
    args = {"mode": mode}
    if mode == "patch":
        args["patch"] = patch_text
    else:
        args.update({"path": path, "old_string": old_string, "new_string": new_string, "replace_all": replace_all})
    return _rpc_call("patch", args)
"""
        )
    if "search_files" in allowed_tools:
        fn_blocks.append(
            """
def search_files(pattern, target="content", path=".", file_glob=None, output_mode="content", limit=50):
    args = {"pattern": pattern, "target": target, "path": path, "output_mode": output_mode, "limit": limit}
    if file_glob is not None:
        args["file_glob"] = file_glob
    return _rpc_call("search_files", args)
"""
        )
    if "terminal" in allowed_tools:
        fn_blocks.append(
            """
def terminal(command, timeout=None, workdir=None):
    args = {"command": command}
    if timeout is not None:
        args["timeout"] = timeout
    if workdir is not None:
        args["workdir"] = workdir
    return _rpc_call("terminal", args)
"""
        )

    header = f'''"""Ephemeral RPC tool bridge for execute_code."""
import json
import shlex
import socket
import time

_TRANSPORT = {transport!r}
_ADDR = {addr!r}
_TOKEN = {token!r}


def _rpc_call(tool_name, args):
    payload = json.dumps({{"token": _TOKEN, "tool": tool_name, "args": args}}, ensure_ascii=False) + "\\n"
    if _TRANSPORT == "uds":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(_ADDR)
    else:
        host, port_str = _ADDR.rsplit(":", 1)
        sock = socket.create_connection((host, int(port_str)), timeout=300.0)
    try:
        sock.sendall(payload.encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        sock.close()
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        return {{"error": "Empty response from RPC tool bridge"}}
    resp = json.loads(raw)
    if resp.get("error"):
        return {{"error": resp["error"]}}
    result = resp.get("result")
    if isinstance(result, str):
        try:
            return json.loads(result)
        except ValueError:
            return {{"result": result}}
    return result


def json_parse(text):
    return json.loads(text) if isinstance(text, str) else text


def shell_quote(text):
    return shlex.quote(str(text))


def retry(fn, max_attempts=3, delay=0.5):
    last_exc = None
    for attempt in range(max(1, int(max_attempts))):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(delay)
    raise last_exc
'''
    return header + "".join(fn_blocks)


class _ToolRpcServer:
    """Single-execution authenticated local RPC server bridging child tool calls."""

    def __init__(
        self,
        *,
        tmp_dir: str,
        token: str,
        allowed_tools: frozenset[str],
        max_calls: int,
        ctx: ToolExecutionContext,
    ) -> None:
        self._tmp_dir = tmp_dir
        self._token = token
        self._allowed_tools = allowed_tools
        self._max_calls = max(1, int(max_calls))
        self._ctx = ctx
        self._lock = threading.Lock()
        self.call_count = 0
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._active_conn: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self.transport = "tcp"
        self.addr = ""

    def start(self) -> tuple[str, str]:
        sock_path = os.path.join(self._tmp_dir, "rpc.sock")
        use_uds = (
            not IS_WINDOWS
            and hasattr(socket, "AF_UNIX")
            and len(sock_path.encode("utf-8")) < 96
        )
        if use_uds:
            srv: Optional[socket.socket] = None
            try:
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                srv.bind(sock_path)
                os.chmod(sock_path, 0o600)
                srv.listen(8)
                srv.settimeout(0.25)
                self._sock = srv
                self.transport = "uds"
                self.addr = sock_path
            except OSError:
                if srv is not None:
                    with contextlib.suppress(OSError):
                        srv.close()
                use_uds = False

        if not use_uds:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", 0))
                port = srv.getsockname()[1]
                srv.listen(8)
                srv.settimeout(0.25)
                self._sock = srv
                self.transport = "tcp"
                self.addr = f"127.0.0.1:{port}"
            except BaseException:
                with contextlib.suppress(OSError):
                    srv.close()
                raise

        self._thread = threading.Thread(
            target=self._serve_loop,
            name="hermes-code-exec-rpc",
            daemon=True,
        )
        self._thread.start()
        return self.transport, self.addr

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
        with self._lock:
            active_conn = self._active_conn
        if active_conn is not None:
            with contextlib.suppress(OSError):
                active_conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                active_conn.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self._active_conn = conn
            try:
                with conn:
                    self._handle_connection(conn)
            finally:
                with self._lock:
                    if self._active_conn is conn:
                        self._active_conn = None

    def _handle_connection(self, conn: socket.socket) -> None:
        conn.settimeout(30.0)
        buf = bytearray()
        try:
            while len(buf) < _MAX_RPC_LINE_BYTES:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
        except OSError:
            return

        line = bytes(buf).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        response = self._dispatch_request(line)
        payload = (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
        with contextlib.suppress(OSError):
            conn.sendall(payload)

    def _dispatch_request(self, raw_line: str) -> dict[str, Any]:
        try:
            req = json.loads(raw_line)
        except ValueError as exc:
            return {"error": f"Malformed RPC request JSON: {exc}"}
        if not isinstance(req, Mapping):
            return {"error": "RPC request must be a JSON object."}

        token = req.get("token")
        if not isinstance(token, str) or not secrets.compare_digest(token, self._token):
            return {"error": "Unauthorized RPC request."}

        if self._ctx.interrupt_token is not None and self._ctx.interrupt_token.is_interrupted():
            return {"error": "Execution interrupted."}

        tool_name = str(req.get("tool") or "").strip()
        if tool_name not in self._allowed_tools:
            return {
                "error": (
                    f"Tool '{tool_name}' is not allowed inside execute_code. "
                    f"Allowed: {sorted(self._allowed_tools)}"
                )
            }

        with self._lock:
            if self.call_count >= self._max_calls:
                return {
                    "error": (
                        f"Maximum tool calls ({self._max_calls}) reached for this "
                        "execute_code invocation."
                    )
                }
            self.call_count += 1

        tool_args = req.get("args")
        if not isinstance(tool_args, Mapping):
            tool_args = {}

        if self._ctx.registry is None:
            return {"error": "ToolRegistry unavailable for execute_code RPC dispatch."}

        from hermes_core.tools.executor import ToolExecutor

        executor = ToolExecutor(self._ctx.registry)
        res = executor.execute(tool_name, dict(tool_args), ctx=self._ctx)
        return {"result": res}


def _build_child_env(tmp_dir: str) -> dict[str, str]:
    """Construct a minimal, secret-free environment without reading ``os.environ``."""
    py_dir = os.path.dirname(sys.executable)
    base_path = os.pathsep.join(p for p in (py_dir, os.defpath) if p)
    return {
        "PATH": base_path,
        "PYTHONPATH": tmp_dir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": tmp_dir,
        "TEMP": tmp_dir,
        "TMP": tmp_dir,
        "HOME": tmp_dir,
    }


def _resolve_allowed_sandbox_tools(ctx: ToolExecutionContext) -> frozenset[str]:
    if ctx.enabled_tools is not None:
        return SANDBOX_ALLOWED_TOOLS & ctx.enabled_tools
    if ctx.registry is not None:
        return SANDBOX_ALLOWED_TOOLS & set(ctx.registry.list_tool_names())
    return frozenset()


def _check_code_approval(code: str, ctx: ToolExecutionContext) -> Optional[str]:
    gate = ctx.approval_gate
    if gate is None and ctx.approval_handler is not None:
        gate = ApprovalGate(handler=ctx.approval_handler)
    if gate is None:
        return None
    check_fn = getattr(gate, "check_execute_code", None)
    if not callable(check_fn):
        return None
    res = check_fn(
        code,
        session_id=ctx.session_id,
        tool_name="execute_code",
        tool_call_id=ctx.tool_call_id,
        is_sandboxed=False,
    )
    if not res.approved:
        return tool_error(
            res.message or res.reason or "execute_code blocked by approval policy.",
            blocked=True,
            risk_level=res.risk_level.value,
        )
    return None


def _check_host_execution_allowed(ctx: ToolExecutionContext) -> Optional[str]:
    """Refuse unsandboxed host Python when a non-local terminal backend is active unless opted in."""
    backend = ctx.terminal_backend
    cfg_backend = (
        str(ctx.agent_config.terminal.backend or "").strip().lower()
        if ctx.agent_config is not None
        else ""
    )
    allow_host = bool(
        ctx.agent_config is not None
        and getattr(ctx.agent_config.terminal, "allow_host_code_execution", False)
    )

    non_local_name: Optional[str] = None
    if backend is not None:
        b_name = str(getattr(backend, "name", "") or "").strip().lower()
        is_local = getattr(backend, "is_local", None)
        if is_local is False or (b_name and b_name != "local"):
            non_local_name = b_name or type(backend).__name__
    elif cfg_backend and cfg_backend != "local":
        non_local_name = cfg_backend

    if non_local_name is not None and not allow_host:
        return tool_error(
            f"execute_code refused: active terminal backend '{non_local_name}' is non-local, "
            "so unsandboxed host Python execution is disabled by default. "
            "Set TerminalConfig(allow_host_code_execution=True) to explicitly opt in.",
            blocked=True,
        )
    return None


def execute_code_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Execute Python code in an isolated child process with an authenticated tool bridge."""
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return tool_error("'code' must be a non-empty Python script string.")

    eff_ctx = ctx if ctx is not None else ToolExecutionContext()

    if eff_ctx.interrupt_token is not None and eff_ctx.interrupt_token.is_interrupted():
        return tool_error("Execution interrupted.", interrupted=True)

    # Refuse unsandboxed host Python when a non-local terminal backend is active unless opted in.
    host_err = _check_host_execution_allowed(eff_ctx)
    if host_err is not None:
        return host_err

    # Approval check before spawning child Python interpreter.
    denied = _check_code_approval(code, eff_ctx)
    if denied is not None:
        return denied
    if eff_ctx.interrupt_token is not None and eff_ctx.interrupt_token.is_interrupted():
        return tool_error("Execution interrupted.", interrupted=True)

    raw_timeout = args.get("timeout")
    timeout = float(DEFAULT_TIMEOUT_SECONDS)
    if raw_timeout is not None:
        try:
            timeout = float(raw_timeout)
        except (TypeError, ValueError):
            return tool_error(f"Invalid timeout value: {raw_timeout!r}")
        if timeout <= 0:
            return tool_error("timeout must be a positive number.")
        timeout = min(timeout, float(MAX_TIMEOUT_SECONDS))

    allowed_tools = _resolve_allowed_sandbox_tools(eff_ctx)
    token = secrets.token_hex(32)
    started = time.monotonic()

    # Dedicated child InterruptToken for this execute_code invocation so timeout
    # or exit cancels any in-flight nested RPC tool calls (e.g. hermes_tools.terminal)
    # without cancelling the parent agent turn's InterruptToken.
    parent_token = eff_ctx.interrupt_token
    exec_token = (
        parent_token.create_child()
        if parent_token is not None and callable(getattr(parent_token, "create_child", None))
        else InterruptToken()
    )
    rpc_ctx = dataclasses.replace(eff_ctx, interrupt_token=exec_token)

    try:
        with tempfile.TemporaryDirectory(prefix="hermes_exec_") as tmp_dir:
            with contextlib.suppress(OSError):
                os.chmod(tmp_dir, 0o700)

            rpc = _ToolRpcServer(
                tmp_dir=tmp_dir,
                token=token,
                allowed_tools=allowed_tools,
                max_calls=DEFAULT_MAX_TOOL_CALLS,
                ctx=rpc_ctx,
            )
            transport, addr = rpc.start()
            proc: Optional[subprocess.Popen[bytes]] = None
            drain_stop = threading.Event()
            drain_thread: Optional[threading.Thread] = None
            try:
                stub_path = os.path.join(tmp_dir, "hermes_tools.py")
                with open(stub_path, "w", encoding="utf-8") as fh:
                    fh.write(
                        _generate_hermes_tools_stub(
                            transport, addr, token, sorted(allowed_tools)
                        )
                    )

                script_path = os.path.join(tmp_dir, "script.py")
                with open(script_path, "w", encoding="utf-8") as fh:
                    fh.write(code)

                run_cwd = (
                    eff_ctx.workspace_dir
                    if eff_ctx.workspace_dir and os.path.isdir(eff_ctx.workspace_dir)
                    else tmp_dir
                )
                popen_kwargs: dict[str, Any] = {
                    "cwd": run_cwd,
                    "env": _build_child_env(tmp_dir),
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                    "creationflags": windows_hide_flags(),
                }
                if not IS_WINDOWS:
                    popen_kwargs["start_new_session"] = True

                proc = subprocess.Popen([sys.executable, "-s", script_path], **popen_kwargs)
                stdout_col = BoundedOutputCollector(MAX_STDOUT_CHARS)
                stderr_col = BoundedOutputCollector(MAX_STDERR_CHARS)
                combined_col = BoundedOutputCollector(1)
                drain_thread = threading.Thread(
                    target=drain_process_streams,
                    args=(proc, stdout_col, stderr_col, combined_col, drain_stop),
                    name="hermes-code-exec-drain",
                    daemon=True,
                )
                drain_thread.start()

                timed_out = False
                interrupted = False
                deadline = time.monotonic() + timeout
                while proc.poll() is None:
                    if exec_token.is_interrupted() or (
                        parent_token is not None and parent_token.is_interrupted()
                    ):
                        interrupted = True
                        exec_token.trigger("execute_code interrupted", hard_cancel=True)
                        terminate_process_tree(proc.pid, grace_seconds=1.0)
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        exec_token.trigger("execute_code timed out", hard_cancel=True)
                        terminate_process_tree(proc.pid, grace_seconds=1.0)
                        break
                    time.sleep(0.02)

                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)

                if timed_out or interrupted:
                    drain_stop.set()
                drain_thread.join(timeout=1.5)
                if drain_thread.is_alive():
                    drain_stop.set()
                    drain_thread.join(timeout=0.5)

                stdout_text = stdout_col.render(final=True)
                stderr_text = stderr_col.render(final=True)
                exit_code = proc.returncode if proc.returncode is not None else -1
                duration_ms = round((time.monotonic() - started) * 1000.0, 3)

                if interrupted:
                    status = "interrupted"
                elif timed_out:
                    status = "timeout"
                elif exit_code == 0:
                    status = "success"
                else:
                    status = "error"

                payload: dict[str, Any] = {
                    "status": status,
                    "output": stdout_text,
                    "exit_code": exit_code,
                    "tool_calls_made": rpc.call_count,
                    "duration_ms": duration_ms,
                }
                if stderr_text:
                    payload["stderr"] = stderr_text
                if timed_out:
                    payload["error"] = f"Script timed out after {int(timeout)}s."
                elif interrupted:
                    payload["error"] = "Script execution interrupted."
                elif exit_code != 0 and not stderr_text:
                    payload["error"] = f"Script exited with non-zero status {exit_code}."
                return json.dumps(payload, ensure_ascii=False)
            finally:
                # Trigger child token BEFORE rpc.stop() so any in-flight nested RPC
                # call cancels immediately and rpc.stop() joins cleanly.
                exec_token.trigger("execute_code completed", hard_cancel=True)
                drain_stop.set()
                if drain_thread is not None and drain_thread.is_alive():
                    drain_thread.join(timeout=0.5)
                if proc is not None:
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None:
                            with contextlib.suppress(OSError, ValueError):
                                stream.close()
                rpc.stop()
    finally:
        if parent_token is not None and callable(getattr(parent_token, "detach_child", None)):
            parent_token.detach_child(exec_token)


def _code_exec_deadline_floor(args: dict[str, Any]) -> Optional[float]:
    raw = args.get("timeout")
    if raw is None:
        return float(DEFAULT_TIMEOUT_SECONDS) + 15.0
    try:
        return min(max(float(raw), 1.0), float(MAX_TIMEOUT_SECONDS)) + 15.0
    except (TypeError, ValueError):
        return None


def register_code_execution_tool(registry: ToolRegistry) -> None:
    """Register ``execute_code`` into *registry*."""
    registry.register(
        name="execute_code",
        toolset="code_execution",
        schema=EXECUTE_CODE_SCHEMA,
        handler=execute_code_tool,
        description="Execute Python 3 scripts with authenticated access to enabled workspace tools",
        deadline_floor=_code_exec_deadline_floor,
        is_builtin=True,
        deferrable=False,
    )


__all__ = [
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_TIMEOUT_SECONDS",
    "EXECUTE_CODE_SCHEMA",
    "MAX_STDERR_CHARS",
    "MAX_STDOUT_CHARS",
    "MAX_TIMEOUT_SECONDS",
    "SANDBOX_ALLOWED_TOOLS",
    "build_execute_code_schema",
    "execute_code_tool",
    "register_code_execution_tool",
]
