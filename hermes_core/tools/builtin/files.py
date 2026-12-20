"""Workspace-aware built-in file tools: ``read_file``, ``write_file``, ``patch``, ``search_files``.

Harvested from Hermes's ``tools/builtin/files/`` and refactored for ``hermes-core``:
- Strictly per-instance state (read/write tracking lives in ``ctx.file_state``,
  NEVER in module-level globals).
- Workspace-aware path resolution via ``ctx.workspace_dir`` (zero ``~/.hermes``,
  zero ``os.environ`` reads).
- Wired to ``ctx.approval_gate.check_write(...)`` (and ``classify_file_read`` /
  ``classify_file_write`` hard-deny floors even when no gate is configured).
- Fuzzy 10-strategy ``patch`` + V4A multi-file ``patch`` powered by ``patch_engine``.
- ``search_files`` uses ``rg`` when available with a pure-Python regex/glob fallback.
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import errno
import fnmatch
import functools
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Optional

from hermes_core.approval.gate import ApprovalGate
from hermes_core.approval.write_approval import (
    classify_file_read,
    classify_file_write,
    is_path_within,
)
from hermes_core.runtime.subprocess_compat import windows_hide_flags
from hermes_core.tools.builtin.patch_engine import (
    AmbiguousEscapeDriftError,
    OperationType,
    apply_v4a_operations,
    boundary_note,
    format_no_match_hint,
    fuzzy_find_and_replace,
    parse_v4a_patch,
)
from hermes_core.tools.registry import (
    ToolExecutionContext,
    ToolRegistry,
    _kwargs_accepted_by,
    tool_error,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_READ_LIMIT = 500
DEFAULT_READ_CHAR_BUDGET = 60_000
MAX_READ_LINE_CHARS = 2_000
MAX_DIR_ENTRIES = 200
MAX_SEARCH_MATCHES = 500
DEFAULT_SEARCH_LIMIT = 50
MAX_SEARCH_OUTPUT_CHARS = 50_000
MAX_PYTHON_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_RG_LINE_PREFIX_RE = re.compile(r"^(?P<fpath>.+?)(?P<sep>[:\-])\d+(?P=sep)")

_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".psd",
        ".mp3", ".wav", ".ogg", ".flac", ".aac", ".m4a",
        ".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".zst",
        ".pdf", ".docx", ".xlsx", ".pptx", ".ppt", ".doc", ".xls",
        ".odt", ".ods", ".odp", ".epub", ".db", ".sqlite", ".sqlite3",
        ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".pyc", ".pyo", ".wasm",
        ".woff", ".woff2", ".ttf", ".otf", ".eot",
        ".parquet", ".feather", ".arrow", ".npy", ".npz", ".pkl", ".pickle", ".h5", ".hdf5",
    }
)
_IGNORED_WALK_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox",
    }
)
_READ_GUTTER_RE = re.compile(r"^\d+\|")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

READ_FILE_SCHEMA: dict[str, Any] = {
    "name": "read_file",
    "description": (
        "Read a text/source file with line numbers (format 'N|content') or list a directory. "
        "Supports 1-indexed 'offset' (or negative offset to read from the end) and 'limit'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file or directory (relative to workspace or absolute).",
            },
            "offset": {
                "type": "integer",
                "description": (
                    "1-indexed starting line number (default: 1). Pass a negative number "
                    "(e.g. -50) to read the last N lines of the file."
                ),
                "default": 1,
            },
            "limit": {
                "type": "integer",
                "description": f"Maximum number of lines to return (default: {DEFAULT_READ_LIMIT}).",
                "default": DEFAULT_READ_LIMIT,
            },
        },
        "required": ["path"],
    },
}

WRITE_FILE_SCHEMA: dict[str, Any] = {
    "name": "write_file",
    "description": (
        "Create or overwrite a file atomically, creating parent directories as needed."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to write (relative to workspace or absolute).",
            },
            "content": {
                "type": "string",
                "description": "Full text content to write to the file.",
            },
        },
        "required": ["path", "content"],
    },
}

PATCH_SCHEMA: dict[str, Any] = {
    "name": "patch",
    "description": (
        "Make targeted edits to one or more files. Default mode='replace' finds 'old_string' "
        "in 'path' using multi-strategy fuzzy matching and replaces it with 'new_string'. "
        "Set mode='patch' with a V4A '*** Begin Patch ... *** End Patch' block for "
        "multi-file add/update/delete/move operations."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["replace", "patch"],
                "description": "'replace' (default) for single-file find/replace, or 'patch' for V4A multi-file patches.",
                "default": "replace",
            },
            "path": {
                "type": "string",
                "description": "Target file path (required for mode='replace').",
            },
            "old_string": {
                "type": "string",
                "description": "Exact or near-exact text block to replace (required for mode='replace').",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text (for mode='replace'; empty string deletes the match).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace all occurrences of old_string (default: false).",
                "default": False,
            },
            "patch": {
                "type": "string",
                "description": "V4A patch text starting with '*** Begin Patch' (required for mode='patch').",
            },
        },
        "required": [],
    },
}

SEARCH_FILES_SCHEMA: dict[str, Any] = {
    "name": "search_files",
    "description": (
        "Search file contents (target='content', regex) or find file paths by glob/name "
        "(target='files') within a workspace directory."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern (for target='content') or glob/substring pattern (for target='files').",
            },
            "target": {
                "type": "string",
                "enum": ["content", "files"],
                "description": "'content' (default) to grep inside files, or 'files' to locate file paths.",
                "default": "content",
            },
            "path": {
                "type": "string",
                "description": "Directory or file to search (default: workspace root).",
                "default": ".",
            },
            "file_glob": {
                "type": "string",
                "description": "Optional filename glob filter for content search (e.g. '*.py').",
            },
            "output_mode": {
                "type": "string",
                "enum": ["content", "files_only", "count"],
                "description": "Result format for content search (default: 'content').",
                "default": "content",
            },
            "context": {
                "type": "integer",
                "description": "Number of surrounding context lines for content search (default: 0).",
                "default": 0,
            },
            "case_insensitive": {
                "type": "boolean",
                "description": "Case-insensitive matching (default: false).",
                "default": False,
            },
            "limit": {
                "type": "integer",
                "description": f"Maximum results to return (default: {DEFAULT_SEARCH_LIMIT}, max: {MAX_SEARCH_MATCHES}).",
                "default": DEFAULT_SEARCH_LIMIT,
            },
        },
        "required": ["pattern"],
    },
}


# ---------------------------------------------------------------------------
# Workspace path & approval helpers
# ---------------------------------------------------------------------------


def _base_dir(ctx: Optional[ToolExecutionContext]) -> str:
    if ctx is not None and ctx.workspace_dir:
        return os.path.abspath(ctx.workspace_dir)
    try:
        return os.getcwd()
    except OSError:
        return tempfile.gettempdir()


def _resolve_workspace_path(
    raw_path: str, ctx: Optional[ToolExecutionContext]
) -> tuple[str, str]:
    """Return ``(resolved_abs_path, base_dir)`` without reading ``os.environ``."""
    base = _base_dir(ctx)
    cleaned = raw_path.strip()
    if os.path.isabs(cleaned):
        return os.path.normpath(cleaned), base
    return os.path.normpath(os.path.join(base, cleaned)), base


def _workspace_roots(ctx: Optional[ToolExecutionContext]) -> tuple[str, ...]:
    """Return all configured workspace root directories for containment checks."""
    if ctx is None:
        return ()
    roots: list[str] = []
    if ctx.approval_gate is not None:
        gate_cfg = getattr(ctx.approval_gate, "config", None)
        for root in getattr(gate_cfg, "workspace_roots", ()) or ():
            if root and str(root) not in roots:
                roots.append(str(root))
    if ctx.agent_config is not None:
        for root in ctx.agent_config.resolve_workspace_roots():
            if root and str(root) not in roots:
                roots.append(str(root))
    if ctx.workspace_dir and str(ctx.workspace_dir) not in roots:
        roots.append(str(ctx.workspace_dir))
    return tuple(roots)


def _check_workspace_containment(
    raw_path: str,
    resolved: str,
    ctx: Optional[ToolExecutionContext],
    *,
    verb: str = "Access",
) -> Optional[str]:
    """Enforce realpath and symlink-entry containment whenever workspace roots are configured."""
    roots = _workspace_roots(ctx)
    if not roots:
        return None
    resolved_roots: list[str] = []
    for root in roots:
        try:
            resolved_roots.append(os.path.realpath(root))
        except (OSError, RuntimeError):
            resolved_roots.append(os.path.normpath(root))

    try:
        real_target = os.path.realpath(resolved)
    except (OSError, RuntimeError):
        real_target = os.path.normpath(resolved)

    parent = os.path.dirname(resolved)
    try:
        entry_path = (
            os.path.join(os.path.realpath(parent), os.path.basename(resolved))
            if parent
            else resolved
        )
    except (OSError, RuntimeError):
        entry_path = os.path.normpath(resolved)

    target_inside = any(is_path_within(real_target, root) for root in resolved_roots)
    entry_inside = any(is_path_within(entry_path, root) for root in resolved_roots)
    if not (target_inside and entry_inside):
        roots_display = ", ".join(resolved_roots)
        return tool_error(
            f"{verb} denied: '{raw_path}' (resolved: '{real_target}') is outside "
            f"workspace roots ({roots_display}).",
            blocked=True,
        )
    return None


def _check_write_permission(
    raw_path: str,
    *,
    content: Optional[str],
    ctx: Optional[ToolExecutionContext],
    tool_name: str,
    verb: str = "Write",
) -> Optional[str]:
    """Check write approval via ``ctx.approval_gate`` (or fail-closed guard if no gate)."""
    base = _base_dir(ctx)
    roots = _workspace_roots(ctx)
    gate = ctx.approval_gate if ctx is not None else None
    if gate is None and ctx is not None and ctx.approval_handler is not None:
        gate = ApprovalGate(handler=ctx.approval_handler)

    if gate is not None and callable(getattr(gate, "check_write", None)):
        check_fn = gate.check_write
        kwargs = _kwargs_accepted_by(
            check_fn,
            {
                "content": content,
                "cwd": base,
                "session_id": ctx.session_id if ctx is not None else "",
                "tool_name": tool_name,
                "tool_call_id": ctx.tool_call_id if ctx is not None else "",
                "verb": verb,
                "check_symlink_entry": True,
            },
        )
        res = check_fn(raw_path, **kwargs)
        if not res.approved:
            return tool_error(
                res.message or res.reason or f"{verb} blocked by approval policy.",
                blocked=True,
                risk_level=res.risk_level.value,
                pattern_key=res.pattern_key,
            )
        return None

    # Even without an ApprovalGate, enforce hard-deny safety floors and workspace
    # boundary / sensitive-write checks fail-closed.
    check = classify_file_write(
        raw_path,
        workspace_roots=roots,
        cwd=base,
        content=content,
        verb=verb,
        check_symlink_entry=True,
    )
    if check.hard_denied or check.requires_approval:
        return tool_error(
            check.reason or f"{verb} denied for protected path '{raw_path}'.",
            blocked=True,
            risk_level=check.risk_level.value,
            pattern_key=check.pattern_key,
        )
    return None


def _looks_like_read_gutter_paste(content: str) -> bool:
    lines = [ln for ln in content.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    sample = lines[: min(10, len(lines))]
    matches = sum(1 for ln in sample if _READ_GUTTER_RE.match(ln))
    return matches == len(sample)


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write *content* while preserving existing mode and in-workspace symlinks."""
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        mode = 0o644
    _replace_text(path, content, mode)


def _replace_text(path: str, content: str, mode: int) -> None:
    target_path = os.path.realpath(path) if os.path.islink(path) else path
    parent = os.path.dirname(target_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".hermes_tmp_", dir=parent or "."
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _quick_syntax_warning(path: str, content: str) -> Optional[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        try:
            ast.parse(content, filename=path)
        except SyntaxError as exc:
            return f"Python syntax error at line {exc.lineno}: {exc.msg}"
    elif ext == ".json":
        try:
            json.loads(content)
        except ValueError as exc:
            return f"JSON parse error: {exc}"
    return None


def _record_file_state(
    ctx: Optional[ToolExecutionContext], key: str, path: str, value: Any
) -> None:
    if ctx is None:
        return
    bucket = ctx.file_state.setdefault(key, {})
    if isinstance(bucket, dict):
        bucket[os.path.realpath(path)] = value


# ---------------------------------------------------------------------------
# Tool 1: read_file
# ---------------------------------------------------------------------------


def _format_numbered_lines(
    lines: list[str],
    *,
    offset: int,
    limit: int,
    char_budget: int = DEFAULT_READ_CHAR_BUDGET,
) -> dict[str, Any]:
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "content": "",
            "total_lines": 0,
            "start_line": 1,
            "end_line": 0,
            "truncated": False,
        }

    eff_limit = max(1, int(limit))
    if offset < 0:
        start_idx = max(0, total_lines + offset)
    else:
        start_idx = max(0, offset - 1)

    if start_idx >= total_lines:
        return {
            "content": "",
            "total_lines": total_lines,
            "start_line": start_idx + 1,
            "end_line": total_lines,
            "truncated": False,
            "note": f"Offset {offset} is past end of file ({total_lines} lines).",
        }

    end_idx = min(total_lines, start_idx + eff_limit)
    rendered: list[str] = []
    chars_used = 0
    budget_hit = False
    last_idx = start_idx

    for idx in range(start_idx, end_idx):
        raw_line = lines[idx].rstrip("\r\n")
        if len(raw_line) > MAX_READ_LINE_CHARS:
            raw_line = raw_line[:MAX_READ_LINE_CHARS] + " … [line truncated]"
        formatted = f"{idx + 1}|{raw_line}"
        if rendered and chars_used + len(formatted) + 1 > char_budget:
            budget_hit = True
            break
        rendered.append(formatted)
        chars_used += len(formatted) + 1
        last_idx = idx + 1

    truncated = budget_hit or last_idx < total_lines
    payload: dict[str, Any] = {
        "content": "\n".join(rendered),
        "total_lines": total_lines,
        "start_line": start_idx + 1,
        "end_line": last_idx,
        "truncated": truncated,
    }
    if last_idx < total_lines:
        payload["next_offset"] = last_idx + 1
    return payload


def read_file_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Read a file (with line numbers) or list a directory."""
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return tool_error("'path' must be a non-empty string.")

    resolved, base = _resolve_workspace_path(raw_path, ctx)
    roots = _workspace_roots(ctx)

    # Read safety check (NT namespace, blocking devices/proc, secret/credential files, workspace roots).
    read_err = classify_file_read(raw_path, cwd=base, workspace_roots=roots)
    if read_err is not None:
        return tool_error(read_err, blocked=True)

    ws_err = _check_workspace_containment(raw_path, resolved, ctx, verb="Read")
    if ws_err is not None:
        return ws_err

    if not os.path.exists(resolved):
        return tool_error(f"File not found: '{raw_path}'.")

    try:
        st = os.stat(resolved)
    except OSError as exc:
        return tool_error(f"Cannot stat '{raw_path}': {exc}")

    # Refuse FIFOs, sockets, char/block devices that could block indefinitely.
    if stat.S_ISFIFO(st.st_mode) or stat.S_ISSOCK(st.st_mode) or stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode):
        return tool_error(f"Refusing to read special device/pipe '{raw_path}'.")

    # Directory listing
    if stat.S_ISDIR(st.st_mode):
        try:
            entries = sorted(os.scandir(resolved), key=lambda e: (not e.is_dir(), e.name.lower()))
        except OSError as exc:
            return tool_error(f"Cannot list directory '{raw_path}': {exc}")
        listing: list[str] = []
        for entry in entries[:MAX_DIR_ENTRIES]:
            if entry.is_dir(follow_symlinks=False):
                listing.append(f"{entry.name}/")
            else:
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                    listing.append(f"{entry.name} ({size} bytes)")
                except OSError:
                    listing.append(entry.name)
        payload: dict[str, Any] = {
            "type": "directory",
            "path": resolved,
            "entries": listing,
            "total_entries": len(entries),
            "truncated": len(entries) > MAX_DIR_ENTRIES,
        }
        return json.dumps(payload, ensure_ascii=False)

    raw_offset = args.get("offset")
    raw_limit = args.get("limit")
    offset = int(raw_offset) if raw_offset is not None else 1
    limit = int(raw_limit) if raw_limit is not None else DEFAULT_READ_LIMIT
    ext = os.path.splitext(resolved)[1].lower()

    if ext in _BINARY_EXTENSIONS:
        return tool_error(
            f"Cannot read binary file '{raw_path}' ({ext}, {st.st_size:,} bytes)."
        )

    # Null-byte sniff on first 8KB
    try:
        with open(resolved, "rb") as fh:
            head = fh.read(8192)
    except OSError as exc:
        return tool_error(f"Cannot read '{raw_path}': {exc}")

    if b"\x00" in head:
        return tool_error(
            f"Cannot read binary file '{raw_path}' (contains null bytes, {st.st_size:,} bytes)."
        )

    try:
        with open(resolved, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as exc:
        return tool_error(f"Cannot read '{raw_path}': {exc}")

    result = _format_numbered_lines(lines, offset=offset, limit=limit)
    result["path"] = resolved
    _record_file_state(ctx, "reads", resolved, (st.st_mtime_ns, st.st_size))
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tool 2: write_file
# ---------------------------------------------------------------------------


def _file_transaction(handler):
    """Cover the entire read/approval/write cycle, including multi-path rollbacks."""
    @functools.wraps(handler)
    def wrapped(args, ctx=None):
        if ctx is None:
            return handler(args, ctx)
        with ctx.file_edit_lock:
            if ctx.interrupt_token is not None and ctx.interrupt_token.is_set():
                return tool_error("File operation interrupted.", interrupted=True)
            return handler(args, ctx)
    return wrapped


@_file_transaction
def write_file_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Create or overwrite a file atomically with approval-gate enforcement."""
    raw_path = args.get("path")
    content = args.get("content")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return tool_error("'path' must be a non-empty string.")
    if not isinstance(content, str):
        return tool_error("'content' must be a string.")

    if _looks_like_read_gutter_paste(content):
        return tool_error(
            "Refused write: content appears to include read_file line-number prefixes ('1|...'). "
            "Strip line-number gutters before writing."
        )

    resolved, _ = _resolve_workspace_path(raw_path, ctx)

    ws_err = _check_workspace_containment(raw_path, resolved, ctx, verb="Write")
    if ws_err is not None:
        return ws_err

    denied = _check_write_permission(
        raw_path, content=content, ctx=ctx, tool_name="write_file", verb="Write"
    )
    if denied is not None:
        return denied

    if ctx and ctx.interrupt_token is not None and ctx.interrupt_token.is_set():
        return tool_error("File operation interrupted.", interrupted=True)
    existed = os.path.exists(resolved)
    try:
        _atomic_write_text(resolved, content)
    except OSError as exc:
        return tool_error(f"Failed to write '{raw_path}': {exc}")

    _record_file_state(ctx, "writes", resolved, len(content))
    payload: dict[str, Any] = {
        "status": "updated" if existed else "created",
        "path": resolved,
        "bytes_written": len(content.encode("utf-8")),
        "lines": content.count("\n") + (1 if content and not content.endswith("\n") else 0),
    }
    warning = _quick_syntax_warning(resolved, content)
    if warning:
        payload["syntax_warning"] = warning
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tool 3: patch (fuzzy replace + V4A multi-file)
# ---------------------------------------------------------------------------


def _unified_diff(old_text: str, new_text: str, label: str, max_lines: int = 120) -> str:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=3,
        )
    )
    if len(diff_lines) > max_lines:
        omitted = len(diff_lines) - max_lines
        diff_lines = diff_lines[:max_lines] + [f"\n... [{omitted} diff lines omitted]\n"]
    return "".join(diff_lines)


class _V4AOpOutcome:
    __slots__ = ("content", "error", "not_found", "_too_large", "mode", "link")

    def __init__(
        self,
        *,
        content: Optional[str] = None,
        error: Optional[str] = None,
        not_found: bool = False,
        too_large: bool = False,
        mode: int | None = None,
        link: str | None = None,
    ) -> None:
        self.content = content
        self.error = error
        self.not_found = not_found
        self._too_large = too_large
        self.mode = mode
        self.link = link


class _LocalV4AFileOps:
    """Lightweight workspace-anchored adapter for ``patch_engine.apply_v4a_operations``."""

    is_local = True

    def __init__(self, base_dir: str) -> None:
        self.cwd = base_dir

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(self.cwd, path))

    def read_file_raw(self, path: str) -> _V4AOpOutcome:
        full = self._resolve(path)
        if not os.path.exists(full):
            return _V4AOpOutcome(error=f"File not found: '{path}'", not_found=True)
        if os.path.isdir(full):
            return _V4AOpOutcome(error=f"Path is a directory: '{path}'")
        try:
            with open(full, "rb") as bf:
                mode = stat.S_IMODE(os.fstat(bf.fileno()).st_mode)
                raw = bf.read()
            link = os.readlink(full) if os.path.islink(full) else None
        except OSError as exc:
            return _V4AOpOutcome(error=str(exc))
        if b"\x00" in raw[:8192]:
            return _V4AOpOutcome(error=f"Cannot patch binary file '{path}' (contains null bytes).")
        try:
            return _V4AOpOutcome(content=raw.decode("utf-8"), mode=mode, link=link)
        except UnicodeDecodeError as exc:
            return _V4AOpOutcome(
                error=f"Cannot patch '{path}': file is not valid UTF-8 ({exc}). Refusing to corrupt non-UTF-8 bytes."
            )

    def write_file(self, path: str, content: str, **_kwargs: Any) -> _V4AOpOutcome:
        full = self._resolve(path)
        try:
            _atomic_write_text(full, content)
            return _V4AOpOutcome()
        except OSError as exc:
            return _V4AOpOutcome(error=str(exc))

    def restore_file(self, path: str, snapshot: _V4AOpOutcome) -> _V4AOpOutcome:
        full = self._resolve(path)
        try:
            if snapshot.content is None or snapshot.mode is None:
                return _V4AOpOutcome(error="Missing original file contents or mode")
            if snapshot.link is not None and not os.path.islink(full):
                if os.path.lexists(full):
                    os.unlink(full)
                os.symlink(snapshot.link, full)
            _replace_text(full, snapshot.content, snapshot.mode)
            return _V4AOpOutcome()
        except OSError as exc:
            return _V4AOpOutcome(error=str(exc))

    def delete_file(self, path: str) -> _V4AOpOutcome:
        full = self._resolve(path)
        try:
            os.unlink(full)
            return _V4AOpOutcome()
        except OSError as exc:
            return _V4AOpOutcome(error=str(exc))

    def move_file(self, src: str, dst: str) -> _V4AOpOutcome:
        src_full = self._resolve(src)
        dst_full = self._resolve(dst)
        try:
            parent = os.path.dirname(dst_full)
            if parent:
                os.makedirs(parent, exist_ok=True)
            try:
                os.replace(src_full, dst_full)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    shutil.move(src_full, dst_full)
                else:
                    raise
            return _V4AOpOutcome()
        except OSError as exc:
            return _V4AOpOutcome(error=str(exc))


@_file_transaction
def patch_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Apply a fuzzy single-file replacement or a V4A multi-file patch."""
    mode = str(args.get("mode") or ("patch" if args.get("patch") and not args.get("path") else "replace")).strip().lower()

    if mode == "patch":
        patch_text = args.get("patch")
        if not isinstance(patch_text, str) or not patch_text.strip():
            return tool_error("'patch' text is required when mode='patch'.")
        operations, parse_err = parse_v4a_patch(patch_text)
        if parse_err is not None:
            return tool_error(parse_err)

        base = _base_dir(ctx)
        roots = _workspace_roots(ctx)
        # Check workspace containment, read safety, and write approval for EVERY
        # touched path BEFORE reading or modifying any file on disk.
        for op in operations:
            if op.operation is not OperationType.ADD:
                read_err = classify_file_read(op.file_path, cwd=base, workspace_roots=roots)
                if read_err is not None:
                    return tool_error(read_err, blocked=True)
            for target_rel in (op.file_path, op.new_path):
                if not target_rel:
                    continue
                target_resolved, _ = _resolve_workspace_path(target_rel, ctx)
                ws_err = _check_workspace_containment(target_rel, target_resolved, ctx, verb="Patch")
                if ws_err is not None:
                    return ws_err
                verb = "Delete" if op.operation is OperationType.DELETE else "Patch"
                added_content = (
                    "\n".join(ln.content for h in op.hunks for ln in h.lines if ln.prefix == "+")
                    if op.operation is OperationType.ADD
                    else None
                )
                denied = _check_write_permission(
                    target_rel,
                    content=added_content,
                    ctx=ctx,
                    tool_name="patch",
                    verb=verb,
                )
                if denied is not None:
                    return denied

        if ctx and ctx.interrupt_token is not None and ctx.interrupt_token.is_set():
            return tool_error("File operation interrupted.", interrupted=True)
        file_ops = _LocalV4AFileOps(base)
        result = apply_v4a_operations(operations, file_ops)
        if not result.success or result.error:
            return tool_error(
                result.error or "Patch failed.",
                files_modified=result.files_modified,
                files_created=result.files_created,
                files_deleted=result.files_deleted,
            )
        for p in (*result.files_modified, *result.files_created):
            _record_file_state(ctx, "writes", file_ops._resolve(p), True)
        payload: dict[str, Any] = {
            "status": "patched",
            "files_modified": result.files_modified,
            "files_created": result.files_created,
            "files_deleted": result.files_deleted,
            "diff": result.diff,
        }
        if result.note:
            payload["note"] = result.note
        return json.dumps(payload, ensure_ascii=False)

    if mode != "replace":
        return tool_error(f"Unknown patch mode '{mode}'. Use 'replace' or 'patch'.")

    raw_path = args.get("path")
    old_string = args.get("old_string")
    new_string = args.get("new_string", "")
    replace_all = bool(args.get("replace_all", False))

    if not isinstance(raw_path, str) or not raw_path.strip():
        return tool_error("'path' is required for mode='replace'.")
    if not isinstance(old_string, str) or not old_string:
        return tool_error("'old_string' must be a non-empty string for mode='replace'.")
    if not isinstance(new_string, str):
        return tool_error("'new_string' must be a string.")
    if old_string == new_string:
        return tool_error("'old_string' and 'new_string' are identical; nothing to change.")

    resolved, base = _resolve_workspace_path(raw_path, ctx)
    roots = _workspace_roots(ctx)

    # Enforce read safety & workspace containment BEFORE opening the file so
    # format_no_match_hint can never leak contents of blocked/outside-workspace files.
    read_err = classify_file_read(raw_path, cwd=base, workspace_roots=roots)
    if read_err is not None:
        return tool_error(read_err, blocked=True)

    ws_err = _check_workspace_containment(raw_path, resolved, ctx, verb="Patch")
    if ws_err is not None:
        return ws_err

    if not os.path.isfile(resolved):
        return tool_error(f"File not found: '{raw_path}'.")

    try:
        with open(resolved, "rb") as bf:
            raw_bytes = bf.read()
    except OSError as exc:
        return tool_error(f"Cannot read '{raw_path}': {exc}")

    if b"\x00" in raw_bytes[:8192]:
        return tool_error(f"Cannot patch binary file '{raw_path}' (contains null bytes).")

    try:
        original = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return tool_error(
            f"Cannot patch '{raw_path}': file is not valid UTF-8 ({exc}). "
            "Refusing to corrupt non-UTF-8 bytes."
        )

    correction_notes: list[str] = []
    try:
        new_content, count, strategy, error = fuzzy_find_and_replace(
            original,
            old_string,
            new_string,
            replace_all=replace_all,
            correction_notes=correction_notes,
            keep_line_endings=True,
        )
    except AmbiguousEscapeDriftError as exc:
        return tool_error(str(exc))

    if error is not None or count == 0:
        msg = error or "old_string not found in file."
        hint = format_no_match_hint(msg, count, old_string, original)
        return tool_error(f"{msg}{hint}", path=resolved)

    denied = _check_write_permission(
        raw_path, content=new_content, ctx=ctx, tool_name="patch", verb="Patch"
    )
    if denied is not None:
        return denied

    if ctx and ctx.interrupt_token is not None and ctx.interrupt_token.is_set():
        return tool_error("File operation interrupted.", interrupted=True)
    try:
        _atomic_write_text(resolved, new_content)
    except OSError as exc:
        return tool_error(f"Failed to write patched file '{raw_path}': {exc}")

    _record_file_state(ctx, "writes", resolved, len(new_content))
    payload: dict[str, Any] = {
        "status": "patched",
        "path": resolved,
        "replacements": count,
        "strategy": strategy or "exact",
        "diff": _unified_diff(original, new_content, os.path.basename(resolved)),
    }
    fuzzy_warning = boundary_note([strategy])
    notes = [*correction_notes]
    if fuzzy_warning:
        payload["warning"] = fuzzy_warning
        notes.append(fuzzy_warning)
    if notes:
        payload["note"] = "\n".join(notes)
    warning = _quick_syntax_warning(resolved, new_content)
    if warning:
        payload["syntax_warning"] = warning
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tool 4: search_files (ripgrep when present + pure-Python fallback)
# ---------------------------------------------------------------------------


def _minimal_rg_env() -> dict[str, str]:
    py_dir = os.path.dirname(sys.executable)
    base_path = os.pathsep.join(p for p in (py_dir, os.defpath) if p)
    return {"PATH": base_path, "LC_ALL": "C.UTF-8"}


def _is_search_path_allowed(
    fpath: str,
    *,
    base: str,
    roots: tuple[str, ...],
) -> bool:
    return classify_file_read(fpath, cwd=base, workspace_roots=roots) is None


def _search_files_names_python(
    root: str,
    pattern: str,
    *,
    case_insensitive: bool,
    limit: int,
    ctx: Optional[ToolExecutionContext],
    base: str,
    roots: tuple[str, ...],
) -> dict[str, Any]:
    has_glob = any(ch in pattern for ch in "*?[]")
    pat_cmp = pattern.lower() if case_insensitive else pattern
    matches: list[str] = []
    truncated = False

    if os.path.isfile(root):
        if _is_search_path_allowed(root, base=base, roots=roots):
            matches.append(root)
        return {"matches": matches, "count": len(matches), "truncated": False}

    for dirpath, dirnames, filenames in os.walk(root):
        if ctx is not None and ctx.interrupt_token is not None and ctx.interrupt_token.is_interrupted():
            break
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _IGNORED_WALK_DIRS
            and _is_search_path_allowed(os.path.join(dirpath, d), base=base, roots=roots)
        )
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            if not _is_search_path_allowed(full, base=base, roots=roots):
                continue
            rel = os.path.relpath(full, root).replace("\\", "/")
            fname_cmp = fname.lower() if case_insensitive else fname
            rel_cmp = rel.lower() if case_insensitive else rel
            hit = (
                fnmatch.fnmatchcase(fname_cmp, pat_cmp) or fnmatch.fnmatchcase(rel_cmp, pat_cmp)
                if has_glob
                else pat_cmp in rel_cmp
            )
            if hit:
                matches.append(rel)
                if len(matches) >= limit:
                    truncated = True
                    return {"matches": matches, "count": len(matches), "truncated": truncated}
    return {"matches": matches, "count": len(matches), "truncated": truncated}


def _search_content_rg(
    rg_bin: str,
    root: str,
    pattern: str,
    *,
    file_glob: Optional[str],
    output_mode: str,
    context_lines: int,
    case_insensitive: bool,
    limit: int,
    base: str,
    roots: tuple[str, ...],
) -> Optional[dict[str, Any]]:
    is_dir_root = os.path.isdir(root)
    cmd = [rg_bin, "--no-heading", "--color", "never"]
    if is_dir_root:
        cmd.append("--with-filename")
    if case_insensitive:
        cmd.append("-i")
    if file_glob:
        cmd.extend(["--glob", file_glob])
    if output_mode == "files_only":
        cmd.append("--files-with-matches")
    elif output_mode == "count":
        cmd.append("--count")
    else:
        cmd.append("-n")
        if context_lines > 0:
            cmd.extend(["-C", str(min(context_lines, 10))])
    cmd.extend(["--", pattern, root])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            stdin=subprocess.DEVNULL,
            env=_minimal_rg_env(),
            creationflags=windows_hide_flags(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    # rg exit 0 = matches found, 1 = no matches, 2 = error (e.g. bad regex or unsupported flag)
    if proc.returncode not in (0, 1):
        return None

    raw_lines = [ln for ln in proc.stdout.splitlines() if ln]
    truncated = False
    if output_mode == "files_only":
        allowed_files: list[str] = []
        for ln in raw_lines:
            abs_path = ln if is_dir_root else root
            if not _is_search_path_allowed(abs_path, base=base, roots=roots):
                continue
            allowed_files.append(
                os.path.relpath(ln, root).replace("\\", "/") if is_dir_root else ln
            )
        return {
            "engine": "rg",
            "mode": "files_only",
            "files": allowed_files[:limit],
            "count": min(len(allowed_files), limit),
            "truncated": len(allowed_files) > limit,
        }

    if output_mode == "count":
        counts: list[dict[str, Any]] = []
        for ln in raw_lines:
            if is_dir_root and ":" in ln:
                fpath, cnt = ln.rsplit(":", 1)
                if not _is_search_path_allowed(fpath, base=base, roots=roots):
                    continue
                rel = os.path.relpath(fpath, root).replace("\\", "/")
                counts.append({"file": rel, "count": int(cnt) if cnt.isdigit() else cnt})
            elif not is_dir_root:
                counts.append({"file": os.path.basename(root), "count": int(ln) if ln.isdigit() else ln})
        return {
            "engine": "rg",
            "mode": "count",
            "counts": counts[:limit],
            "total_files": min(len(counts), limit),
            "truncated": len(counts) > limit,
        }

    selected: list[str] = []
    chars = 0
    root_prefix = root.rstrip(os.sep) + os.sep
    last_allowed = False
    for ln in raw_lines:
        if is_dir_root:
            if ln == "--":
                if not last_allowed:
                    continue
            else:
                m = _RG_LINE_PREFIX_RE.match(ln)
                if m is None:
                    last_allowed = False
                    continue
                fpath = m.group("fpath")
                if not _is_search_path_allowed(fpath, base=base, roots=roots):
                    last_allowed = False
                    continue
                last_allowed = True
        if len(selected) >= limit or chars + len(ln) > MAX_SEARCH_OUTPUT_CHARS:
            truncated = True
            break
        if is_dir_root and ln.startswith(root_prefix):
            ln = ln[len(root_prefix) :]
        selected.append(ln)
        chars += len(ln) + 1

    return {
        "engine": "rg",
        "mode": "content",
        "matches": selected,
        "count": len(selected),
        "truncated": truncated,
    }


def _iter_search_files(
    root: str,
    file_glob: Optional[str],
    ctx: Optional[ToolExecutionContext],
    *,
    base: str,
    roots: tuple[str, ...],
):
    if os.path.isfile(root):
        if _is_search_path_allowed(root, base=base, roots=roots):
            yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        if ctx is not None and ctx.interrupt_token is not None and ctx.interrupt_token.is_interrupted():
            return
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _IGNORED_WALK_DIRS
            and _is_search_path_allowed(os.path.join(dirpath, d), base=base, roots=roots)
        )
        for fname in sorted(filenames):
            if file_glob and not fnmatch.fnmatchcase(fname, file_glob):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in _BINARY_EXTENSIONS:
                continue
            full = os.path.join(dirpath, fname)
            if not _is_search_path_allowed(full, base=base, roots=roots):
                continue
            yield full


def _search_content_python(
    root: str,
    pattern: str,
    *,
    file_glob: Optional[str],
    output_mode: str,
    context_lines: int,
    case_insensitive: bool,
    limit: int,
    ctx: Optional[ToolExecutionContext],
    base: str,
    roots: tuple[str, ...],
) -> dict[str, Any]:
    flags = re.IGNORECASE if case_insensitive else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return {"error": f"Invalid regex pattern: {exc}"}

    matches_out: list[str] = []
    files_out: list[str] = []
    counts_out: list[dict[str, Any]] = []
    truncated = False
    chars = 0
    ctx_n = max(0, min(int(context_lines), 10))

    for fpath in _iter_search_files(root, file_glob, ctx, base=base, roots=roots):
        try:
            st = os.stat(fpath)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_PYTHON_SEARCH_FILE_BYTES:
                continue
            with open(fpath, "rb") as bf:
                head = bf.read(4096)
                if b"\x00" in head:
                    continue
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue

        rel = os.path.relpath(fpath, root).replace("\\", "/") if os.path.isdir(root) else fpath
        hit_indices = [i for i, ln in enumerate(lines) if regex.search(ln)]
        if not hit_indices:
            continue

        if output_mode == "files_only":
            files_out.append(rel)
            if len(files_out) >= limit:
                truncated = True
                break
            continue

        if output_mode == "count":
            counts_out.append({"file": rel, "count": len(hit_indices)})
            if len(counts_out) >= limit:
                truncated = True
                break
            continue

        for idx in hit_indices:
            start = max(0, idx - ctx_n)
            end = min(len(lines), idx + ctx_n + 1)
            for j in range(start, end):
                sep = ":" if j == idx else "-"
                entry = f"{rel}:{j + 1}{sep}{lines[j][:400]}"
                if len(matches_out) >= limit or chars + len(entry) > MAX_SEARCH_OUTPUT_CHARS:
                    truncated = True
                    break
                matches_out.append(entry)
                chars += len(entry) + 1
            if truncated:
                break
        if truncated:
            break

    if output_mode == "files_only":
        return {
            "engine": "python",
            "mode": "files_only",
            "files": files_out,
            "count": len(files_out),
            "truncated": truncated,
        }
    if output_mode == "count":
        return {
            "engine": "python",
            "mode": "count",
            "counts": counts_out,
            "total_files": len(counts_out),
            "truncated": truncated,
        }
    return {
        "engine": "python",
        "mode": "content",
        "matches": matches_out,
        "count": len(matches_out),
        "truncated": truncated,
    }


def search_files_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Search file contents (regex) or locate files by glob/name."""
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        return tool_error("'pattern' must be a non-empty string.")

    target = str(args.get("target") or "content").strip().lower()
    raw_path = str(args.get("path") or ".").strip() or "."
    resolved, base = _resolve_workspace_path(raw_path, ctx)
    roots = _workspace_roots(ctx)

    read_err = classify_file_read(raw_path, cwd=base, workspace_roots=roots)
    if read_err is not None:
        return tool_error(read_err, blocked=True)

    ws_err = _check_workspace_containment(raw_path, resolved, ctx, verb="Search")
    if ws_err is not None:
        return ws_err

    if not os.path.exists(resolved):
        return tool_error(f"Search path not found: '{raw_path}'.")

    raw_limit = args.get("limit")
    limit = max(
        1,
        min(
            int(raw_limit) if raw_limit is not None else DEFAULT_SEARCH_LIMIT,
            MAX_SEARCH_MATCHES,
        ),
    )
    case_insensitive = bool(args.get("case_insensitive", False))

    if target == "files":
        res = _search_files_names_python(
            resolved,
            pattern,
            case_insensitive=case_insensitive,
            limit=limit,
            ctx=ctx,
            base=base,
            roots=roots,
        )
        res["path"] = resolved
        return json.dumps(res, ensure_ascii=False)

    if target != "content":
        return tool_error(f"Unknown target '{target}'. Use 'content' or 'files'.")

    output_mode = str(args.get("output_mode") or "content").strip().lower()
    if output_mode not in ("content", "files_only", "count"):
        return tool_error(
            f"Unknown output_mode '{output_mode}'. Use 'content', 'files_only', or 'count'."
        )
    file_glob = args.get("file_glob")
    if file_glob is not None and not isinstance(file_glob, str):
        file_glob = str(file_glob)
    raw_context = args.get("context")
    context_lines = int(raw_context) if raw_context is not None else 0

    rg_bin = shutil.which("rg")
    if rg_bin is not None:
        rg_res = _search_content_rg(
            rg_bin,
            resolved,
            pattern,
            file_glob=file_glob,
            output_mode=output_mode,
            context_lines=context_lines,
            case_insensitive=case_insensitive,
            limit=limit,
            base=base,
            roots=roots,
        )
        if rg_res is not None:
            rg_res["path"] = resolved
            return json.dumps(rg_res, ensure_ascii=False)

    py_res = _search_content_python(
        resolved,
        pattern,
        file_glob=file_glob,
        output_mode=output_mode,
        context_lines=context_lines,
        case_insensitive=case_insensitive,
        limit=limit,
        ctx=ctx,
        base=base,
        roots=roots,
    )
    if "error" in py_res:
        return tool_error(py_res["error"])
    py_res["path"] = resolved
    return json.dumps(py_res, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register_file_tools(registry: ToolRegistry) -> None:
    """Register ``read_file``, ``write_file``, ``patch``, and ``search_files`` into *registry*."""
    registry.register(
        name="read_file",
        toolset="file",
        schema=READ_FILE_SCHEMA,
        handler=read_file_tool,
        description="Read files with line numbers or list directories",
        is_builtin=True,
        deferrable=False,
    )
    registry.register(
        name="write_file",
        toolset="file",
        schema=WRITE_FILE_SCHEMA,
        handler=write_file_tool,
        description="Create or overwrite files atomically",
        is_builtin=True,
        deferrable=False,
    )
    registry.register(
        name="patch",
        toolset="file",
        schema=PATCH_SCHEMA,
        handler=patch_tool,
        description="Apply fuzzy single-file replacements or V4A multi-file patches",
        is_builtin=True,
        deferrable=False,
    )
    registry.register(
        name="search_files",
        toolset="file",
        schema=SEARCH_FILES_SCHEMA,
        handler=search_files_tool,
        description="Search file contents or locate files by glob",
        is_builtin=True,
        deferrable=False,
    )


__all__ = [
    "PATCH_SCHEMA",
    "READ_FILE_SCHEMA",
    "SEARCH_FILES_SCHEMA",
    "WRITE_FILE_SCHEMA",
    "patch_tool",
    "read_file_tool",
    "register_file_tools",
    "search_files_tool",
    "write_file_tool",
]
