"""Retained enterprise built-in tools for ``hermes-core``.

Modules:
- ``files`` & ``patch_engine``: ``read_file``, ``write_file``, ``patch`` (10-strategy fuzzy + V4A), ``search_files``.
- ``terminal``: ``terminal`` and ``process_manage`` wired to ``TerminalBackend``, ``ProcessRegistry``, ``ApprovalGate``.
- ``code_execution``: ``execute_code`` isolated Python runner with authenticated local RPC tool bridge.
- ``todo``: ``todo_list`` backed by per-agent ``TodoStore``.
- ``memory``: ``memory`` backed by injected ``MemoryStore``.
- ``session_search``: ``session_search`` backed by injected ``SessionStore``.
- ``skills``: ``skills_list``, ``skill_view`` (no offset/limit pagination), ``skill_manage`` backed by ``SkillSource``.
- ``clarify``: ``clarify`` wired to ``ClarifyGate`` / ``ClarifyHandler``.
- ``delegate``: ``delegate_task`` wired to ``ctx.delegation_runner`` and ``DelegationProvider``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Optional

from hermes_core.tools.builtin.clarify import (
    CLARIFY_SCHEMA,
    clarify_tool,
    register_clarify_tool,
)
from hermes_core.tools.builtin.code_execution import (
    EXECUTE_CODE_SCHEMA,
    SANDBOX_ALLOWED_TOOLS,
    build_execute_code_schema,
    execute_code_tool,
    register_code_execution_tool,
)
from hermes_core.tools.builtin.delegate import (
    DELEGATE_TASK_SCHEMA,
    delegate_task_tool,
    register_delegate_tool,
)
from hermes_core.tools.builtin.files import (
    PATCH_SCHEMA,
    READ_FILE_SCHEMA,
    SEARCH_FILES_SCHEMA,
    WRITE_FILE_SCHEMA,
    patch_tool,
    read_file_tool,
    register_file_tools,
    search_files_tool,
    write_file_tool,
)
from hermes_core.tools.builtin.memory import (
    MEMORY_SCHEMA,
    memory_tool,
    register_memory_tool,
)
from hermes_core.tools.builtin.session_search import (
    SESSION_SEARCH_SCHEMA,
    register_session_search_tool,
    session_search_tool,
)
from hermes_core.tools.builtin.skills import (
    SKILL_MANAGE_SCHEMA,
    SKILL_VIEW_SCHEMA,
    SKILLS_LIST_SCHEMA,
    register_skills_tools,
    skill_manage_tool,
    skill_view_tool,
    skills_list_tool,
)
from hermes_core.tools.builtin.terminal import (
    PROCESS_MANAGE_SCHEMA,
    TERMINAL_SCHEMA,
    process_manage_tool,
    register_terminal_tools,
    terminal_tool,
)
from hermes_core.tools.builtin.todo import (
    TODO_SCHEMA,
    TodoStore,
    register_todo_tool,
    todo_tool,
)
from hermes_core.tools.registry import ToolRegistry

_TOOLSET_REGISTRARS: dict[str, Callable[[ToolRegistry], None]] = {
    "file": register_file_tools,
    "terminal": register_terminal_tools,
    "code_execution": register_code_execution_tool,
    "todo": register_todo_tool,
    "memory": register_memory_tool,
    "session_search": register_session_search_tool,
    "skills": register_skills_tools,
    "clarify": register_clarify_tool,
    "delegation": register_delegate_tool,
}

BUILTIN_REGISTRABLE_TOOLSETS: tuple[str, ...] = tuple(_TOOLSET_REGISTRARS.keys())


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    include_toolsets: Optional[Iterable[str]] = None,
    exclude_toolsets: Optional[Iterable[str]] = None,
) -> list[str]:
    """Register retained enterprise built-in tools into *registry* and return their names.

    By default registers every built-in toolset (``file``, ``terminal``,
    ``code_execution``, ``todo``, ``memory``, ``session_search``, ``skills``,
    ``clarify``, ``delegation``).
    """
    before = set(registry.list_tool_names())
    if include_toolsets is None:
        selected = list(BUILTIN_REGISTRABLE_TOOLSETS)
    else:
        requested = set(include_toolsets)
        if "core" in requested or "all" in requested or "*" in requested:
            selected = list(BUILTIN_REGISTRABLE_TOOLSETS)
        elif "coding" in requested:
            coding_set = {
                "file",
                "terminal",
                "code_execution",
                "skills",
                "todo",
                "delegation",
                "memory",
                "session_search",
            }
            selected = [
                ts for ts in BUILTIN_REGISTRABLE_TOOLSETS if ts in (coding_set | requested)
            ]
        else:
            selected = [ts for ts in BUILTIN_REGISTRABLE_TOOLSETS if ts in requested]

    excluded = set(exclude_toolsets or ())
    for ts_name in selected:
        if ts_name in excluded:
            continue
        registrar = _TOOLSET_REGISTRARS.get(ts_name)
        if registrar is not None:
            registrar(registry)

    after = set(registry.list_tool_names())
    return sorted(after - before)


__all__ = [
    "BUILTIN_REGISTRABLE_TOOLSETS",
    "CLARIFY_SCHEMA",
    "DELEGATE_TASK_SCHEMA",
    "EXECUTE_CODE_SCHEMA",
    "MEMORY_SCHEMA",
    "PATCH_SCHEMA",
    "PROCESS_MANAGE_SCHEMA",
    "READ_FILE_SCHEMA",
    "SANDBOX_ALLOWED_TOOLS",
    "SEARCH_FILES_SCHEMA",
    "SESSION_SEARCH_SCHEMA",
    "SKILLS_LIST_SCHEMA",
    "SKILL_MANAGE_SCHEMA",
    "SKILL_VIEW_SCHEMA",
    "TERMINAL_SCHEMA",
    "TODO_SCHEMA",
    "TodoStore",
    "WRITE_FILE_SCHEMA",
    "build_execute_code_schema",
    "clarify_tool",
    "delegate_task_tool",
    "execute_code_tool",
    "memory_tool",
    "patch_tool",
    "process_manage_tool",
    "read_file_tool",
    "register_builtin_tools",
    "register_clarify_tool",
    "register_code_execution_tool",
    "register_delegate_tool",
    "register_file_tools",
    "register_memory_tool",
    "register_session_search_tool",
    "register_skills_tools",
    "register_terminal_tools",
    "register_todo_tool",
    "search_files_tool",
    "session_search_tool",
    "skill_manage_tool",
    "skill_view_tool",
    "skills_list_tool",
    "terminal_tool",
    "todo_tool",
    "write_file_tool",
]
