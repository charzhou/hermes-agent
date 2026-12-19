"""Retained enterprise toolset definitions and per-registry toolset resolution.

Only enterprise core toolsets exist here:
``file``, ``terminal``, ``code_execution``, ``delegation``, ``skills``,
``todo``, ``memory``, ``session_search``, ``clarify``, ``mcp``,
``context_engine``, ``coding``, and the default ``core`` bundle.

Zero mutable process-global state: all resolution operates against an explicit
``ToolRegistry`` instance.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping, Optional

from hermes_core.tools.registry import ToolRegistry, ToolsetSpec

CORE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "patch",
        "search_files",
        "terminal",
        "process_manage",
        "execute_code",
        "delegate_task",
        "skills_list",
        "skill_view",
        "skill_manage",
        "todo_list",
        "memory",
        "session_search",
        "clarify",
    }
)

_BUILTIN_TOOLSETS_DICT: dict[str, ToolsetSpec] = {
    "file": ToolsetSpec(
        name="file",
        description="File manipulation tools: read, write, patch (fuzzy + V4A), and search",
        tools=("read_file", "write_file", "patch", "search_files"),
    ),
    "terminal": ToolsetSpec(
        name="terminal",
        description="Terminal command execution and background process management",
        tools=("terminal", "process_manage"),
    ),
    "code_execution": ToolsetSpec(
        name="code_execution",
        description="Programmatic Python execution with controlled tool bridge",
        tools=("execute_code",),
    ),
    "delegation": ToolsetSpec(
        name="delegation",
        description="Spawn isolated subagents for parallel or specialized subtasks",
        tools=("delegate_task",),
    ),
    "skills": ToolsetSpec(
        name="skills",
        description="List, view, and manage reusable procedural skill documents",
        tools=("skills_list", "skill_view", "skill_manage"),
    ),
    "todo": ToolsetSpec(
        name="todo",
        description="Per-agent revisioned task planning and tracking",
        tools=("todo_list",),
    ),
    "memory": ToolsetSpec(
        name="memory",
        description="Curated cross-session memory backed by MemoryStore",
        tools=("memory",),
    ),
    "session_search": ToolsetSpec(
        name="session_search",
        description="Search, browse, and recall past conversations via SessionStore",
        tools=("session_search",),
    ),
    "clarify": ToolsetSpec(
        name="clarify",
        description="Ask structured clarifying questions via ClarifyHandler",
        tools=("clarify",),
    ),
    "mcp": ToolsetSpec(
        name="mcp",
        description="Tools discovered from configured MCP servers",
        tools=(),
    ),
    "context_engine": ToolsetSpec(
        name="context_engine",
        description="Runtime tools exposed by the active ContextEngine",
        tools=(),
    ),
    "coding": ToolsetSpec(
        name="coding",
        description="Coding-focused bundle: file, terminal, code_execution, skills, todo, delegation, memory, session_search",
        tools=(),
        includes=(
            "file",
            "terminal",
            "code_execution",
            "skills",
            "todo",
            "delegation",
            "memory",
            "session_search",
        ),
    ),
    "core": ToolsetSpec(
        name="core",
        description="Default enterprise bundle: all retained core toolsets plus context_engine and mcp",
        tools=(),
        includes=(
            "file",
            "terminal",
            "code_execution",
            "delegation",
            "skills",
            "todo",
            "memory",
            "session_search",
            "clarify",
            "context_engine",
            "mcp",
        ),
    ),
}

BUILTIN_TOOLSETS: Mapping[str, ToolsetSpec] = MappingProxyType(_BUILTIN_TOOLSETS_DICT)
BUILTIN_TOOLSET_NAMES: frozenset[str] = frozenset(_BUILTIN_TOOLSETS_DICT)


def get_toolset(name: str, *, registry: Optional[ToolRegistry] = None) -> Optional[ToolsetSpec]:
    """Return the resolved ``ToolsetSpec`` for *name* (static + registry tools/aliases)."""
    if name == "mcp":
        mcp_tools: list[str] = []
        if registry is not None:
            mcp_tools = sorted(
                e.name
                for e in registry.list_tools()
                if e.toolset == "mcp" or e.toolset.startswith("mcp-")
            )
        return ToolsetSpec(
            name="mcp",
            description=_BUILTIN_TOOLSETS_DICT["mcp"].description,
            tools=tuple(mcp_tools),
        )

    static = _BUILTIN_TOOLSETS_DICT.get(name)
    custom = registry.get_custom_toolset(name) if registry is not None else None
    aliases = registry.get_toolset_aliases() if registry is not None else {}

    if static is not None or custom is not None:
        base = custom or static
        assert base is not None
        merged = set(base.tools)
        if registry is not None:
            merged.update(registry.get_tool_names_for_toolset(name))
            alias_target = aliases.get(name)
            if alias_target and alias_target != name:
                merged.update(registry.get_tool_names_for_toolset(alias_target))
        return ToolsetSpec(
            name=name,
            description=base.description,
            tools=tuple(sorted(merged)),
            includes=base.includes,
        )

    if registry is None:
        return None

    direct = registry.get_tool_names_for_toolset(name)
    if direct:
        return ToolsetSpec(name=name, description=f"Registered toolset: {name}", tools=tuple(direct))

    alias_target = aliases.get(name)
    if alias_target:
        aliased = registry.get_tool_names_for_toolset(alias_target)
        return ToolsetSpec(
            name=name,
            description=f"Toolset alias '{name}' -> '{alias_target}'",
            tools=tuple(aliased),
        )
    return None


def get_all_toolset_names(*, registry: Optional[ToolRegistry] = None) -> list[str]:
    """Sorted list of all built-in + registry-defined toolset names."""
    names = set(_BUILTIN_TOOLSETS_DICT.keys())
    if registry is not None:
        names.update(registry.get_registered_toolset_names())
        names.update(registry.get_toolset_aliases().keys())
    return sorted(names)


def validate_toolset(name: str, *, registry: Optional[ToolRegistry] = None) -> bool:
    """True if *name* is ``all``/``*`` or resolves to a known toolset."""
    return name in {"all", "*"} or get_toolset(name, registry=registry) is not None


def resolve_toolset(
    name: str,
    *,
    registry: Optional[ToolRegistry] = None,
    visited: Optional[set[str]] = None,
) -> list[str]:
    """Recursively resolve a toolset (and its includes) to a sorted list of tool names."""
    if visited is None:
        visited = set()
    if name in {"all", "*"}:
        all_tools: set[str] = set()
        for ts_name in get_all_toolset_names(registry=registry):
            all_tools.update(resolve_toolset(ts_name, registry=registry, visited=visited.copy()))
        if registry is not None:
            all_tools.update(registry.list_tool_names())
        return sorted(all_tools)

    if name in visited:
        return []
    visited.add(name)

    spec = get_toolset(name, registry=registry)
    if spec is None:
        return []

    tools: set[str] = set(spec.tools)
    for inc in spec.includes:
        tools.update(resolve_toolset(inc, registry=registry, visited=visited))
    return sorted(tools)


def select_tool_names(
    registry: ToolRegistry,
    *,
    enabled_toolsets: Optional[Iterable[str]] = None,
    disabled_toolsets: Optional[Iterable[str]] = None,
    enabled_tools: Optional[Iterable[str]] = None,
    disabled_tools: Optional[Iterable[str]] = None,
) -> set[str]:
    """Compute the final set of selected tool names for a session/agent.

    Precedence:
    1. If ``enabled_tools`` is provided AND ``enabled_toolsets`` is None, start
       with ``set(enabled_tools)``.
    2. If ``enabled_toolsets`` is provided, expand all named toolsets; if
       ``enabled_tools`` is also provided, union those explicit tool names in.
    3. If both ``enabled_toolsets`` and ``enabled_tools`` are None, start with
       all tools registered in ``registry``.
    4. Subtract every tool belonging to any toolset in ``disabled_toolsets``.
    5. Subtract every tool name in ``disabled_tools``.
    6. Keep only tools actually registered in ``registry``.
    """
    registered = set(registry.list_tool_names())
    selected: set[str] = set()

    enabled_ts_list = list(enabled_toolsets) if enabled_toolsets is not None else None
    enabled_tools_list = list(enabled_tools) if enabled_tools is not None else None

    if enabled_ts_list is not None:
        for ts_name in enabled_ts_list:
            selected.update(resolve_toolset(ts_name, registry=registry))
        if enabled_tools_list is not None:
            selected.update(enabled_tools_list)
    elif enabled_tools_list is not None:
        selected.update(enabled_tools_list)
    else:
        selected.update(registered)

    if disabled_toolsets:
        for ts_name in disabled_toolsets:
            if ts_name in {"core", "coding"}:
                # Composite bundles don't own individual tools; only drop explicit non-core tools if any.
                continue
            selected.difference_update(resolve_toolset(ts_name, registry=registry))

    if disabled_tools:
        selected.difference_update(disabled_tools)

    return selected & registered


__all__ = [
    "BUILTIN_TOOLSETS",
    "BUILTIN_TOOLSET_NAMES",
    "CORE_TOOL_NAMES",
    "get_all_toolset_names",
    "get_toolset",
    "resolve_toolset",
    "select_tool_names",
    "validate_toolset",
]
