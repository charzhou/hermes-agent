"""Todo tool: per-agent, thread-safe revisioned task list for multi-step work.

State lives strictly on a per-agent ``TodoStore`` instance (injected via
``ToolExecutionContext.todo_store``) — never in module globals.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Optional

from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

VALID_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "completed", "cancelled"})
MAX_TODO_CONTENT_CHARS = 4000
MAX_TODO_ITEMS = 256
MAX_TODO_RESULT_CHARS = 512_000
_TRUNCATION_MARKER = "… [truncated]"
TODO_INJECTION_HEADER = "[Your active task list was preserved across context compression]"
TODO_INJECTION_FOOTER = "[End of preserved task list]"
_STATUS_MARKERS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]", "cancelled": "[~]"}
_ACTIVE_STATUSES = frozenset({"pending", "in_progress"})


class TodoStore:
    """Thread-safe, in-memory todo list (one instance per ``AIAgent``).

    List position is priority; items are ``{id, content, status, parent?}``.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: list[dict[str, str]] = []
        self._revision: int = 0

    def _fresh_items(self, todos: list[dict[str, Any]]) -> list[dict[str, str]]:
        return self._normalize_order([self._validate(t) for t in self._dedupe_by_id(todos)])

    def write(self, todos: list[dict[str, Any]], merge: bool = False) -> list[dict[str, str]]:
        """Replace the list (default) or merge by id; returns full list after writing."""
        with self._lock:
            before = [item.copy() for item in self._items]
            try:
                if merge:
                    self._merge(todos)
                else:
                    self._items = self._fresh_items(todos)
            except ValueError:
                self._items = before
                raise
            self._settle()
            if self._items != before:
                self._revision += 1
            return [item.copy() for item in self._items]

    def _settle(self) -> None:
        del self._items[MAX_TODO_ITEMS:]
        self._sanitize_parents(self._items)

    def _merge(self, todos: list[dict[str, Any]]) -> None:
        existing = {item["id"]: item for item in self._items}
        for t in self._dedupe_by_id(todos):
            if not isinstance(t, dict):
                continue
            item_id = str(t.get("id", "")).strip()
            if not item_id:
                continue
            cur = existing.get(item_id)
            if cur is None:
                validated = self._validate(t)
                existing[validated["id"]] = validated
                self._items.append(validated)
                continue
            if t.get("content"):
                cur["content"] = self._cap_content(str(t["content"]).strip())
            if t.get("status") and str(t["status"]).strip().lower() in VALID_STATUSES:
                cur["status"] = str(t["status"]).strip().lower()
            if "parent" in t:
                parent = str(t["parent"] or "").strip()
                if parent and parent != item_id:
                    cur["parent"] = parent
                else:
                    cur.pop("parent", None)
        rebuilt = {item["id"]: existing.get(item["id"], item) for item in self._items}
        self._items = self._normalize_order(list(rebuilt.values()))

    def read(self) -> list[dict[str, str]]:
        with self._lock:
            return [item.copy() for item in self._items]

    def has_items(self) -> bool:
        with self._lock:
            return bool(self._items)

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"todos": [item.copy() for item in self._items], "revision": self._revision}

    def restore(self, todos: list[dict[str, Any]], *, revision: Any = 0) -> list[dict[str, str]]:
        with self._lock:
            self._items = self._fresh_items(todos)
            self._settle()
            try:
                self._revision = max(0, int(revision or 0))
            except (TypeError, ValueError):
                self._revision = 0
            return [item.copy() for item in self._items]

    def clear(self) -> None:
        with self._lock:
            if self._items:
                self._items.clear()
                self._revision += 1

    def format_for_injection(self) -> Optional[str]:
        """Render active items for post-compression injection, or None if none active."""
        with self._lock:
            items = [item.copy() for item in self._items]
        if not items:
            return None
        children: dict[str, list[dict[str, str]]] = {}
        for item in items:
            if item.get("parent"):
                children.setdefault(item["parent"], []).append(item)

        def render(item: dict[str, str], depth: int, out: list[str]) -> bool:
            kid_lines: list[str] = []
            has_active_kid = False
            for kid in children.get(item["id"], []):
                has_active_kid |= render(kid, depth + 1, kid_lines)
            keep = item["status"] in _ACTIVE_STATUSES or has_active_kid
            if keep:
                marker = _STATUS_MARKERS.get(item["status"], "[?]")
                out.append(
                    f"{'  ' * depth}- {marker} {item['id']}. {item['content']} ({item['status']})"
                )
                out.extend(kid_lines)
            return keep

        lines = [TODO_INJECTION_HEADER]
        for item in items:
            if not item.get("parent"):
                render(item, 0, lines)
        if len(lines) <= 1:
            return None
        lines.append(TODO_INJECTION_FOOTER)
        return "\n".join(lines)

    @staticmethod
    def _cap_content(content: str) -> str:
        if len(content) > MAX_TODO_CONTENT_CHARS:
            return content[: MAX_TODO_CONTENT_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        return content

    @staticmethod
    def _validate(item: dict[str, Any]) -> dict[str, str]:
        if not isinstance(item, dict):
            return {"id": "?", "content": "(invalid item)", "status": "pending"}
        item_id = str(item.get("id", "")).strip() or "?"
        content = str(item.get("content", "")).strip()
        if not content:
            raise ValueError(
                f"Todo item '{item_id}' has empty or missing content. "
                "Each item must have a non-empty description."
            )
        status = str(item.get("status", "pending")).strip().lower()
        result = {
            "id": item_id,
            "content": TodoStore._cap_content(content),
            "status": status if status in VALID_STATUSES else "pending",
        }
        parent = str(item.get("parent") or "").strip()
        if parent and parent != item_id:
            result["parent"] = parent
        return result

    @staticmethod
    def _sanitize_parents(items: list[dict[str, str]]) -> None:
        by_id = {item["id"]: item for item in items}
        for item in items:
            if item.get("parent") and item["parent"] not in by_id:
                item.pop("parent", None)
        for item in items:
            walked, node = {item["id"]: item}, item
            while node.get("parent"):
                if node["parent"] in walked:
                    walked[node["parent"]].pop("parent", None)
                    break
                node = by_id[node["parent"]]
                walked[node["id"]] = node

    @staticmethod
    def _dedupe_by_id(todos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        last_index: dict[str, int] = {}
        for i, item in enumerate(todos):
            key = str(item.get("id", "")).strip() if isinstance(item, dict) else f"__invalid_{i}"
            last_index[key or "?"] = i
        return [todos[i] for i in sorted(last_index.values())]

    @staticmethod
    def _normalize_order(items: list[dict[str, str]]) -> list[dict[str, str]]:
        statuses = [item["status"] for item in items]
        if any(item.get("parent") for item in items) or "in_progress" not in statuses:
            return items
        active_index = statuses.index("in_progress")
        if "pending" not in statuses[:active_index]:
            return items
        normalized = items.copy()
        normalized.insert(statuses.index("pending"), normalized.pop(active_index))
        return normalized


def todo_tool(
    todos: Optional[list[dict[str, Any]]] = None,
    merge: bool = False,
    store: Optional[TodoStore] = None,
) -> str:
    """Write *todos* (replace or *merge* by id) or read when None."""
    if store is None:
        return tool_error("TodoStore not initialized in execution context")
    if todos is None:
        items = store.read()
    else:
        if not isinstance(todos, list):
            return tool_error(f"todos must be a list, got {type(todos).__name__}")
        try:
            items = store.write(todos, merge)
        except ValueError as exc:
            return tool_error(str(exc))
    summary: dict[str, int] = {"total": len(items)}
    for status in ("pending", "in_progress", "completed", "cancelled"):
        summary[status] = sum(1 for i in items if i["status"] == status)
    return json.dumps(
        {"todos": items, "revision": store.revision, "summary": summary},
        ensure_ascii=False,
    )


TODO_SCHEMA: dict[str, Any] = {
    "name": "todo_list",
    "description": (
        "Track a task list for multi-step work (3+ steps). Use for complex tasks "
        "with 3+ steps or when the user provides multiple tasks. "
        "For 'all N items' tasks, enumerate every instance as its own checklist "
        "item so none are silently dropped. "
        "Call with no parameters to read the current list.\n"
        "List order is priority. Only ONE item in_progress at a time. "
        "Break large phases into subtasks via parent. "
        "Mark an item completed only after the work is verified done, never "
        "based on intent. If something fails, cancel it and add a revised "
        "item. Always returns the full current list."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Task items to write.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "content": {"type": "string", "description": "Task description"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed", "cancelled"],
                        },
                        "parent": {
                            "type": "string",
                            "description": (
                                "Optional id of another item, making this a nested subtask. "
                                "Omit for top-level."
                            ),
                        },
                    },
                    "required": ["id", "content", "status"],
                },
            },
            "merge": {
                "type": "boolean",
                "description": (
                    "true: update existing items by id, add new ones. "
                    "false: replace the entire list with a fresh plan."
                ),
                "default": False,
            },
        },
        "required": [],
    },
}


def _handle_todo(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    store = ctx.todo_store if ctx is not None else None
    if store is None and ctx is not None:
        store = TodoStore()
        ctx.todo_store = store
    return todo_tool(
        todos=args.get("todos"),
        merge=bool(args.get("merge", False)),
        store=store,
    )


def register_todo_tool(registry: ToolRegistry) -> None:
    """Register the ``todo_list`` tool into *registry*."""
    registry.register(
        name="todo_list",
        toolset="todo",
        schema=TODO_SCHEMA,
        handler=_handle_todo,
        emoji="📋",
        is_builtin=True,
    )


__all__ = [
    "MAX_TODO_CONTENT_CHARS",
    "MAX_TODO_ITEMS",
    "MAX_TODO_RESULT_CHARS",
    "TODO_INJECTION_FOOTER",
    "TODO_INJECTION_HEADER",
    "TODO_SCHEMA",
    "TodoStore",
    "VALID_STATUSES",
    "register_todo_tool",
    "todo_tool",
]
