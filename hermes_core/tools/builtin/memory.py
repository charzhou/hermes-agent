"""Memory tool wired strictly to the injected ``MemoryStore`` protocol.

Supports atomic batch ``operations`` (``add``, ``patch``, ``remove``) as well as
single-operation calls (``add``, ``write``, ``patch``, ``remove``, ``read``,
``list``, ``search``) against caller-injected ``MemoryStore`` instances.
Zero global state, zero disk assumptions, zero ``~/.hermes`` access.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Optional

from hermes_core.runtime.protocols import MemoryEntry, MemoryStore
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

MAX_ENTRY_CHARS = 8000
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _derive_key(content: str, existing_keys: set[str]) -> str:
    """Create a readable, collision-free key when an ``add`` call omits ``key``."""
    words = [w for w in _SLUG_RE.sub(" ", content.lower()).split() if len(w) > 1][:4]
    prefix = "_".join(words)[:32] or "entry"
    digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:6]
    candidate = f"{prefix}_{digest}"
    n = 1
    while candidate in existing_keys:
        n += 1
        candidate = f"{prefix}_{digest}_{n}"
    return candidate


def _entry_dict(entry: MemoryEntry) -> dict[str, Any]:
    return {
        "key": entry.key,
        "namespace": entry.namespace,
        "content": entry.content,
        "updated_at": entry.updated_at,
    }


def _find_matching_entries(
    store: MemoryStore,
    namespace: str,
    *,
    key: Optional[str] = None,
    old_text: Optional[str] = None,
) -> tuple[list[MemoryEntry], Optional[str]]:
    if key:
        found = store.read(key, namespace=namespace)
        if found is None:
            return [], f"Memory entry key '{key}' not found in '{namespace}'."
        return [found], None
    if not old_text:
        return [], "Either 'key' or 'old_text' is required to locate the memory entry."
    entries = store.list_entries(namespace=namespace)
    exact_key = [e for e in entries if e.key == old_text]
    if exact_key:
        return exact_key, None
    matches = [e for e in entries if old_text in e.content]
    if not matches:
        return [], f"No entry in '{namespace}' matched old_text={old_text!r}."
    if len(matches) > 1:
        keys = ", ".join(e.key for e in matches[:5])
        return [], (
            f"Multiple entries ({len(matches)}) in '{namespace}' matched old_text={old_text!r} "
            f"(keys: {keys}). Provide a more specific old_text or an explicit key."
        )
    return matches, None


def _apply_single_op(
    store: MemoryStore,
    namespace: str,
    op: dict[str, Any],
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    action = str(op.get("action") or "").strip().lower()
    key = str(op.get("key") or "").strip() or None
    content = op.get("content")
    if content is None and op.get("new_text") is not None:
        content = op.get("new_text")
    old_text = op.get("old_text")

    if action == "replace":
        return None, (
            "'replace' is not available; use 'patch' with old_text and content, "
            "or 'write' with key and content."
        )

    if action in ("add", "write"):
        if not isinstance(content, str) or not content.strip():
            return None, f"Non-empty 'content' is required for '{action}'."
        cleaned = content.strip()
        if len(cleaned) > MAX_ENTRY_CHARS:
            return None, f"Memory content exceeds {MAX_ENTRY_CHARS:,} characters."
        existing_entries = store.list_entries(namespace=namespace)
        if action == "add" and key is None:
            for existing in existing_entries:
                if existing.content.strip() == cleaned:
                    return {"action": "add", "key": existing.key, "status": "unchanged"}, None
            key = _derive_key(cleaned, {e.key for e in existing_entries})
        elif key is None:
            key = _derive_key(cleaned, {e.key for e in existing_entries})
        saved = store.write(key, cleaned, namespace=namespace)
        return {"action": action, "key": saved.key, "status": "written"}, None

    if action == "append":
        if not isinstance(content, str) or not content.strip():
            return None, "Non-empty 'content' is required for 'append'."
        target_key = key or "notes"
        saved = store.append(target_key, content.strip(), namespace=namespace)
        return {"action": "append", "key": saved.key, "status": "appended"}, None

    if action == "patch":
        if not isinstance(content, str):
            return None, "'content' is required for 'patch'."
        matches, err = _find_matching_entries(store, namespace, key=key, old_text=old_text)
        if err:
            return None, err
        entry = matches[0]
        if old_text:
            occurrences = entry.content.count(old_text)
            if occurrences == 0:
                return None, f"old_text {old_text!r} not found in entry '{entry.key}'."
            if occurrences > 1:
                return None, (
                    f"old_text {old_text!r} matched {occurrences} times in entry '{entry.key}'; "
                    "provide more surrounding text to make it unique."
                )
            updated = entry.content.replace(old_text, content, 1)
        else:
            updated = content
        updated = updated.strip()
        if not updated:
            store.delete(entry.key, namespace=namespace)
            return {"action": "patch", "key": entry.key, "status": "removed_empty"}, None
        if len(updated) > MAX_ENTRY_CHARS:
            return None, f"Patched entry exceeds {MAX_ENTRY_CHARS:,} characters."
        store.write(entry.key, updated, namespace=namespace)
        return {"action": "patch", "key": entry.key, "status": "patched"}, None

    if action in ("remove", "delete"):
        matches, err = _find_matching_entries(store, namespace, key=key, old_text=old_text)
        if err:
            return None, err
        entry = matches[0]
        removed = store.delete(entry.key, namespace=namespace)
        return {"action": "remove", "key": entry.key, "status": "removed" if removed else "not_found"}, None

    return None, f"Unknown memory action '{action}'. Use: add, patch, remove, write, append, read, list, search."


def memory_tool(
    *,
    store: Optional[MemoryStore],
    action: Optional[str] = None,
    target: str = "memory",
    key: Optional[str] = None,
    content: Optional[str] = None,
    old_text: Optional[str] = None,
    new_text: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 20,
    operations: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Execute a memory operation or batch against *store*."""
    if store is None:
        return tool_error(
            "Memory store is not configured in this execution context.",
            success=False,
        )

    namespace = str(target or "memory").strip() or "memory"

    # Read-only convenience shapes
    norm_action = str(action or "").strip().lower()
    if norm_action == "list" or (not norm_action and not operations and query is None and key is None and content is None):
        entries = store.list_entries(namespace=namespace)
        return json.dumps(
            {
                "success": True,
                "target": namespace,
                "count": len(entries),
                "entries": [_entry_dict(e) for e in entries],
            },
            ensure_ascii=False,
        )

    if norm_action == "read":
        if key:
            found = store.read(key, namespace=namespace)
            if found is None:
                return tool_error(f"Memory key '{key}' not found in '{namespace}'.", success=False)
            return json.dumps({"success": True, "entry": _entry_dict(found)}, ensure_ascii=False)
        entries = store.list_entries(namespace=namespace)
        return json.dumps(
            {
                "success": True,
                "target": namespace,
                "count": len(entries),
                "entries": [_entry_dict(e) for e in entries],
            },
            ensure_ascii=False,
        )

    if norm_action == "search" or (not norm_action and not operations and query is not None):
        q = str(query or content or "").strip()
        if not q:
            return tool_error("search requires a non-empty 'query'.", success=False)
        try:
            bounded_limit = max(1, min(100, int(limit)))
        except (TypeError, ValueError):
            bounded_limit = 20
        hits = store.search(q, namespace=namespace, limit=bounded_limit)
        return json.dumps(
            {
                "success": True,
                "target": namespace,
                "query": q,
                "count": len(hits),
                "entries": [_entry_dict(e) for e in hits],
            },
            ensure_ascii=False,
        )

    # Batch operations
    if operations is not None:
        if not isinstance(operations, list) or not operations:
            return tool_error(
                "operations must be a non-empty list of {action, key?, content?, old_text?} objects.",
                success=False,
            )
        results: list[dict[str, Any]] = []
        for idx, op in enumerate(operations, start=1):
            if not isinstance(op, dict):
                return tool_error(f"operations[{idx}] must be an object.", success=False)
            op_ns = op.get("target")
            if op_ns is not None and str(op_ns).strip() != namespace:
                return tool_error(
                    f"Operation {idx} names target '{op_ns}' which differs from top-level target '{namespace}'. "
                    "Use separate calls for different namespaces.",
                    success=False,
                )
            res, err = _apply_single_op(store, namespace, op)
            if err:
                current = [_entry_dict(e) for e in store.list_entries(namespace=namespace)]
                return tool_error(
                    f"Operation {idx} failed: {err}",
                    success=False,
                    applied=results,
                    current_entries=current,
                )
            if res is not None:
                results.append(res)

        current = store.list_entries(namespace=namespace)
        total_chars = sum(len(e.content) for e in current)
        return json.dumps(
            {
                "success": True,
                "target": namespace,
                "applied": results,
                "entry_count": len(current),
                "total_chars": total_chars,
            },
            ensure_ascii=False,
        )

    # Single mutation fallback
    if not norm_action:
        return tool_error(
            "Missing required parameter: 'operations' (list of {action, key?, content?, old_text?}) "
            "or top-level 'action'.",
            success=False,
        )
    res, err = _apply_single_op(
        store,
        namespace,
        {
            "action": norm_action,
            "key": key,
            "content": content,
            "new_text": new_text,
            "old_text": old_text,
        },
    )
    if err:
        current = [_entry_dict(e) for e in store.list_entries(namespace=namespace)]
        return tool_error(err, success=False, current_entries=current)
    current = store.list_entries(namespace=namespace)
    return json.dumps(
        {
            "success": True,
            "target": namespace,
            "result": res,
            "entry_count": len(current),
            "total_chars": sum(len(e.content) for e in current),
        },
        ensure_ascii=False,
    )


# Note: static description does NOT name tools from other toolsets (e.g. skill_manage / session_search).
# Cross-references are injected dynamically by hermes_core.tools.schemas only when those tools are enabled.
MEMORY_SCHEMA: dict[str, Any] = {
    "name": "memory",
    "description": (
        "Read, search, or save durable facts to persistent memory across sessions. "
        "Memory is injected into future prompts, so keep entries compact and high-signal.\n\n"
        "HOW: apply changes to one target namespace in ONE call via 'operations' "
        "(each item: {action: 'add'|'patch'|'remove', key?, content?, old_text?}), "
        "or use action='list'/'read'/'search' to inspect existing entries.\n\n"
        "TARGETS: 'user' = user profile/preferences; 'memory' = agent notes, environment facts, "
        "conventions, and standing lessons.\n\n"
        "SKIP: trivial/obvious info, raw data dumps, or transient per-task progress."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "Target memory namespace ('memory' for agent notes, 'user' for user profile).",
                "default": "memory",
            },
            "operations": {
                "type": "array",
                "description": (
                    "List of memory changes applied in order; a single change is a one-item list."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "patch", "remove", "write", "append"],
                        },
                        "key": {
                            "type": "string",
                            "description": "Optional stable entry key (auto-generated on 'add' if omitted).",
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "Required for 'add'/'write'/'append'/'patch'. For 'patch', "
                                "replacement text for the old_text span."
                            ),
                        },
                        "old_text": {
                            "type": "string",
                            "description": (
                                "For 'patch' and 'remove': unique substring identifying the target entry "
                                "(or exact span to replace in 'patch')."
                            ),
                        },
                    },
                    "required": ["action"],
                },
            },
            "action": {
                "type": "string",
                "enum": ["list", "read", "search", "add", "patch", "remove", "write", "append"],
                "description": "Optional single-operation action (use 'list'/'read'/'search' to query).",
            },
            "query": {
                "type": "string",
                "description": "Search query when action='search'.",
            },
            "key": {
                "type": "string",
                "description": "Entry key for single-operation read/write/patch/remove.",
            },
        },
        "required": [],
    },
}


def _check_memory(ctx: Optional[ToolExecutionContext] = None) -> bool:
    return ctx is None or ctx.memory_store is not None


def _handle_memory(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    store = ctx.memory_store if ctx is not None else None
    return memory_tool(
        store=store,
        action=args.get("action"),
        target=args.get("target") or "memory",
        key=args.get("key"),
        content=args.get("content"),
        old_text=args.get("old_text"),
        new_text=args.get("new_text"),
        query=args.get("query"),
        limit=args.get("limit", 20),
        operations=args.get("operations"),
    )


def register_memory_tool(registry: ToolRegistry) -> None:
    """Register the ``memory`` tool into *registry*."""
    registry.register(
        name="memory",
        toolset="memory",
        schema=MEMORY_SCHEMA,
        handler=_handle_memory,
        check_fn=_check_memory,
        emoji="🧠",
        compat_args=("content", "old_text", "new_text", "limit"),
        is_builtin=True,
    )


__all__ = [
    "MAX_ENTRY_CHARS",
    "MEMORY_SCHEMA",
    "memory_tool",
    "register_memory_tool",
]
