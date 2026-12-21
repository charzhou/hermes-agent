"""Session Search tool wired strictly to the injected ``SessionStore`` protocol.

Five invocation shapes inferred from arguments:
1. DISCOVERY (``query``): searches messages across sessions, deduplicated by session.
2. SCROLL (``session_id`` + ``around_message_id``): ±window messages around an index.
3. SEARCH-IN-SESSION (``query`` + ``session_id``): searches inside one session.
4. READ (``session_id`` alone): returns messages (full or head+tail bounded).
5. BROWSE (no args): lists recent sessions with previews.

Zero disk/SQLite coupling: works with any ``SessionStore`` implementation.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from typing import Any, Callable, Optional

from hermes_core.persistence._previews import session_previews
from hermes_core.runtime.protocols import SearchHit, SessionRecord, SessionStore
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

_READ_MAX_CONTENT = 2000
_SCROLL_TOOL_ROW_MAX = 1500
_SCROLL_TEXT_MAX = 8000
_TOOL_ARGS_PREVIEW = 200
_ANCHOR_TOOL_ARGS_MAX = 2000
_EXCLUDE_SESSION_IDS_CAP = 20
_RELATIVE_BOUND_RE = re.compile(r"^(\d+)\s*(h|d|w)$", re.IGNORECASE)
_RELATIVE_UNIT_SECONDS = {"h": 3600, "d": 86400, "w": 604800}
_DATA_URL_RE = re.compile(r"data:[^\s,]*;base64,")


def _format_timestamp(ts: float | str | None) -> str:
    if ts is None:
        return "unknown"
    if isinstance(ts, str) and not ts.replace(".", "").replace("-", "").isdigit():
        return ts
    try:
        return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    except (OSError, ValueError, TypeError):
        return str(ts)


def _parse_time_bound(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if rel := _RELATIVE_BOUND_RE.match(text):
        return time.time() - int(rel.group(1)) * _RELATIVE_UNIT_SECONDS[rel.group(2).lower()]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"invalid time bound: {value!r} (expected ISO date/datetime like 2026-07-01, "
            "or a relative duration like 7d, 24h, 2w)"
        ) from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _clamp_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(lo, min(parsed, hi))


def _content_text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return "" if content is None else str(content)


def _apply_redactor(value: Any, redactor: Optional[Callable[[str], str]]) -> Any:
    if isinstance(value, str):
        if _DATA_URL_RE.match(value):
            return "[inline data omitted]"
        return redactor(value) if redactor is not None else value
    if isinstance(value, list):
        return [_apply_redactor(v, redactor) for v in value]
    if isinstance(value, dict):
        return {k: _apply_redactor(v, redactor) for k, v in value.items()}
    return value


def _slim_tool_calls(tool_calls: Any, cap: int) -> Any:
    if not isinstance(tool_calls, (list, tuple)):
        return tool_calls
    out = []
    for call in tool_calls:
        fn = call.get("function") if isinstance(call, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if args is not None and not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        if isinstance(fn, dict) and args is not None and len(args) > cap:
            call = {**call, "function": {**fn, "arguments": args[:cap] + "…"}}
        out.append(call)
    return out


def _shape_message(
    index: int,
    msg: dict[str, Any],
    *,
    anchor_index: Optional[int] = None,
    max_content_len: Optional[int] = None,
    redactor: Optional[Callable[[str], str]] = None,
    anchor_args_max: Optional[int] = _ANCHOR_TOOL_ARGS_MAX,
) -> dict[str, Any]:
    content = _apply_redactor(msg.get("content"), redactor)
    entry: dict[str, Any] = {
        "id": index,
        "role": msg.get("role", "unknown"),
        "content": content,
    }
    if msg.get("timestamp") is not None:
        entry["timestamp"] = msg["timestamp"]
    for key in ("tool_name", "name", "tool_call_id"):
        if msg.get(key):
            entry["tool_name" if key == "name" else key] = msg[key]
    if msg.get("tool_calls"):
        tcs = _apply_redactor(msg["tool_calls"], redactor)
        is_anchor = anchor_index is not None and index == anchor_index
        cap = anchor_args_max if is_anchor else _TOOL_ARGS_PREVIEW
        entry["tool_calls"] = _slim_tool_calls(tcs, cap) if cap is not None else tcs
    if anchor_index is not None and index == anchor_index:
        entry["anchor"] = True
    if max_content_len and isinstance(content, str) and len(content) > max_content_len:
        entry["content"] = content[:max_content_len] + "…"
        entry["content_truncated"] = True
        entry["original_content_chars"] = len(content)
    return entry


def _session_preview(record: SessionRecord, redactor: Optional[Callable[[str], str]]) -> str:
    for msg in record.messages:
        if msg.get("role") == "user":
            text = _content_text(msg.get("content")).strip()
            if text:
                clipped = text[:160] + ("..." if len(text) > 160 else "")
                return redactor(clipped) if redactor else clipped
    return ""


def _session_meta_block(record: SessionRecord, redactor: Optional[Callable[[str], str]]) -> dict[str, Any]:
    title = record.title
    if title and redactor:
        title = redactor(title)
    return {
        "when": _format_timestamp(record.created_at),
        "updated": _format_timestamp(record.updated_at),
        "model": record.model or "unknown",
        "title": title,
    }


def _scroll_session(
    store: SessionStore,
    session_id: str,
    around_message_id: Any,
    window: int,
    *,
    redactor: Optional[Callable[[str], str]] = None,
) -> str:
    try:
        anchor = int(around_message_id)
    except (TypeError, ValueError):
        return tool_error("scroll requires integer around_message_id", success=False)
    window = _clamp_int(window, 5, 1, 20)
    record = store.get_session(session_id)
    if record is None:
        return tool_error(f"session_id not found: {session_id}", success=False)
    total = len(record.messages)
    if total == 0:
        return tool_error(f"session '{session_id}' contains no messages", success=False)
    clamped = max(0, min(anchor, total - 1))
    start = max(0, clamped - window)
    end = min(total, clamped + window + 1)
    shaped = [
        _shape_message(
            idx,
            record.messages[idx],
            anchor_index=clamped,
            anchor_args_max=None,
            max_content_len=(
                None
                if idx == clamped
                else (_SCROLL_TOOL_ROW_MAX if record.messages[idx].get("role") == "tool" else _SCROLL_TEXT_MAX)
            ),
            redactor=redactor,
        )
        for idx in range(start, end)
    ]
    payload: dict[str, Any] = {
        "success": True,
        "mode": "scroll",
        "session_id": session_id,
        "around_message_id": clamped,
        "session_meta": _session_meta_block(record, redactor),
        "window": window,
        "messages": shaped,
        "messages_before": start,
        "messages_after": max(0, total - end),
    }
    if clamped != anchor:
        payload["warning"] = f"around_message_id {anchor} out of range; snapped to {clamped}."
    return json.dumps(payload, ensure_ascii=False)


def _read_session(
    store: SessionStore,
    session_id: str,
    *,
    head: int = 20,
    tail: int = 20,
    redactor: Optional[Callable[[str], str]] = None,
) -> str:
    record = store.get_session(session_id)
    if record is None:
        return tool_error(f"session_id not found: {session_id}", success=False)
    total = len(record.messages)
    truncated = total > head + tail
    if truncated:
        indices = list(range(head)) + list(range(total - tail, total))
    else:
        indices = list(range(total))
    shaped = [
        _shape_message(idx, record.messages[idx], max_content_len=_READ_MAX_CONTENT, redactor=redactor)
        for idx in indices
    ]
    payload: dict[str, Any] = {
        "success": True,
        "mode": "read",
        "session_id": session_id,
        "session_meta": _session_meta_block(record, redactor),
        "message_count": total,
        "truncated": truncated,
        "messages": shaped,
    }
    if truncated:
        payload["message"] = (
            f"Session has {total} messages; showing first {head} + last {tail}. "
            "Pass around_message_id to scroll the middle."
        )
    return json.dumps(payload, ensure_ascii=False)


def _browse_sessions(
    store: SessionStore,
    limit: int,
    *,
    current_session_id: Optional[str] = None,
    redactor: Optional[Callable[[str], str]] = None,
) -> str:
    records = session_previews(store, limit + 5)
    filtered = [(r, n) for r, n in records if not current_session_id or r.session_id != current_session_id][:limit]
    results = [
        {
            "session_id": r.session_id,
            "title": redactor(r.title) if (r.title and redactor) else r.title,
            "model": r.model,
            "created_at": _format_timestamp(r.created_at),
            "updated_at": _format_timestamp(r.updated_at),
            "message_count": count if count is not None else len(r.messages),
            "preview": _session_preview(r, redactor),
        }
        for r, count in filtered
    ]
    return json.dumps(
        {
            "success": True,
            "mode": "browse",
            "results": results,
            "count": len(results),
            "message": (
                f"Showing {len(results)} most recent session(s). "
                "Pass query= to search, or session_id + around_message_id to scroll."
            ),
        },
        ensure_ascii=False,
    )


def _hydrate_hit(
    store: SessionStore,
    hit: SearchHit,
    detail: str,
    *,
    redactor: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    record = store.get_session(hit.session_id)
    full = detail == "full"
    snippet = redactor(hit.snippet) if redactor else hit.snippet
    if record is None:
        return {
            "session_id": hit.session_id,
            "when": _format_timestamp(hit.timestamp),
            "title": hit.session_title,
            "matched_role": hit.role,
            "match_message_id": hit.message_index,
            "snippet": snippet,
            "messages": [],
            "detail": detail,
        }
    total = len(record.messages)
    anchor = max(0, min(hit.message_index, max(0, total - 1)))
    if full:
        start = max(0, anchor - 5)
        end = min(total, anchor + 6)
        window_indices = range(start, end)
        bookend_start = [
            _shape_message(i, record.messages[i], max_content_len=1200, redactor=redactor)
            for i in range(min(3, total))
        ]
        bookend_end = [
            _shape_message(i, record.messages[i], max_content_len=1200, redactor=redactor)
            for i in range(max(0, total - 3), total)
        ]
    else:
        start, end = anchor, min(total, anchor + 1)
        window_indices = range(start, end)
        bookend_start, bookend_end = [], []
    messages = [
        _shape_message(
            i,
            record.messages[i],
            anchor_index=anchor,
            max_content_len=4000,
            redactor=redactor,
        )
        for i in window_indices
    ]
    return {
        "session_id": hit.session_id,
        "when": _format_timestamp(record.created_at),
        "model": record.model or "unknown",
        "title": redactor(record.title) if (record.title and redactor) else record.title,
        "matched_role": hit.role,
        "match_message_id": hit.message_index,
        "snippet": snippet,
        "bookend_start": bookend_start,
        "messages": messages,
        "bookend_end": bookend_end,
        "messages_before": start,
        "messages_after": max(0, total - end),
        "detail": detail,
    }


def _in_time_window(
    ts: Optional[float], after_ts: Optional[float], before_ts: Optional[float]
) -> bool:
    if after_ts is None and before_ts is None:
        return True
    if ts is None:
        return False
    return (after_ts is None or ts >= after_ts) and (before_ts is None or ts < before_ts)


def session_search_tool(
    *,
    store: Optional[SessionStore],
    query: str = "",
    role_filter: Optional[str] = None,
    limit: Optional[int] = None,
    current_session_id: Optional[str] = None,
    session_id: Optional[str] = None,
    around_message_id: Optional[int] = None,
    window: int = 5,
    sort: Optional[str] = None,
    detail: str = "adaptive",
    after: Optional[str] = None,
    before: Optional[str] = None,
    exclude_session_ids: Optional[list[str]] = None,
    redactor: Optional[Callable[[str], str]] = None,
) -> str:
    """Execute session discovery, in-session search, scroll, read, or browse."""
    if store is None:
        return tool_error(
            "Session store is not configured in this execution context.",
            success=False,
        )

    sid = session_id.strip() if isinstance(session_id, str) else ""
    has_query = isinstance(query, str) and bool(query.strip())

    if sid and around_message_id is not None:
        return _scroll_session(store, sid, around_message_id, window, redactor=redactor)
    if sid and not has_query:
        return _read_session(store, sid, redactor=redactor)

    resolved_limit = _clamp_int(limit, 3 if has_query else 10, 1, 10)
    if not has_query:
        return _browse_sessions(
            store, resolved_limit, current_session_id=current_session_id, redactor=redactor
        )

    try:
        after_ts = _parse_time_bound(after)
        before_ts = _parse_time_bound(before)
    except ValueError as exc:
        return tool_error(str(exc), success=False)

    roles: Optional[list[str]] = None
    if isinstance(role_filter, str) and role_filter.strip():
        roles = [r.strip() for r in role_filter.split(",") if r.strip()] or None
    if roles is None:
        roles = ["user", "assistant"]

    sort_norm = sort.strip().lower() if isinstance(sort, str) else None
    sort_norm = sort_norm if sort_norm in ("newest", "oldest") else None
    detail_mode = "full" if str(detail or "").strip().lower() == "full" else "adaptive"

    # Search inside one session
    if sid:
        if store.get_session(sid) is None:
            return tool_error(f"session_id not found: {sid}", success=False)
        hits = store.search_messages(query.strip(), limit=resolved_limit * 3, session_id=sid, roles=roles)
        hits = [h for h in hits if _in_time_window(h.timestamp or None, after_ts, before_ts)]
        if sort_norm == "newest":
            hits.sort(key=lambda h: (h.timestamp, h.message_index), reverse=True)
        elif sort_norm == "oldest":
            hits.sort(key=lambda h: (h.timestamp, h.message_index))
        selected = hits[:resolved_limit]
        results = [
            _hydrate_hit(
                store,
                h,
                "full" if (detail_mode == "full" or idx == 0) else "compact",
                redactor=redactor,
            )
            for idx, h in enumerate(selected)
        ]
        return json.dumps(
            {
                "success": True,
                "mode": "search_session",
                "session_id": sid,
                "query": query.strip(),
                "detail": detail_mode,
                "results": results,
                "count": len(results),
            },
            ensure_ascii=False,
        )

    # Cross-session discovery
    excluded = set()
    if current_session_id:
        excluded.add(current_session_id)
    if isinstance(exclude_session_ids, (list, tuple)):
        for item in exclude_session_ids[:_EXCLUDE_SESSION_IDS_CAP]:
            if isinstance(item, str) and item.strip():
                excluded.add(item.strip())

    raw_hits = store.search_messages(query.strip(), limit=max(50, resolved_limit * 10), roles=roles)
    if sort_norm == "newest":
        raw_hits = sorted(raw_hits, key=lambda h: (h.timestamp, h.message_index), reverse=True)
    elif sort_norm == "oldest":
        raw_hits = sorted(raw_hits, key=lambda h: (h.timestamp, h.message_index))

    deduped: list[SearchHit] = []
    seen_sessions: set[str] = set()
    for hit in raw_hits:
        if hit.session_id in excluded or hit.session_id in seen_sessions:
            continue
        if after_ts is not None or before_ts is not None:
            rec = store.get_session(hit.session_id)
            ts = rec.created_at if rec is not None else hit.timestamp
            if not _in_time_window(ts, after_ts, before_ts):
                continue
        seen_sessions.add(hit.session_id)
        deduped.append(hit)
        if len(deduped) >= resolved_limit:
            break

    results = [
        _hydrate_hit(
            store,
            hit,
            "full" if (detail_mode == "full" or idx == 0) else "compact",
            redactor=redactor,
        )
        for idx, hit in enumerate(deduped)
    ]
    payload: dict[str, Any] = {
        "success": True,
        "mode": "discover",
        "query": query.strip(),
        "detail": detail_mode,
        "results": results,
        "count": len(results),
    }
    if not results:
        payload["message"] = "No matching past sessions found."
    return json.dumps(payload, ensure_ascii=False)


SESSION_SEARCH_SCHEMA: dict[str, Any] = {
    "name": "session_search",
    "description": (
        "Search or read past conversation sessions, or scroll around a message inside one. "
        "Five shapes picked by args: `query` = discovery across sessions; "
        "`session_id` + `around_message_id` = scroll window around a message; "
        "`query` + `session_id` = search inside one session; "
        "`session_id` alone = read a session; no args = browse recent sessions. "
        "Results return stored transcript messages directly without LLM summarization."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords or phrase to search for in past conversations.",
            },
            "limit": {
                "type": "integer",
                "description": "Max sessions or matches to return (discovery default 3, browse default 10, max 10).",
                "maximum": 10,
            },
            "sort": {
                "type": "string",
                "enum": ["newest", "oldest"],
                "description": "Optional temporal sort bias ('newest' or 'oldest'). Omit for relevance ranking.",
            },
            "detail": {
                "type": "string",
                "enum": ["adaptive", "full"],
                "description": "'adaptive' hydrates the top result fully; 'full' hydrates every result.",
                "default": "adaptive",
            },
            "after": {
                "type": "string",
                "description": "Inclusive lower time bound (ISO date/datetime or relative like '7d', '24h', '2w').",
            },
            "before": {
                "type": "string",
                "description": "Exclusive upper time bound (ISO date/datetime or relative like '7d').",
            },
            "exclude_session_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Session IDs already inspected to exclude from discovery results.",
                "maxItems": _EXCLUDE_SESSION_IDS_CAP,
            },
            "session_id": {
                "type": "string",
                "description": "Target session ID to read, search within, or scroll.",
            },
            "around_message_id": {
                "type": "integer",
                "description": "Message index to center a scroll window on.",
            },
            "window": {
                "type": "integer",
                "description": "Number of messages on each side of the anchor when scrolling.",
                "default": 5,
                "minimum": 1,
                "maximum": 20,
            },
            "role_filter": {
                "type": "string",
                "description": "Optional comma-separated roles (default 'user,assistant').",
            },
        },
        "required": [],
    },
}


def _check_session_search(ctx: Optional[ToolExecutionContext] = None) -> bool:
    return ctx is None or ctx.session_store is not None


def _handle_session_search(
    args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None
) -> str:
    store = ctx.session_store if ctx is not None else None
    current_sid = ctx.session_id if ctx is not None and ctx.session_id else None
    raw_redactor = ctx.redactor if ctx is not None else None
    if raw_redactor is not None and not callable(raw_redactor) and hasattr(raw_redactor, "redact"):
        redactor = raw_redactor.redact
    elif callable(raw_redactor):
        redactor = raw_redactor
    else:
        redactor = None
    raw_window = args.get("window")
    return session_search_tool(
        store=store,
        query=args.get("query") or "",
        role_filter=args.get("role_filter"),
        limit=args.get("limit"),
        current_session_id=current_sid,
        session_id=args.get("session_id"),
        around_message_id=args.get("around_message_id"),
        window=5 if raw_window is None else raw_window,
        sort=args.get("sort"),
        detail=args.get("detail", "adaptive"),
        after=args.get("after"),
        before=args.get("before"),
        exclude_session_ids=args.get("exclude_session_ids"),
        redactor=redactor,
    )


def register_session_search_tool(registry: ToolRegistry) -> None:
    """Register the ``session_search`` tool into *registry*."""
    registry.register(
        name="session_search",
        toolset="session_search",
        schema=SESSION_SEARCH_SCHEMA,
        handler=_handle_session_search,
        check_fn=_check_session_search,
        emoji="🔍",
        is_builtin=True,
    )


__all__ = [
    "SESSION_SEARCH_SCHEMA",
    "register_session_search_tool",
    "session_search_tool",
]
