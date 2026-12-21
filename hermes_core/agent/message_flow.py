"""Strict message-flow invariants, wire sanitization, and mid-turn steering helpers.

Enforces Hermes's core message-flow invariants:
1. Strict role alternation (never two consecutive user or assistant rows unless exempt).
2. Complete tool_call / tool_result pairing (orphan tool results dropped; unanswered
   assistant tool_calls pruned or closed cleanly on interrupt).
3. Assistant reasoning / thinking preservation across merges and turns.
4. Safe ``/steer`` user-message injection as a standalone ``role="user"`` row right after
   the newest tool result — never mutating the system prompt or existing tool rows.
5. Surrogate stripping, JSON tool-call argument repair, deterministic tool_call_id
   uniquification, and clean wire-copy cloning without touching canonical history.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from typing import Any, Callable, Iterable

from hermes_core._accel import NATIVE as _NATIVE
from hermes_core.providers.base import (
    _clean_chat_batch,
    coerce_tool_name,
    deterministic_call_id,
    normalize_finish_reason,
    repair_tool_call_arguments,
    sanitize_surrogates,
)
from hermes_core.runtime.fast_json import (
    fast_dumps_bytes,
    fast_dumps_canonical,
    fast_loads,
)

logger = logging.getLogger(__name__)

# ── Mid-turn /steer framing ──────────────────────────────────────────────────

STEER_MARKER_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user sent while you were working; "
    "not a new delivery when replayed from conversation history]"
)
STEER_MARKER_CLOSE = "[/OUT-OF-BAND USER MESSAGE]"
STEER_DISPLAY_KIND = "steer"

_INTERRUPTED_PLACEHOLDER = "Operation interrupted."

# ── Regexes & constants ──────────────────────────────────────────────────────

_STALE_MARKER_RE = re.compile(r"^\[[A-Za-z_][A-Za-z0-9_.-]*\]$")
_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thinking|reasoning|REASONING_SCRATCHPAD)[^>]*>.*?</(?:think|thinking|reasoning|REASONING_SCRATCHPAD)>",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thinking|reasoning|REASONING_SCRATCHPAD)[^>]*>.*$",
    re.DOTALL | re.IGNORECASE,
)
_TOOLCALL_CLOSED_RE = re.compile(
    r"<TOOLCALL>(?:(?!<TOOLCALL>).)*?</TOOLCALL>",
    re.DOTALL | re.IGNORECASE,
)
_TOOLCALL_UNCLOSED_RE = re.compile(
    r"(?:\A|(?<=\n))([ \t]*)<TOOLCALL>(?:(?!</TOOLCALL>).)*\Z",
    re.DOTALL | re.IGNORECASE,
)
_TOOLCALL_PLACEHOLDER = "[processing...]"

_PROVIDER_TOOL_ID_PREFIXES = ("chatcmpl-tool-",)
_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})

_PERSISTENCE_ONLY_KEYS = frozenset({
    "display_kind",
    "display_metadata",
    "timestamp",
    "finish_reason",
    "api_content",
    "token_count",
    "metadata",
})


# ── Steer helpers ────────────────────────────────────────────────────────────


def format_steer_marker(steer_text: str) -> str:
    """Wrap mid-turn user steer text in Hermes's self-describing out-of-band marker."""
    return f"{STEER_MARKER_OPEN}\n{steer_text.strip()}\n{STEER_MARKER_CLOSE}"


def steer_user_row(steer_text: str) -> dict[str, Any]:
    """Build a standalone ``role="user"`` row for mid-turn steering after tool results.

    Never smears onto a tool row or mutates the system prompt, preserving both
    append-only persistence parity and prompt caching.
    """
    return {
        "role": "user",
        "content": format_steer_marker(steer_text),
        "display_kind": STEER_DISPLAY_KIND,
    }


def inject_steer_after_tool_results(messages: list[dict[str, Any]], steer_text: str) -> bool:
    """Safely append a standalone ``/steer`` user row after a completed tool result run.

    Returns ``True`` when injected, ``False`` if ``steer_text`` is empty or the tail
    is not safe for a standalone user row (e.g. an existing non-steer user row would
    be violated; in that case callers should defer until after the assistant/tool round).
    """
    cleaned = (steer_text or "").strip()
    if not cleaned:
        return False
    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
        # Avoid consecutive user rows: only merge if previous is already a steer row.
        if messages[-1].get("display_kind") == STEER_DISPLAY_KIND:
            existing = str(messages[-1].get("content") or "")
            if existing.endswith(STEER_MARKER_CLOSE):
                head = existing[: -len(STEER_MARKER_CLOSE)].rstrip()
                messages[-1]["content"] = f"{head}\n{cleaned}\n{STEER_MARKER_CLOSE}"
            else:
                messages[-1]["content"] = f"{existing}\n\n{format_steer_marker(cleaned)}"
            return True
        return False
    messages.append(steer_user_row(cleaned))
    return True


# ── Text / think / markup helpers ────────────────────────────────────────────


def strip_think_blocks(text: str | None) -> str:
    """Strip inline ``<think>`` / ``<thinking>`` / ``<reasoning>`` blocks from text."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned


def has_content_after_think_block(text: str | None) -> bool:
    """Return True when ``text`` contains visible non-whitespace characters outside think tags."""
    return bool(strip_think_blocks(text).strip())


def strip_internal_markup(text: str | None) -> str | None:
    """Redact raw ``<TOOLCALL>...</TOOLCALL>`` protocol blocks from user-facing text."""
    if not text or "<toolcall>" not in text.lower():
        return text
    cleaned = _TOOLCALL_CLOSED_RE.sub(_TOOLCALL_PLACEHOLDER, text)
    return _TOOLCALL_UNCLOSED_RE.sub(lambda m: m.group(1) + _TOOLCALL_PLACEHOLDER, cleaned)


def flatten_message_text(content: Any) -> str:
    """Extract plain text from a string or multimodal list content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


# ── Surrogate & wire payload sanitization ────────────────────────────────────


def _fix_str_field(container: Any, key: Any, fix: Callable[[str], str]) -> bool:
    value = container.get(key) if isinstance(container, dict) else container[key]
    if not isinstance(value, str):
        return False
    fixed = fix(value)
    if fixed == value:
        return False
    container[key] = fixed
    return True


def sanitize_structure_surrogates(payload: Any) -> bool:
    """Replace lone surrogates across nested dicts/lists in place."""
    changed = False
    stack = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str):
                    if not value.isascii():
                        fixed = sanitize_surrogates(value)
                        if fixed != value:
                            node[key] = fixed
                            changed = True
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                if isinstance(value, str):
                    if not value.isascii():
                        fixed = sanitize_surrogates(value)
                        if fixed != value:
                            node[idx] = fixed
                            changed = True
                elif isinstance(value, (dict, list)):
                    stack.append(value)
    return changed


def sanitize_messages_surrogates(messages: list[dict[str, Any]]) -> bool:
    """Sanitize lone surrogates across all string fields in a message list in place."""
    return sanitize_structure_surrogates(messages)


def _is_text_row(msg: Any) -> bool:
    """Only these two immutable fields can bypass nested copies and wire filtering."""
    if type(msg) is not dict or len(msg) != 2:
        return False
    first, second = msg
    return (
        type(first) is str and type(second) is str
        and type(msg.get("role")) is str and type(msg.get("content")) is str
    )


def _snapshot_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep copy with the same memo for repeated rows and references inside sidecars."""
    if type(messages) is not list:
        return copy.deepcopy(messages)
    if _NATIVE is not None and len(messages) >= 8:
        batch = getattr(_NATIVE, "snapshot_message_batch", None)
        if batch is not None and (snapshot := batch(messages)) is not None:
            return snapshot
    result: list[dict[str, Any]] = []
    memo: dict[int, Any] = {id(messages): result}
    for msg in messages:
        if _is_text_row(msg) and id(msg) not in memo:
            row = msg.copy()
            memo[id(msg)] = row
        else:
            row = copy.deepcopy(msg, memo)
        result.append(row)
    return result


def clone_message_for_send(msg: Any) -> Any:
    """Structural clone of JSON-shaped message dicts/lists so wire edits never mutate history."""
    if isinstance(msg, dict):
        if _is_text_row(msg):
            return msg.copy()
        return {
            k: clone_message_for_send(v) if isinstance(v, (dict, list)) else v
            for k, v in msg.items()
        }
    if isinstance(msg, list):
        if _NATIVE is not None and type(msg) is list and len(msg) >= 8:
            batch = getattr(_NATIVE, "clone_message_batch", None)
            if batch is not None and (cloned := batch(msg)) is not None:
                return cloned
        return [
            clone_message_for_send(v) if isinstance(v, (dict, list)) else v
            for v in msg
        ]
    return msg


def strip_internal_fields(msg: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow wire-safe copy without ``_``-prefixed or persistence-only keys.

    Substitutes ``api_content`` over ``content`` when present on a wire copy.
    """
    wire: dict[str, Any] = {}
    for k, v in msg.items():
        if k.startswith("_") or k in _PERSISTENCE_ONLY_KEYS:
            continue
        wire[k] = clone_message_for_send(v) if isinstance(v, (dict, list)) else v
    if "api_content" in msg and msg["api_content"] is not None:
        wire["content"] = clone_message_for_send(msg["api_content"])
    if wire.get("role") == "assistant" and "tool_calls" in wire and not wire["tool_calls"]:
        wire.pop("tool_calls", None)
    return wire


def _wire_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare ordinary text rows in one pass. Keep the full pipeline for richer payloads."""
    if (plain := _clean_chat_batch(messages)) is not None:
        return plain
    wire = []
    complex_rows = []
    for msg in messages:
        if _is_text_row(msg):
            row = msg.copy()
            for key in ("role", "content"):
                if not row[key].isascii():
                    row[key] = sanitize_surrogates(row[key])
        elif isinstance(msg, dict):
            row = strip_internal_fields(msg)
            complex_rows.append(row)
        else:
            continue
        wire.append(row)
    if complex_rows:
        canonicalize_api_tool_calls(complex_rows)
        sanitize_messages_surrogates(complex_rows)
    return wire


def serialized_messages_bytes(messages: list[dict[str, Any]]) -> int:
    """Return serialized UTF-8 JSON byte length of ``messages``."""
    if not isinstance(messages, list) or not messages:
        return 0
    try:
        return len(fast_dumps_bytes(messages, default=str))
    except (TypeError, ValueError):
        return sum(len(str(m)) for m in messages)


# ── Tool-call JSON argument repair & canonicalization ────────────────────────


def canonicalize_api_tool_calls(api_messages: list[dict[str, Any]]) -> None:
    """Canonicalize tool_call argument JSON on a send-path message list (copy-on-write)."""
    for am in api_messages:
        if not isinstance(am, dict):
            continue
        tcs = am.get("tool_calls")
        if not tcs:
            continue
        new_tcs = []
        changed = False
        for tc in tcs:
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                fn = tc["function"]
                raw_name = fn.get("name")
                coerced_name = coerce_tool_name(raw_name)
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = fast_loads(raw_args) if isinstance(raw_args, str) else raw_args
                    args = fast_dumps_canonical(parsed)
                except Exception:
                    args = repair_tool_call_arguments(raw_args, str(raw_name or "?"))
                if args != raw_args or coerced_name != raw_name:
                    changed = True
                    tc = {
                        **tc,
                        "function": {
                            **fn,
                            "name": coerced_name,
                            "arguments": args,
                        },
                    }
            new_tcs.append(tc)
        if changed:
            am["tool_calls"] = new_tcs


# ── Tool-call ID policy & pairing helpers ────────────────────────────────────


def _tc_field(tc: Any, key: str) -> Any:
    return tc.get(key) if isinstance(tc, dict) else getattr(tc, key, None)


def _tc_set(tc: Any, key: str, value: Any) -> None:
    if isinstance(tc, dict):
        tc[key] = value
    else:
        setattr(tc, key, value)


def coalesce_tool_call_id(tc: Any) -> str:
    """Return canonical tool-call ID from a dict or ToolCall object."""
    raw = _tc_field(tc, "call_id") or _tc_field(tc, "id") or ""
    if not isinstance(raw, str):
        return ""
    return raw.strip().split("|", 1)[0].strip()


def tool_call_id_variants(tc: Any) -> set[str]:
    """Return all equivalent ID aliases for a tool call (``id``, ``call_id``, composite halves)."""
    variants: set[str] = set()
    for key in ("id", "call_id", "response_item_id"):
        val = _tc_field(tc, key)
        if isinstance(val, str) and val.strip():
            stripped = val.strip()
            variants.add(stripped)
            if "|" in stripped:
                left, right = stripped.split("|", 1)
                if left.strip():
                    variants.add(left.strip())
                if right.strip():
                    variants.add(right.strip())
    return variants


def tool_result_id_variants(tool_call_id: Any) -> set[str]:
    """Return all equivalent ID aliases for a ``role="tool"`` result's ``tool_call_id``."""
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
        return set()
    stripped = tool_call_id.strip()
    variants = {stripped}
    if "|" in stripped:
        left, right = stripped.split("|", 1)
        if left.strip():
            variants.add(left.strip())
        if right.strip():
            variants.add(right.strip())
    return variants


def uniquify_tool_call_ids(tool_calls: list[Any], taken: Iterable[str] = ()) -> list[Any]:
    """Ensure every tool call in one assistant turn has a unique session-wide ID."""
    seen: set[str] = set(taken)
    for idx, tc in enumerate(tool_calls or []):
        raw = _tc_field(tc, "call_id") or _tc_field(tc, "id") or ""
        raw = raw.strip() if isinstance(raw, str) else ""
        cid = raw.split("|", 1)[0].strip()
        if not cid:
            fn = _tc_field(tc, "function")
            fn_name = _tc_field(fn, "name") or _tc_field(tc, "name") or "tool"
            fn_args = _tc_field(fn, "arguments") or _tc_field(tc, "arguments") or "{}"
            if isinstance(fn_args, dict):
                fn_args = json.dumps(fn_args, sort_keys=True, separators=(",", ":"))
            cid = deterministic_call_id(str(fn_name), str(fn_args), idx)
            if cid not in seen:
                seen.add(cid)
                _tc_set(tc, "id", cid)
                continue
        if cid not in seen:
            seen.add(cid)
            continue
        new_id = next(f"{cid}_d{n}" for n in range(2, len(seen) + 3) if f"{cid}_d{n}" not in seen)
        seen.add(new_id)
        try:
            old = _tc_field(tc, "id")
            _tc_set(
                tc,
                "id",
                f"{new_id}|{old.split('|', 1)[1]}" if isinstance(old, str) and "|" in old else new_id,
            )
            if _tc_field(tc, "call_id"):
                _tc_set(tc, "call_id", new_id)
        except Exception:
            logger.warning("Could not uniquify duplicate tool call id %s", cid)
    return tool_calls


def normalize_provider_tool_call_ids(tool_calls: list[Any]) -> list[Any]:
    """Normalize provider-minted parallel tool-call IDs (e.g. ``chatcmpl-tool-*``) deterministically."""
    if len(tool_calls or []) < 2:
        return tool_calls
    if not all(coalesce_tool_call_id(tc).startswith(_PROVIDER_TOOL_ID_PREFIXES) for tc in tool_calls):
        return tool_calls
    for tc in tool_calls:
        for key in ("id", "call_id"):
            value = _tc_field(tc, key)
            if not isinstance(value, str):
                continue
            primary, sep, item = value.strip().partition("|")
            primary = primary.strip()
            if not primary.startswith(_PROVIDER_TOOL_ID_PREFIXES):
                continue
            digest = hashlib.sha256(primary.encode("utf-8", "surrogatepass")).hexdigest()[:12]
            _tc_set(tc, key, f"call_{digest}{sep}{item}")
    return tool_calls


# ── Strict alternation & orphan tool repair ──────────────────────────────────


def _content_has_payload(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if not isinstance(content, list):
        return content not in (None, "")
    return any(
        (block.get("type") != "text" or (isinstance(block.get("text"), str) and block["text"].strip()))
        if isinstance(block, dict)
        else bool(block)
        for block in content
    )


def msg_has_payload(msg: dict[str, Any]) -> bool:
    """True when ``msg`` carries text, multimodal blocks, tool_calls, or reasoning."""
    return _content_has_payload(msg.get("content")) or bool(
        msg.get("tool_calls")
        or (isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"].strip())
        or (isinstance(msg.get("reasoning"), str) and msg["reasoning"].strip())
        or msg.get("reasoning_details")
    )


def _merge_assistant_into(prev: dict[str, Any], msg: dict[str, Any]) -> None:
    prev_calls = list(prev.get("tool_calls") or [])
    new_calls = list(msg.get("tool_calls") or [])
    if new_calls:
        prev["tool_calls"] = prev_calls + new_calls
    elif prev_calls:
        prev["tool_calls"] = prev_calls
    else:
        prev.pop("tool_calls", None)

    prev_content = prev.get("content")
    new_content = msg.get("content")
    if isinstance(prev_content, str) and isinstance(new_content, str):
        prev["content"] = "\n".join(p for p in (prev_content.strip(), new_content.strip()) if p)
    elif isinstance(prev_content, list) and isinstance(new_content, list):
        prev["content"] = [*prev_content, *new_content]
    elif isinstance(prev_content, list) and isinstance(new_content, str):
        if new_content.strip():
            prev["content"] = [*prev_content, {"type": "text", "text": new_content}]
    elif isinstance(prev_content, str) and isinstance(new_content, list):
        prefix = [{"type": "text", "text": prev_content}] if prev_content.strip() else []
        prev["content"] = [*prefix, *new_content]
    elif not prev_content and new_content is not None:
        prev["content"] = new_content

    # Stale provider-specific replay blocks from only one half would drop the merged content/tool_calls.
    for stale_key in (
        "anthropic_content_blocks",
        "google_content_parts",
        "codex_message_items",
        "codex_reasoning_items",
        "api_content",
    ):
        prev.pop(stale_key, None)

    # Preserve assistant reasoning / thinking fields across merged assistant rows.
    for rkey in ("reasoning", "reasoning_content"):
        prev_r = prev.get(rkey)
        new_r = msg.get(rkey)
        if not prev_r and new_r:
            prev[rkey] = new_r
        elif isinstance(prev_r, str) and isinstance(new_r, str) and new_r.strip() and new_r != prev_r:
            prev[rkey] = f"{prev_r}\n{new_r}"
    if msg.get("reasoning_details"):
        existing_details = list(prev.get("reasoning_details") or [])
        prev["reasoning_details"] = existing_details + list(msg["reasoning_details"])


def _merge_consecutive_assistants(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    repairs = 0
    collapsed: list[dict[str, Any]] = []
    for msg in messages:
        prev = collapsed[-1] if collapsed and isinstance(collapsed[-1], dict) else None
        if (
            prev is not None
            and prev.get("role") == "assistant"
            and isinstance(msg, dict)
            and msg.get("role") == "assistant"
        ):
            _merge_assistant_into(prev, msg)
            repairs += 1
            continue
        collapsed.append(msg)
    return collapsed, repairs


def _drop_stray_tool_results(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop ``role="tool"`` messages not matching an immediately preceding assistant tool call."""
    repairs = 0
    known_tool_ids: dict[str, int] = {}
    matched_groups: set[int] = set()
    next_group = 0
    filtered: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else None
        if role in ("assistant", "user", "system"):
            known_tool_ids = {}
            matched_groups = set()
            if role == "assistant":
                for tc in msg.get("tool_calls") or ():
                    variants = tool_call_id_variants(tc)
                    if variants:
                        for tc_id in variants:
                            known_tool_ids.setdefault(tc_id, next_group)
                        next_group += 1
        elif role == "tool":
            result_variants = tool_result_id_variants(msg.get("tool_call_id"))
            if not result_variants:
                repairs += 1
                continue
            candidate_groups = {
                known_tool_ids[tc_id]
                for tc_id in result_variants
                if tc_id in known_tool_ids and known_tool_ids[tc_id] not in matched_groups
            }
            if not candidate_groups:
                repairs += 1
                continue
            matched_groups.add(min(candidate_groups))
        filtered.append(msg)
    return filtered, repairs


def _prune_unanswered_tool_calls(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Prune ``tool_calls`` not answered in the immediately following ``role="tool"`` run."""
    repairs = 0
    pruned: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")):
            pruned.append(msg)
            continue
        answered: set[str] = set()
        # Only inspect the adjacent results. Slicing the remaining transcript
        # for each assistant call makes a long tool conversation quadratic.
        for j in range(i + 1, len(messages)):
            follower = messages[j]
            if not (isinstance(follower, dict) and follower.get("role") == "tool"):
                break
            answered.update(tool_result_id_variants(follower.get("tool_call_id")))
        kept_calls = [tc for tc in msg["tool_calls"] if tool_call_id_variants(tc) & answered]
        if len(kept_calls) != len(msg["tool_calls"]):
            repairs += 1
            if not kept_calls and not msg_has_payload({k: v for k, v in msg.items() if k != "tool_calls"}):
                continue
            if kept_calls:
                msg["tool_calls"] = kept_calls
            else:
                msg.pop("tool_calls", None)
        pruned.append(msg)
    return pruned, repairs


def _merge_consecutive_users(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge consecutive user messages while preserving multimodal parts and steer clarity."""
    repairs = 0
    merged: list[dict[str, Any]] = []
    for msg in messages:
        prev = merged[-1] if merged and isinstance(merged[-1], dict) else None
        if (
            prev is not None
            and prev.get("role") == "user"
            and isinstance(msg, dict)
            and msg.get("role") == "user"
            and not prev.get("_compressed_summary")
        ):
            prev_content = prev.get("content", "")
            new_content = msg.get("content", "")
            if isinstance(prev_content, str) and isinstance(new_content, str):
                prev["content"] = (
                    f"{prev_content}\n\n{new_content}"
                    if prev_content and new_content
                    else (prev_content or new_content)
                )
                if prev.get("display_kind") and not msg.get("display_kind"):
                    prev.pop("display_kind", None)
                prev.pop("api_content", None)
                repairs += 1
                continue
            if isinstance(prev_content, list) and isinstance(new_content, list):
                prev["content"] = [*prev_content, *new_content]
                if prev.get("display_kind") and not msg.get("display_kind"):
                    prev.pop("display_kind", None)
                prev.pop("api_content", None)
                repairs += 1
                continue
            if isinstance(prev_content, list) and isinstance(new_content, str):
                if new_content:
                    prev["content"] = [*prev_content, {"type": "text", "text": new_content}]
                if prev.get("display_kind") and not msg.get("display_kind"):
                    prev.pop("display_kind", None)
                prev.pop("api_content", None)
                repairs += 1
                continue
            if isinstance(prev_content, str) and isinstance(new_content, list):
                prefix = [{"type": "text", "text": prev_content}] if prev_content else []
                prev["content"] = [*prefix, *new_content]
                if prev.get("display_kind") and not msg.get("display_kind"):
                    prev.pop("display_kind", None)
                prev.pop("api_content", None)
                repairs += 1
                continue
        merged.append(msg)
    return merged, repairs


def _already_paired(messages: list[dict[str, Any]]) -> bool:
    """Recognize alternating turns with at most one directly matched call per tool round.

    Anything ambiguous (batches, aliases, summaries, missing results) still
    goes through the ordered repair passes below.
    """
    previous: str | None = None
    pending: str | None = None
    for msg in messages:
        if type(msg) is not dict:
            return False
        role = msg.get("role")
        if type(role) is not str:
            return False
        if pending is not None:
            result_id = msg.get("tool_call_id")
            if role != "tool" or type(result_id) is not str or result_id != pending:
                return False
            pending = None
        elif role == "assistant":
            if previous == role:
                return False
            calls = msg.get("tool_calls")
            if calls is not None:
                if type(calls) is not list or len(calls) != 1 or type(calls[0]) is not dict:
                    return False
                pending = calls[0].get("id")
                if type(pending) is not str or not pending.strip():
                    return False
        elif role == "user":
            if previous == role:
                return False
        elif role != "system":
            return False
        previous = role
    return pending is None


def repair_message_sequence(messages: list[dict[str, Any]]) -> int:
    """Enforce strict role alternation and valid tool_call/tool_result pairing in place.

    Passes run in load-bearing order:
    0. Merge consecutive assistant turns (preserving reasoning & unioning tool_calls).
    1. Drop stray/orphan ``role="tool"`` results.
    2. Prune unanswered ``tool_calls`` on assistant rows (and drop now-empty assistant turns).
    3. Re-merge consecutive assistant turns exposed by dropped rows, then merge consecutive users.

    Returns total repairs applied.
    """
    if not messages or _already_paired(messages):
        return 0
    total = 0
    current = messages
    for repair_pass in (
        _merge_consecutive_assistants,
        _drop_stray_tool_results,
        _prune_unanswered_tool_calls,
        _merge_consecutive_assistants,
        _merge_consecutive_users,
    ):
        current, made = repair_pass(current)
        total += made
    if total > 0:
        messages[:] = current
    return total


def sanitize_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a repaired copy with no orphaned tool_calls or stray tool_results."""
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    repair_message_sequence(out)
    return out


def close_interrupted_tool_sequence(
    messages: list[dict[str, Any]],
    final_response: Any = None,
    *,
    stopped: bool = False,
) -> bool:
    """Append a closing assistant turn when an interrupted transcript ends on a ``role="tool"`` row.

    Prevents ``tool -> user`` alternation violations on strict providers on the next turn.
    """
    last = messages[-1] if messages else None
    if not isinstance(last, dict) or last.get("role") != "tool":
        return False
    text = final_response.strip() if isinstance(final_response, str) else ""
    if not text or text == _INTERRUPTED_PLACEHOLDER:
        row: dict[str, Any] = {
            "role": "assistant",
            "content": "",
            "api_content": _INTERRUPTED_PLACEHOLDER,
            "display_kind": "hidden",
        }
    else:
        row = {"role": "assistant", "content": text}
    if stopped:
        row["finish_reason"] = "interrupted"
    messages.append(row)
    return True


def build_assistant_message_dict(
    *,
    content: str | None = "",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str | None = None,
    reasoning_details: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Construct a canonical OpenAI-format assistant message preserving reasoning fields."""
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if reasoning:
        msg["reasoning"] = reasoning
        msg["reasoning_content"] = reasoning
    if reasoning_details:
        msg["reasoning_details"] = list(reasoning_details)
    if finish_reason:
        msg["finish_reason"] = finish_reason
    return msg


def build_tool_result_message(
    tool_name: str,
    content: Any,
    tool_call_id: str,
) -> dict[str, Any]:
    """Construct a canonical ``role="tool"`` message."""
    # ToolExecutor serializes its redacted result for hooks and callers. Only
    # unpack an explicitly tagged envelope, never an arbitrary JSON tool result.
    envelope = content
    if isinstance(content, str) and ('"_multimodal"' in content or '"__hermes_multimodal__"' in content):
        try:
            envelope = fast_loads(content)
        except (ValueError, RecursionError):
            pass
    if isinstance(envelope, dict) and (
        envelope.get("_multimodal") is True or envelope.get("__hermes_multimodal__") is True
    ):
        blocks = envelope.get("content")
        if isinstance(blocks, list):
            content = blocks
        else:
            content = str(envelope.get("text") or "[Unsupported multimodal tool result]")
    return {
        "role": "tool",
        "name": tool_name,
        "tool_call_id": tool_call_id,
        "content": content if isinstance(content, (str, list)) else str(content),
    }


__all__ = [
    "STEER_DISPLAY_KIND",
    "STEER_MARKER_CLOSE",
    "STEER_MARKER_OPEN",
    "build_assistant_message_dict",
    "build_tool_result_message",
    "canonicalize_api_tool_calls",
    "clone_message_for_send",
    "close_interrupted_tool_sequence",
    "coalesce_tool_call_id",
    "coerce_tool_name",
    "deterministic_call_id",
    "flatten_message_text",
    "format_steer_marker",
    "has_content_after_think_block",
    "inject_steer_after_tool_results",
    "msg_has_payload",
    "normalize_finish_reason",
    "normalize_provider_tool_call_ids",
    "repair_message_sequence",
    "repair_tool_call_arguments",
    "sanitize_messages_surrogates",
    "sanitize_structure_surrogates",
    "sanitize_surrogates",
    "sanitize_tool_pairs",
    "serialized_messages_bytes",
    "steer_user_row",
    "strip_internal_fields",
    "strip_internal_markup",
    "strip_think_blocks",
    "tool_call_id_variants",
    "tool_result_id_variants",
    "uniquify_tool_call_ids",
]
