"""OpenAI Chat Completions and stateless OpenAI Responses API adapter for ``hermes-core``.

- Chat Completions: wire sanitization, ``max_completion_tokens`` vs ``max_tokens`` selection,
  content-addressed ``prompt_cache_key`` (<=64 chars), ``stream_options={"include_usage": True}``
  with one-shot fallback, streaming tool-call accumulator with complete JSON validation, SSE error
  frames, refusal -> ``content_filter``, and mid-stream ``is_interrupted()``.
- OpenAI Responses API: stateless ``store=False`` conversion with ``input_text`` / ``output_text``,
  ``_WireCallIds`` dedup and 64-char clamping, encrypted reasoning replay guarded by provenance,
  ``msg_*`` ID stripping when linked reasoning is absent, and full SSE event assembly with
  streamed ``_fc_by_item_id`` fallback when ``response.completed`` omits ``output``.
- Zero ambient ``os.environ`` reads and zero global mutable state.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from typing import Any, Callable

from hermes_core.providers.base import (
    EmptyStreamError,
    InvalidProviderResponseError,
    LLMClient,
    LLMResponse,
    ProviderStreamError,
    StreamCallbacks,
    StreamStallError,
    ToolCall,
    UsageInfo,
    base_url_hostname,
    build_httpx_client,
    coerce_tool_name,
    complete_tool_arguments,
    deterministic_call_id,
    normalize_finish_reason,
    normalize_reasoning_config,
    resolve_callbacks,
    restore_tool_names,
    safe_invoke,
    sanitize_structure_surrogates,
    sanitize_surrogates,
    strip_nullable_unions,
    tool_history_for_request,
    tool_name_aliases,
)
from hermes_core.providers.error_classifier import FailoverReason, classify_api_error
from hermes_core.providers.metadata import get_model_max_output_tokens, openai_model_rejects_reasoning
from hermes_core.runtime.timeouts import resolve_stream_stale_timeout

logger = logging.getLogger(__name__)

# ── Constants & Shared Helpers ──────────────────────────────────────────────

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_OPENAI_GATEWAY_SENTINEL = "hermes-gateway-injected-auth"

_SIDECAR_STRIP_KEYS: frozenset[str] = frozenset({
    "codex_reasoning_items", "codex_message_items", "anthropic_content_blocks",
    "google_content_parts", "display_kind", "display_metadata", "timestamp",
    "finish_reason", "api_content", "token_count", "metadata",
})
_MAX_RESPONSES_CALL_ID_LEN = 64
_MAX_PROMPT_CACHE_KEY_LEN = 64
_OPENAI_MAX_COMPLETION_TOKENS_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")
_REASONING_OFF_VALUES: frozenset[str] = frozenset({"none", "off", "false", "0", "disabled"})


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _bare_model(model: str) -> str:
    return (model or "").strip().lower().rsplit("/", 1)[-1]


def _is_openai_first_party(base_url: str | None) -> bool:
    return not base_url or base_url_hostname(base_url) == "api.openai.com"


def _uses_max_completion_tokens(model: str, base_url: str | None) -> bool:
    if not _is_openai_first_party(base_url):
        return False
    name = _bare_model(model)
    return any(name.startswith(p) for p in _OPENAI_MAX_COMPLETION_TOKENS_PREFIXES)


def _close_quietly(obj: Any) -> None:
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _raise_if_embedded_error(obj: Any) -> None:
    """Raise :class:`ProviderStreamError` on an HTTP 200 payload/SSE frame containing an error dict."""
    err_body: dict[str, Any] | None = None
    if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
        err_body = obj
    else:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict) and isinstance(extra.get("error"), dict):
            err_body = {"error": extra["error"]}
    if err_body is not None:
        code = err_body["error"].get("code")
        raise ProviderStreamError(
            status_code=code if isinstance(code, int) else None,
            body=err_body,
            raw_text=json.dumps(err_body, default=str),
        )


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return copy.deepcopy(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    return {}


def build_prompt_cache_key(
    *,
    session_id: str | None = None,
    static_system_prefix: str | None = None,
    model: str = "",
) -> str | None:
    """Compute a deterministic <=64-char ``prompt_cache_key`` for OpenAI prompt caching."""
    seed = session_id or static_system_prefix
    if not seed:
        return None
    digest = hashlib.sha256(f"{model}:{seed}".encode("utf-8", errors="ignore")).hexdigest()[:48]
    return f"hermes:{digest}"[:_MAX_PROMPT_CACHE_KEY_LEN]


# ── Chat Completions Wire Sanitization ──────────────────────────────────────


def sanitize_chat_messages(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    model: str = "",
    base_url: str | None = None,
    provider_name: str = "openai",
) -> list[dict[str, Any]]:
    """Produce wire-safe OpenAI Chat Completions message copies without mutating caller state."""
    del model, provider_name
    effective = tool_history_for_request(messages, tools, tool_choice=tool_choice)
    first_party = _is_openai_first_party(base_url)

    sanitized: list[dict[str, Any]] = []
    for msg in effective:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        out = {
            k: copy.deepcopy(v)
            for k, v in msg.items()
            if k not in _SIDECAR_STRIP_KEYS
            and not str(k).startswith("_")
            and k != "extra_content"
            and not (k == "name" and role == "tool")
        }

        if out.get("content") is not None:
            out["content"] = sanitize_structure_surrogates(out["content"])

        if role == "tool":
            if out.get("content") is None:
                out["content"] = ""
            elif isinstance(out["content"], list):
                # Chat tool messages accept text only. Do not feed encoded
                # images to the model as literal text.
                out["content"] = "\n".join(
                    part if isinstance(part, str) else str(part.get("text") or "")
                    if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
                    else "[Non-text tool result omitted: Chat accepts text only]"
                    for part in out["content"]
                )
            elif not isinstance(out["content"], str):
                out["content"] = str(out["content"])
        elif role == "assistant":
            tcs = out.get("tool_calls")
            if isinstance(tcs, list):
                clean_tcs: list[dict[str, Any]] = []
                for idx, tc in enumerate(tcs):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    raw_args = fn.get("arguments")
                    if not isinstance(raw_args, str):
                        raw_args = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
                    fn_name = coerce_tool_name(fn.get("name"))
                    clean_tcs.append({
                        "id": str(tc.get("id") or deterministic_call_id(fn_name, raw_args, idx)),
                        "type": "function",
                        "function": {"name": fn_name, "arguments": sanitize_surrogates(raw_args)},
                    })
                if clean_tcs:
                    out["tool_calls"] = clean_tcs
                else:
                    out.pop("tool_calls", None)
            if first_party:
                for rk in ("reasoning_content", "reasoning", "reasoning_details"):
                    out.pop(rk, None)

        sanitized.append(out)
    return sanitized


def sanitize_chat_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    result: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        cleaned = copy.deepcopy(tool)
        cleaned.pop("cache_control", None)
        if cleaned.get("type") == "function" and isinstance(cleaned.get("function"), dict):
            fn = cleaned["function"]
            fn["name"] = coerce_tool_name(fn.get("name"))
            if isinstance(fn.get("parameters"), dict):
                fn["parameters"] = sanitize_structure_surrogates(fn["parameters"])
        result.append(cleaned)
    return result


# ── Chat Completions Tool-Call Streaming Accumulator ────────────────────────


def _tool_arguments_json(raw: Any, name: str) -> str:
    return json.dumps(complete_tool_arguments(raw, name), ensure_ascii=False, separators=(",", ":"))


class _ToolCallAccumulator:
    """Assemble streamed OpenAI ``tool_calls`` deltas into normalized :class:`ToolCall` items."""

    def __init__(self, on_tool_call_start: Callable[[str], None] | None = None) -> None:
        self._slots: list[dict[str, Any]] = []
        self._index_to_slot: dict[int, int] = {}
        self._id_to_slot: dict[str, int] = {}
        self._on_tool_call_start = on_tool_call_start
        self._notified_slots: set[int] = set()

    @property
    def has_calls(self) -> bool:
        return bool(self._slots)

    def feed(self, tc_delta: Any) -> None:
        idx, tc_id, fn = _field(tc_delta, "index"), _field(tc_delta, "id"), _field(tc_delta, "function")
        fn_name, fn_args = _field(fn, "name"), _field(fn, "arguments")

        slot_idx: int | None = None
        if tc_id and tc_id in self._id_to_slot:
            slot_idx = self._id_to_slot[tc_id]
        elif idx is not None and idx in self._index_to_slot:
            slot_idx = self._index_to_slot[idx]

        if slot_idx is None:
            slot_idx = len(self._slots)
            self._slots.append({"id": str(tc_id or ""), "name": "", "args_parts": []})
            if idx is not None:
                self._index_to_slot[int(idx)] = slot_idx
            if tc_id:
                self._id_to_slot[str(tc_id)] = slot_idx

        slot = self._slots[slot_idx]
        if tc_id and not slot["id"]:
            slot["id"] = str(tc_id)
            self._id_to_slot[str(tc_id)] = slot_idx

        if isinstance(fn_name, str) and fn_name:
            slot["name"] += fn_name
            if slot_idx not in self._notified_slots and slot["name"]:
                self._notified_slots.add(slot_idx)
                safe_invoke(self._on_tool_call_start, slot["name"])

        if isinstance(fn_args, str) and fn_args:
            slot["args_parts"].append(fn_args)

    def finalize(self) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []
        for pos, slot in enumerate(self._slots):
            raw_name = str(slot["name"] or "").strip()
            if not raw_name:
                continue
            name = coerce_tool_name(raw_name)
            args = _tool_arguments_json("".join(slot["args_parts"]), name)
            tc_id = slot["id"] or deterministic_call_id(name, args, pos)
            tool_calls.append(ToolCall(id=tc_id, name=name, arguments=args))
        return tool_calls


# ── Chat Completions Normalization & Streaming ──────────────────────────────


def _extract_reasoning_from_obj(obj: Any) -> tuple[str | None, list[dict[str, Any]] | None]:
    if obj is None:
        return None, None
    extra = getattr(obj, "model_extra", None)
    extra_dict = extra if isinstance(extra, dict) else {}
    raw_rc = _field(obj, "reasoning_content") or _field(obj, "reasoning") or extra_dict.get("reasoning_content") or extra_dict.get("reasoning")
    raw_rd = _field(obj, "reasoning_details") or extra_dict.get("reasoning_details")
    rc = raw_rc if isinstance(raw_rc, str) and raw_rc else None
    rd = [item for item in raw_rd if isinstance(item, dict)] if isinstance(raw_rd, list) and raw_rd else None
    return rc, rd


def normalize_chat_completion_response(response: Any, *, model: str = "") -> LLMResponse:
    """Normalize an OpenAI ChatCompletion response into :class:`LLMResponse`."""
    _raise_if_embedded_error(response)

    choices = _field(response, "choices")
    if not choices:
        raise InvalidProviderResponseError("Chat Completions response contained no choices", provider_error=response)
    choice = choices[0]
    msg = _field(choice, "message")
    if msg is None:
        raise InvalidProviderResponseError("Chat Completions choice contained no message", provider_error=response)

    content, refusal, raw_finish = _field(msg, "content"), _field(msg, "refusal"), _field(choice, "finish_reason")
    reasoning_text, reasoning_details = _extract_reasoning_from_obj(msg)

    tool_calls: list[ToolCall] = []
    raw_tcs = _field(msg, "tool_calls")
    if raw_tcs and (not raw_finish or normalize_finish_reason(raw_finish) not in ("stop", "tool_calls")):
        raise InvalidProviderResponseError(f"Chat tool turn ended with {raw_finish}")
    if isinstance(raw_tcs, list):
        for idx, tc in enumerate(raw_tcs):
            fn = _field(tc, "function")
            raw_name = str(_field(fn, "name") or "").strip()
            if not raw_name:
                continue
            name = coerce_tool_name(raw_name)
            args = _tool_arguments_json(_field(fn, "arguments"), name)
            pdata: dict[str, Any] = {}
            tc_extra = tc if isinstance(tc, dict) else getattr(tc, "model_extra", None)
            if isinstance(tc_extra, dict) and tc_extra.get("extra_content") is not None:
                pdata["extra_content"] = tc_extra["extra_content"]
            fn_sig = _field(fn, "thought_signature")
            if fn_sig is not None:
                pdata["thought_signature"] = fn_sig
            tc_id = str(_field(tc, "id") or "") or deterministic_call_id(name, args, idx)
            tool_calls.append(
                ToolCall(id=tc_id, name=name, arguments=args, provider_data=pdata or None)
            )

    if refusal and not content and not tool_calls:
        content, finish_reason = str(refusal), "content_filter"
    else:
        finish_reason = normalize_finish_reason(raw_finish, has_tool_calls=bool(tool_calls))

    provider_data: dict[str, Any] = {}
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text
    if reasoning_details:
        provider_data["reasoning_details"] = reasoning_details
    msg_extra = msg if isinstance(msg, dict) else getattr(msg, "model_extra", None)
    if isinstance(msg_extra, dict) and msg_extra.get("extra_content") is not None:
        provider_data["extra_content"] = msg_extra["extra_content"]

    resp_id = _field(response, "id")
    return LLMResponse(
        content=content if isinstance(content, str) else None,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        reasoning=reasoning_text,
        usage=UsageInfo.from_openai(_field(response, "usage")),
        model=str(_field(response, "model") or model or ""),
        response_id=str(resp_id) if resp_id else None,
        provider_data=provider_data,
        raw_response=response,
    )


def _is_stream_options_error(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in (400, 422) and "stream_options" in str(exc).lower()


def _stream_chat_completions(
    client: Any,
    kwargs: dict[str, Any],
    *,
    callbacks: StreamCallbacks,
    model: str = "",
    stale_timeout: float = 180.0,
) -> LLMResponse:
    stream_kwargs = {**kwargs, "stream": True}
    stream_kwargs.setdefault("stream_options", {"include_usage": True})
    try:
        raw_stream = client.chat.completions.create(**stream_kwargs)
    except Exception as exc:
        if _is_stream_options_error(exc) and "stream_options" in stream_kwargs:
            stream_kwargs.pop("stream_options", None)
            raw_stream = client.chat.completions.create(**stream_kwargs)
        else:
            raise

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    reasoning_details_acc: list[dict[str, Any]] = []
    refusal_parts: list[str] = []
    acc = _ToolCallAccumulator(on_tool_call_start=callbacks.on_tool_call_start)
    usage, raw_finish, resp_model, resp_id = UsageInfo(), None, model, None
    saw_any_chunk, saw_first_delta = False, False

    def _emit_first() -> None:
        nonlocal saw_first_delta
        if not saw_first_delta:
            saw_first_delta = True
            safe_invoke(callbacks.on_first_delta)

    last_event_at = time.monotonic()
    try:
        for chunk in raw_stream:
            now = time.monotonic()
            if stale_timeout > 0 and (now - last_event_at) > stale_timeout:
                raise StreamStallError(f"Chat Completions stream stalled for {now - last_event_at:.1f}s (limit {stale_timeout:.0f}s)")
            last_event_at, saw_any_chunk = now, True
            if callbacks.is_interrupted is not None and callbacks.is_interrupted():
                break
            _raise_if_embedded_error(chunk)

            if (c_id := _field(chunk, "id")) and not resp_id:
                resp_id = str(c_id)
            if c_model := _field(chunk, "model"):
                resp_model = str(c_model)
            if (c_usage := _field(chunk, "usage")) is not None:
                usage = UsageInfo.from_openai(c_usage)

            choices = _field(chunk, "choices")
            if not choices:
                continue
            choice = choices[0]
            if fr := _field(choice, "finish_reason"):
                raw_finish = str(fr)
            delta = _field(choice, "delta")
            if delta is None:
                continue

            d_content = _field(delta, "content")
            if isinstance(d_content, str) and d_content:
                _emit_first()
                text_parts.append(d_content)
                safe_invoke(callbacks.on_text_delta, d_content)

            d_refusal = _field(delta, "refusal")
            if isinstance(d_refusal, str) and d_refusal:
                _emit_first()
                refusal_parts.append(d_refusal)

            d_rc, d_rd = _extract_reasoning_from_obj(delta)
            if d_rc:
                _emit_first()
                reasoning_parts.append(d_rc)
                safe_invoke(callbacks.on_thinking_delta, d_rc)
            if d_rd:
                reasoning_details_acc.extend(d_rd)

            d_tcs = _field(delta, "tool_calls")
            if isinstance(d_tcs, list):
                for tc_delta in d_tcs:
                    _emit_first()
                    acc.feed(tc_delta)
    finally:
        _close_quietly(raw_stream)

    was_interrupted = bool(callbacks.is_interrupted and callbacks.is_interrupted())
    if not saw_any_chunk and not was_interrupted:
        raise EmptyStreamError("Chat Completions stream returned zero chunks")

    if not was_interrupted and not raw_finish:
        raise EmptyStreamError("Chat Completions stream closed without a finish_reason")
    if not was_interrupted and acc.has_calls and normalize_finish_reason(raw_finish) not in ("stop", "tool_calls"):
        raise InvalidProviderResponseError(f"Chat tool turn ended with {raw_finish}")
    tool_calls = [] if was_interrupted else acc.finalize()
    content_text = "".join(text_parts) if text_parts else None
    reasoning_text = "".join(reasoning_parts) if reasoning_parts else None
    if refusal_parts and not content_text and not tool_calls:
        content_text, finish_reason = "".join(refusal_parts), "content_filter"
    else:
        finish_reason = normalize_finish_reason(raw_finish, has_tool_calls=bool(tool_calls))

    if not content_text and not tool_calls and not reasoning_text and not was_interrupted:
        raise EmptyStreamError("Chat Completions stream closed with no content or tool calls")

    provider_data: dict[str, Any] = {}
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text
    if reasoning_details_acc:
        provider_data["reasoning_details"] = reasoning_details_acc
    return LLMResponse(
        content=content_text, tool_calls=tool_calls, finish_reason=finish_reason,
        reasoning=reasoning_text, usage=usage, model=resp_model,
        response_id=resp_id, provider_data=provider_data,
    )


# ── OpenAI Responses API Wire Conversion ────────────────────────────────────


class _WireCallIds:
    """Ensure every Responses API ``call_id`` is unique and <=64 chars while keeping pairs aligned."""

    def __init__(self) -> None:
        self._active_by_orig: dict[str, list[str]] = {}
        self._used: set[str] = set()

    def _clamp(self, raw: str, seq: int) -> str:
        clean = raw.strip() if raw else f"call_{seq}"
        if len(clean) <= _MAX_RESPONSES_CALL_ID_LEN and clean not in self._used:
            return clean
        prefix = clean[: _MAX_RESPONSES_CALL_ID_LEN - 17]
        while True:
            digest = hashlib.sha256(f"{clean}:{seq}".encode("utf-8")).hexdigest()[:16]
            candidate = f"{prefix}_{digest}"
            if candidate not in self._used:
                return candidate
            seq += 1

    def register_call(self, raw_id: str, seq: int) -> str:
        wire_id = self._clamp(raw_id, seq)
        self._used.add(wire_id)
        self._active_by_orig.setdefault(raw_id, []).append(wire_id)
        return wire_id

    def resolve_output(self, raw_id: str, seq: int) -> str:
        queue = self._active_by_orig.get(raw_id)
        return queue.pop(0) if queue else self._clamp(raw_id, seq)


def _responses_issuer_kind(base_url: str | None, provider_name: str) -> str:
    """Bind replay to the configured endpoint without persisting URLs or credentials."""
    endpoint = (base_url or OPENAI_DEFAULT_BASE_URL).strip().rstrip("/")
    kind = f"{provider_name}_responses"
    if endpoint == OPENAI_DEFAULT_BASE_URL:
        return kind
    return f"{kind}:{hashlib.sha256(endpoint.encode()).hexdigest()}"


def _responses_issuer_matches(item: dict[str, Any], *, issuer_kind: str, model: str) -> bool:
    item_kind, item_model = item.get("_issuer_kind"), item.get("_issuer_model")
    if item_kind != issuer_kind:
        return False
    if model and item_model != model:
        return False
    return True


def _convert_user_content_for_responses(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return [{"type": "input_text", "text": ""}]
    if isinstance(content, str):
        return [{"type": "input_text", "text": sanitize_surrogates(content)}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                parts.append({"type": "input_text", "text": sanitize_surrogates(item)})
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    parts.append({"type": "input_text", "text": sanitize_surrogates(str(item.get("text") or ""))})
                elif itype == "image_url":
                    img = item.get("image_url")
                    url = img.get("url", "") if isinstance(img, dict) else str(img or "")
                    if url:
                        parts.append({"type": "input_image", "image_url": url})
                elif itype == "input_image":
                    url = str(item.get("image_url") or item.get("url") or "")
                    if url:
                        parts.append({"type": "input_image", "image_url": url})
        return parts or [{"type": "input_text", "text": ""}]
    return [{"type": "input_text", "text": sanitize_surrogates(str(content))}]


def convert_messages_to_responses_input(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    model: str = "",
    base_url: str | None = None,
    provider_name: str = "openai",
    issuer_kind: str | None = None,
    drop_replay_item_ids: bool = False,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert canonical chat messages to OpenAI Responses API ``(instructions, input_items)``."""
    issuer_kind = issuer_kind or _responses_issuer_kind(base_url, provider_name)
    effective = tool_history_for_request(messages, tools, tool_choice=tool_choice)
    system_parts: list[str] = []
    input_items: list[dict[str, Any]] = []
    call_ids, seq = _WireCallIds(), 0

    for msg in effective:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role in ("system", "developer"):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                system_parts.append(sanitize_surrogates(content))
            elif isinstance(content, list):
                joined = "\n".join(
                    sanitize_surrogates(str(p.get("text") or ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") in ("text", "input_text")
                ).strip()
                if joined:
                    system_parts.append(joined)
        elif role == "user":
            input_items.append({"type": "message", "role": "user", "content": _convert_user_content_for_responses(msg.get("content"))})
        elif role == "tool":
            seq += 1
            raw_content = msg.get("content")
            output_payload: Any = (
                _convert_user_content_for_responses(raw_content)
                if isinstance(raw_content, list)
                else ("" if raw_content is None else sanitize_surrogates(str(raw_content)))
            )
            input_items.append({
                "type": "function_call_output",
                "call_id": call_ids.resolve_output(str(msg.get("tool_call_id") or ""), seq),
                "output": output_payload,
            })
        elif role == "assistant":
            replayed_reasoning = False
            for r_item in msg.get("codex_reasoning_items") or []:
                if isinstance(r_item, dict) and r_item.get("encrypted_content") and _responses_issuer_matches(r_item, issuer_kind=issuer_kind, model=model):
                    clean_r = {k: copy.deepcopy(v) for k, v in r_item.items() if not str(k).startswith("_")}
                    if drop_replay_item_ids:
                        clean_r.pop("id", None)
                    input_items.append(clean_r)
                    replayed_reasoning = True

            stored_msg_items = msg.get("codex_message_items")
            if isinstance(stored_msg_items, list) and stored_msg_items:
                for m_item in stored_msg_items:
                    if not isinstance(m_item, dict):
                        continue
                    clean_m = {k: copy.deepcopy(v) for k, v in m_item.items() if not str(k).startswith("_")}
                    if drop_replay_item_ids or not replayed_reasoning:
                        clean_m.pop("id", None)
                    input_items.append(clean_m)
            elif isinstance(msg.get("content"), str) and msg["content"]:
                input_items.append({
                    "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": sanitize_surrogates(msg["content"])}],
                })

            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                seq += 1
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                wire_id = call_ids.register_call(str(tc.get("call_id") or tc.get("id") or ""), seq)
                raw_args = fn.get("arguments")
                if not isinstance(raw_args, str):
                    raw_args = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
                fc_item: dict[str, Any] = {
                    "type": "function_call",
                    "call_id": wire_id,
                    "name": coerce_tool_name(fn.get("name") or tc.get("name")),
                    "arguments": sanitize_surrogates(raw_args),
                }
                if not drop_replay_item_ids and replayed_reasoning and tc.get("response_item_id"):
                    fc_item["id"] = str(tc["response_item_id"])
                input_items.append(fc_item)

    return ("\n\n".join(system_parts) if system_parts else None), input_items


def convert_tools_to_responses(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI Chat Completions tool schemas to flat Responses API tool objects."""
    if not tools:
        return []
    result: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            src, tool_type = tool["function"], "function"
        elif tool.get("name"):
            src, tool_type = tool, tool.get("type", "function")
        else:
            continue
        params = src.get("parameters")
        result.append({
            "type": tool_type,
            "name": coerce_tool_name(src.get("name")),
            "description": sanitize_surrogates(str(src.get("description") or "")),
            "parameters": sanitize_structure_surrogates(
                strip_nullable_unions(params) if isinstance(params, dict) else {"type": "object", "properties": {}}
            ),
        })
    return result


def _normalize_tool_choice(choice: Any, *, responses: bool) -> Any:
    if not isinstance(choice, dict) or choice.get("type") != "function":
        return choice
    function = choice.get("function") or choice
    if not isinstance(function, dict) or not function.get("name"):
        raise ValueError("Invalid function schema: tool_choice requires a function name")
    name = coerce_tool_name(function["name"])
    if responses:
        return {"type": "function", "name": name}
    return {"type": "function", "function": {"name": name}}


# ── OpenAI Responses API Normalization & Streaming ──────────────────────────


def _raise_responses_error(error: Any, status: str) -> None:
    details = _to_plain_dict(error)
    if not details and error:
        details = {"code": _field(error, "code"), "message": _field(error, "message") or str(error)}
    if not details.get("code"):
        details["code"] = status
    code = details["code"]
    body = {"error": details, "status": status}
    raise ProviderStreamError(
        status_code=code if isinstance(code, int) else None,
        body=body,
        raw_text=json.dumps(body, default=str),
    )


def normalize_responses_response(
    response: Any,
    *,
    model: str = "",
    issuer_kind: str = "openai_responses",
) -> LLMResponse:
    """Normalize an OpenAI Responses API response object or dict into :class:`LLMResponse`."""
    output_items = _field(response, "output") or []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    refusal_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    codex_reasoning_items: list[dict[str, Any]] = []
    codex_message_items: list[dict[str, Any]] = []

    resp_model = str(_field(response, "model") or model)
    resp_id, status = _field(response, "id"), _field(response, "status")
    if status in ("failed", "cancelled", "canceled") or _field(response, "error"):
        _raise_responses_error(_field(response, "error"), status or "failed")
    if status in ("queued", "in_progress"):
        raise InvalidProviderResponseError(f"Responses API returned nonterminal status {status}")
    incomplete_details = _field(response, "incomplete_details")

    for out_idx, item in enumerate(output_items):
        itype = _field(item, "type")
        if itype == "reasoning":
            plain = _to_plain_dict(item)
            if plain.get("encrypted_content"):
                plain["_issuer_kind"], plain["_issuer_model"] = issuer_kind, model or resp_model
                codex_reasoning_items.append(plain)
            for s in _field(item, "summary") or []:
                stext = _field(s, "text")
                if isinstance(stext, str) and stext:
                    reasoning_parts.append(stext)
        elif itype == "message":
            if plain := _to_plain_dict(item):
                codex_message_items.append(plain)
            phase = str(_field(item, "phase") or "").lower()
            for part in _field(item, "content") or []:
                ptype = _field(part, "type")
                if ptype in ("output_text", "text"):
                    if txt := str(_field(part, "text") or ""):
                        (reasoning_parts if phase in ("commentary", "analysis") else text_parts).append(txt)
                elif ptype == "refusal":
                    if rtxt := str(_field(part, "refusal") or ""):
                        refusal_parts.append(rtxt)
        elif itype == "function_call":
            if status == "incomplete" or _field(item, "status") not in (None, "completed"):
                raise InvalidProviderResponseError("Responses API returned an incomplete function call")
            raw_name = str(_field(item, "name") or "").strip()
            if not raw_name:
                continue
            name = coerce_tool_name(raw_name)
            args = _tool_arguments_json(_field(item, "arguments"), name)
            item_id = _field(item, "id")
            call_id = str(_field(item, "call_id") or item_id or deterministic_call_id(name, args, out_idx))
            pdata: dict[str, Any] = {"call_id": call_id, "_codex_output_index": out_idx}
            if item_id:
                pdata["response_item_id"] = str(item_id)
            tool_calls.append(
                ToolCall(id=call_id, name=name, arguments=args, provider_data=pdata)
            )

    if not output_items:
        # SDK output_text is a computed property. Reading it when output is
        # missing raises, and aggregating structured items includes commentary.
        fields = response if isinstance(response, dict) else getattr(response, "__dict__", {})
        ot = fields.get("output_text")
        extra = getattr(response, "model_extra", None)
        if not ot and isinstance(extra, dict):
            ot = extra.get("output_text")
        if isinstance(ot, str) and ot:
            text_parts.append(ot)

    content_text = "".join(text_parts) if text_parts else None
    reasoning_text = "\n\n".join(reasoning_parts) if reasoning_parts else None

    if refusal_parts and not content_text and not tool_calls:
        content_text, raw_reason = "".join(refusal_parts), "content_filter"
    elif status == "incomplete":
        raw_reason = str(_field(incomplete_details, "reason") or "incomplete")
    else:
        raw_reason = "tool_calls" if tool_calls else "stop"

    provider_data: dict[str, Any] = {}
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text
    if codex_reasoning_items:
        provider_data["codex_reasoning_items"] = codex_reasoning_items
    if codex_message_items:
        provider_data["codex_message_items"] = codex_message_items

    return LLMResponse(
        content=content_text,
        tool_calls=tool_calls,
        finish_reason=normalize_finish_reason(raw_reason, has_tool_calls=bool(tool_calls)),
        reasoning=reasoning_text,
        usage=UsageInfo.from_responses(_field(response, "usage")),
        model=resp_model,
        response_id=str(resp_id) if resp_id else None,
        provider_data=provider_data,
        raw_response=response,
    )


class _ResponsesStreamAssembler:
    """Assemble OpenAI Responses API SSE events into a normalized :class:`LLMResponse`."""

    def __init__(self, *, callbacks: StreamCallbacks, model: str = "", issuer_kind: str = "openai_responses") -> None:
        self._callbacks = callbacks
        self._model = model
        self._issuer_kind = issuer_kind
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._refusal_parts: list[str] = []
        self._fc_by_item_id: dict[str, dict[str, Any]] = {}
        self._fc_order: list[str] = []
        self._item_phase_by_id: dict[str, str] = {}
        self._last_summary_index: int | None = None
        self._completed_response: Any = None
        self._saw_first_delta = False

    def _emit_first(self) -> None:
        if not self._saw_first_delta:
            self._saw_first_delta = True
            safe_invoke(self._callbacks.on_first_delta)

    def feed(self, event: Any) -> None:
        etype = str(_field(event, "type") or "")

        if etype in ("error", "response.failed", "response.cancelled", "response.canceled"):
            err = (_field(event, "error") or event) if etype == "error" else _field(_field(event, "response"), "error")
            _raise_responses_error(err, etype.removeprefix("response."))

        if etype == "response.output_item.added":
            item = _field(event, "item")
            if item is None:
                return
            itype, item_id = str(_field(item, "type") or ""), str(_field(item, "id") or "")
            if itype == "message" and item_id:
                if phase := str(_field(item, "phase") or "").lower():
                    self._item_phase_by_id[item_id] = phase
            elif itype == "function_call":
                key = item_id or str(_field(item, "call_id") or f"fc_{len(self._fc_order)}")
                raw_name = str(_field(item, "name") or "").strip()
                name = coerce_tool_name(raw_name) if raw_name else ""
                self._fc_by_item_id[key] = {
                    "id": item_id,
                    "call_id": str(_field(item, "call_id") or item_id or key),
                    "name": name,
                    "args_parts": [],
                    "status": _field(item, "status"),
                    "output_index": _field(event, "output_index") or len(self._fc_order),
                }
                if key not in self._fc_order:
                    self._fc_order.append(key)
                if name:
                    self._emit_first()
                    safe_invoke(self._callbacks.on_tool_call_start, name)

        elif etype == "response.output_text.delta":
            if delta := str(_field(event, "delta") or ""):
                self._emit_first()
                if self._item_phase_by_id.get(str(_field(event, "item_id") or ""), "") in ("commentary", "analysis"):
                    self._reasoning_parts.append(delta)
                    safe_invoke(self._callbacks.on_thinking_delta, delta)
                else:
                    self._text_parts.append(delta)
                    safe_invoke(self._callbacks.on_text_delta, delta)

        elif etype == "response.refusal.delta":
            if delta := str(_field(event, "delta") or ""):
                self._emit_first()
                self._refusal_parts.append(delta)

        elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            if delta := str(_field(event, "delta") or ""):
                self._emit_first()
                s_idx = _field(event, "summary_index")
                if isinstance(s_idx, int):
                    if self._last_summary_index is not None and s_idx != self._last_summary_index:
                        self._reasoning_parts.append("\n\n")
                        safe_invoke(self._callbacks.on_thinking_delta, "\n\n")
                    self._last_summary_index = s_idx
                self._reasoning_parts.append(delta)
                safe_invoke(self._callbacks.on_thinking_delta, delta)

        elif etype == "response.function_call_arguments.delta":
            item_id, delta = str(_field(event, "item_id") or ""), str(_field(event, "delta") or "")
            if item_id in self._fc_by_item_id and delta:
                self._fc_by_item_id[item_id]["args_parts"].append(delta)

        elif etype == "response.function_call_arguments.done":
            item_id, args = str(_field(event, "item_id") or ""), _field(event, "arguments")
            if item_id in self._fc_by_item_id and isinstance(args, str):
                self._fc_by_item_id[item_id]["args_parts"] = [args]
                self._fc_by_item_id[item_id]["status"] = "completed"

        elif etype == "response.output_item.done":
            item = _field(event, "item")
            if item is not None and _field(item, "type") == "function_call":
                item_id = str(_field(item, "id") or _field(item, "call_id") or "")
                if item_id in self._fc_by_item_id:
                    self._fc_by_item_id[item_id]["status"] = _field(item, "status") or "completed"
                    if name := _field(item, "name"):
                        self._fc_by_item_id[item_id]["name"] = coerce_tool_name(name)
                    if isinstance(args := _field(item, "arguments"), str):
                        self._fc_by_item_id[item_id]["args_parts"] = [args]

        elif etype in ("response.completed", "response.incomplete"):
            self._completed_response = _field(event, "response") or {}
            if etype == "response.incomplete" and _field(self._completed_response, "status") != "incomplete":
                self._completed_response = {**_to_plain_dict(self._completed_response), "status": "incomplete"}

    def _build_streamed_tool_calls(self) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []
        for pos, key in enumerate(self._fc_order):
            slot = self._fc_by_item_id[key]
            raw_name = str(slot["name"] or "").strip()
            if not raw_name:
                continue
            name = coerce_tool_name(raw_name)
            args = "".join(slot["args_parts"])
            if slot["status"] not in (None, "completed") or not args:
                raise InvalidProviderResponseError(f"Responses stream did not finish function call {name}")
            args = _tool_arguments_json(args, name)
            pdata: dict[str, Any] = {"call_id": slot["call_id"], "_codex_output_index": slot["output_index"]}
            if slot["id"]:
                pdata["response_item_id"] = slot["id"]
            tool_calls.append(
                ToolCall(
                    id=slot["call_id"] or deterministic_call_id(name, args, pos),
                    name=name, arguments=args, provider_data=pdata,
                )
            )
        return tool_calls

    def finalize(self, *, was_interrupted: bool = False) -> LLMResponse:
        if self._completed_response is not None:
            resp = normalize_responses_response(self._completed_response, model=self._model, issuer_kind=self._issuer_kind)
            if not resp.content and self._text_parts:
                resp.content = "".join(self._text_parts)
            if not resp.content and not resp.tool_calls and self._refusal_parts:
                resp.content = "".join(self._refusal_parts)
                resp.finish_reason = "content_filter"
            if not resp.reasoning and self._reasoning_parts:
                resp.reasoning = "".join(self._reasoning_parts)
                resp.provider_data.setdefault("reasoning_content", resp.reasoning)
            if was_interrupted:
                resp.tool_calls.clear()
            elif not resp.tool_calls and self._fc_order:
                if resp.finish_reason != "stop":
                    raise InvalidProviderResponseError("Responses stream ended before function calls completed")
                if streamed_tcs := self._build_streamed_tool_calls():
                    resp.tool_calls = streamed_tcs
                    resp.finish_reason = "tool_calls"
            return resp

        if not was_interrupted:
            raise EmptyStreamError("OpenAI Responses stream closed without a response.completed event")

        content_text = "".join(self._text_parts) if self._text_parts else None
        reasoning_text = "".join(self._reasoning_parts) if self._reasoning_parts else None
        provider_data = {"reasoning_content": reasoning_text} if reasoning_text else {}
        return LLMResponse(
            content=content_text, finish_reason="interrupted",
            reasoning=reasoning_text, usage=UsageInfo(), model=self._model, provider_data=provider_data,
        )


def _stream_responses_api(
    client: Any,
    kwargs: dict[str, Any],
    *,
    callbacks: StreamCallbacks,
    model: str = "",
    issuer_kind: str = "openai_responses",
    stale_timeout: float = 180.0,
) -> LLMResponse:
    raw_stream = client.responses.create(**{**kwargs, "stream": True})
    assembler = _ResponsesStreamAssembler(callbacks=callbacks, model=model, issuer_kind=issuer_kind)
    last_event_at = time.monotonic()
    try:
        for event in raw_stream:
            now = time.monotonic()
            if stale_timeout > 0 and (now - last_event_at) > stale_timeout:
                raise StreamStallError(f"OpenAI Responses stream stalled for {now - last_event_at:.1f}s (limit {stale_timeout:.0f}s)")
            last_event_at = now
            if callbacks.is_interrupted is not None and callbacks.is_interrupted():
                break
            assembler.feed(event)
    finally:
        _close_quietly(raw_stream)
    return assembler.finalize(was_interrupted=bool(callbacks.is_interrupted and callbacks.is_interrupted()))


# ── Unified OpenAIClient ────────────────────────────────────────────────────


def _normalize_openai_api_mode(api_mode: str) -> str:
    return "responses" if (api_mode or "chat_completions").strip().lower() in ("responses", "openai_responses", "codex_responses") else "chat_completions"


class OpenAIClient(LLMClient):
    """Unified OpenAI Chat Completions and OpenAI Responses API client."""

    def __init__(
        self, *, model: str, api_key: str | None = None, base_url: str | None = None,
        api_mode: str = "chat_completions", provider_name: str = "openai",
        default_headers: dict[str, str] | None = None, extra_body: dict[str, Any] | None = None,
        request_timeout: float = 120.0, stream_stale_timeout: float = 180.0,
        reasoning_effort: str | None = None, service_tier: str | None = None,
        prompt_caching: bool = True, max_output_tokens: int | None = None,
        temperature: float | None = None, ssl_verify: bool | str = True,
        ca_bundle: str | None = None, client_cert: str | tuple[str, str] | None = None,
        sdk_client: Any = None, http_client: Any = None,
    ) -> None:
        self._model, self._api_key, self._base_url = model, api_key, base_url
        self._api_mode, self._provider_name = _normalize_openai_api_mode(api_mode), provider_name
        self._default_headers, self._extra_body = dict(default_headers or {}), dict(extra_body or {})
        self._request_timeout, self._stream_stale_timeout = float(request_timeout), float(stream_stale_timeout)
        self._reasoning_effort, self._service_tier = reasoning_effort, service_tier
        self._prompt_caching, self._max_output_tokens, self._temperature = bool(prompt_caching), max_output_tokens, temperature
        self._ssl_verify, self._ca_bundle, self._client_cert = ssl_verify, ca_bundle, client_cert
        self._sdk_client, self._provided_http_client, self._owned_http_client = sdk_client, http_client, None
        self._lock = threading.Lock()

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    @property
    def api_mode(self) -> str:
        return self._api_mode

    def _get_sdk_client(self) -> Any:
        with self._lock:
            if self._sdk_client is not None:
                return self._sdk_client
            import openai

            http_client = self._provided_http_client
            if http_client is None:
                self._owned_http_client = build_httpx_client(
                    timeout=self._request_timeout, ssl_verify=self._ssl_verify, ca_bundle=self._ca_bundle,
                    client_cert=self._client_cert, expected_base_url=self._base_url or OPENAI_DEFAULT_BASE_URL,
                )
                http_client = self._owned_http_client

            omit_sentinel = getattr(openai, "Omit", None)
            omit_obj = omit_sentinel() if callable(omit_sentinel) else None
            headers: dict[str, Any] = dict(self._default_headers)
            lower_keys = {k.lower() for k in headers}
            if omit_obj is not None:
                if "openai-organization" not in lower_keys:
                    headers["OpenAI-Organization"] = omit_obj
                if "openai-project" not in lower_keys:
                    headers["OpenAI-Project"] = omit_obj

            using_sentinel = self._api_key is None
            if using_sentinel and "authorization" not in lower_keys:
                req_hooks = getattr(http_client, "event_hooks", None)
                if isinstance(req_hooks, dict):
                    r_list = req_hooks.setdefault("request", [])
                    if not any(getattr(fn, "_hermes_strip_openai_sentinel", False) for fn in r_list):
                        def _strip_openai_sentinel(request: Any) -> None:
                            if request.headers.get("authorization") == f"Bearer {_OPENAI_GATEWAY_SENTINEL}":
                                del request.headers["authorization"]

                        setattr(_strip_openai_sentinel, "_hermes_strip_openai_sentinel", True)
                        r_list.append(_strip_openai_sentinel)

            client_kwargs: dict[str, Any] = {
                # Explicit non-empty api_key and base_url prevent openai SDK from reading os.environ
                "api_key": _OPENAI_GATEWAY_SENTINEL if using_sentinel else self._api_key,
                "base_url": self._base_url or OPENAI_DEFAULT_BASE_URL,
                "max_retries": 0, "timeout": self._request_timeout, "http_client": http_client,
                "default_headers": headers,
            }
            self._sdk_client = openai.OpenAI(**client_kwargs)
            return self._sdk_client

    def _active_reasoning(
        self, target_model: str, reasoning: dict[str, Any] | str | None, reasoning_effort: str | None
    ) -> tuple[str | None, dict[str, Any] | None]:
        merged = normalize_reasoning_config(reasoning, reasoning_effort if reasoning_effort is not None else self._reasoning_effort)
        if not merged or openai_model_rejects_reasoning(target_model):
            return None, None
        effort = str(merged.get("effort") or "").strip().lower()
        return (effort, merged) if effort and effort not in _REASONING_OFF_VALUES else (None, None)

    def _attach_common_kwargs(
        self, kwargs: dict[str, Any], *, service_tier: str | None, extra_headers: dict[str, str] | None,
        extra_body: dict[str, Any] | None, timeout: float | None, merged_extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if eff_tier := (service_tier or self._service_tier):
            kwargs["service_tier"] = eff_tier
        if extra_headers:
            kwargs["extra_headers"] = dict(extra_headers)
        body = merged_extra_body if merged_extra_body is not None else {**self._extra_body, **(extra_body or {})}
        if body:
            kwargs["extra_body"] = body
        if timeout is not None:
            kwargs["timeout"] = float(timeout)
        return kwargs

    def build_chat_request_kwargs(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None, model: str | None = None,
        max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
        stop: list[str] | None = None, reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None, service_tier: str | None = None, prompt_cache: bool = True,
        static_system_prefix: str | None = None, session_id: str | None = None,
        extra_headers: dict[str, str] | None = None, extra_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        target_model = model or self._model
        wire_messages = sanitize_chat_messages(
            messages, tools=tools, tool_choice=tool_choice,
            model=target_model, base_url=self._base_url, provider_name=self._provider_name,
        )
        wire_tools = sanitize_chat_tools(tools)

        kwargs: dict[str, Any] = {"model": target_model, "messages": wire_messages}
        if wire_tools:
            kwargs["tools"] = wire_tools
            if tool_choice is not None:
                kwargs["tool_choice"] = _normalize_tool_choice(tool_choice, responses=False)

        if (eff_max := (max_tokens or self._max_output_tokens)) is not None:
            kwargs["max_completion_tokens" if _uses_max_completion_tokens(target_model, self._base_url) else "max_tokens"] = eff_max
        if (eff_temp := (temperature if temperature is not None else self._temperature)) is not None:
            kwargs["temperature"] = eff_temp
        if top_p is not None:
            kwargs["top_p"] = top_p
        if stop:
            kwargs["stop"] = list(stop)

        effort, _ = self._active_reasoning(target_model, reasoning, reasoning_effort)
        if effort:
            kwargs["reasoning_effort"] = effort

        merged_extra_body = {**self._extra_body, **(extra_body or {})}
        if self._prompt_caching and prompt_cache and _is_openai_first_party(self._base_url):
            if cache_key := build_prompt_cache_key(session_id=session_id, static_system_prefix=static_system_prefix, model=target_model):
                merged_extra_body.setdefault("prompt_cache_key", cache_key)

        return self._attach_common_kwargs(
            kwargs, service_tier=service_tier, extra_headers=extra_headers,
            extra_body=extra_body, timeout=timeout, merged_extra_body=merged_extra_body,
        )

    def build_responses_request_kwargs(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None, model: str | None = None,
        max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
        reasoning: dict[str, Any] | str | None = None, reasoning_effort: str | None = None,
        service_tier: str | None = None, prompt_cache: bool = True,
        static_system_prefix: str | None = None, session_id: str | None = None,
        extra_headers: dict[str, str] | None = None, extra_body: dict[str, Any] | None = None,
        timeout: float | None = None, drop_replay_item_ids: bool = False,
    ) -> dict[str, Any]:
        target_model = model or self._model
        instructions, input_items = convert_messages_to_responses_input(
            messages, tools=tools, tool_choice=tool_choice, model=target_model,
            base_url=self._base_url, provider_name=self._provider_name,
            drop_replay_item_ids=drop_replay_item_ids,
        )
        wire_tools = convert_tools_to_responses(tools)

        kwargs: dict[str, Any] = {"model": target_model, "input": input_items, "store": False}
        if instructions:
            kwargs["instructions"] = instructions
        if wire_tools:
            kwargs["tools"] = wire_tools
            if tool_choice is not None:
                kwargs["tool_choice"] = _normalize_tool_choice(tool_choice, responses=True)
        if (eff_max := (max_tokens or self._max_output_tokens or get_model_max_output_tokens(target_model))) is not None:
            kwargs["max_output_tokens"] = eff_max

        effort, merged_reasoning = self._active_reasoning(target_model, reasoning, reasoning_effort)
        if effort and merged_reasoning is not None:
            kwargs["reasoning"] = {"effort": effort, "summary": str(merged_reasoning.get("summary") or "auto")}
            kwargs["include"] = ["reasoning.encrypted_content"]
        else:
            if (eff_temp := (temperature if temperature is not None else self._temperature)) is not None:
                kwargs["temperature"] = eff_temp
            if top_p is not None:
                kwargs["top_p"] = top_p

        if self._prompt_caching and prompt_cache:
            if cache_key := build_prompt_cache_key(session_id=session_id, static_system_prefix=static_system_prefix, model=target_model):
                kwargs["prompt_cache_key"] = cache_key

        return self._attach_common_kwargs(
            kwargs, service_tier=service_tier, extra_headers=extra_headers, extra_body=extra_body, timeout=timeout,
        )

    def complete(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None, model: str | None = None,
        max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
        stop: list[str] | None = None, reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None, service_tier: str | None = None, stream: bool = True,
        on_text_delta: Callable[[str], None] | None = None, on_thinking_delta: Callable[[str], None] | None = None,
        on_tool_call_start: Callable[[str], None] | None = None, on_first_delta: Callable[[], None] | None = None,
        is_interrupted: Callable[[], bool] | None = None, callbacks: StreamCallbacks | None = None,
        prompt_cache: bool = True, cache_ttl: str = "5m", static_system_prefix: str | None = None,
        session_id: str | None = None, extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None, timeout: float | None = None,
        stream_stale_timeout: float | None = None,
    ) -> LLMResponse:
        del cache_ttl  # OpenAI prompt caching uses automatic prefix / prompt_cache_key
        target_model = model or self._model
        aliases = tool_name_aliases(tools)
        resolved_cb = resolve_callbacks(
            callbacks, on_text_delta=on_text_delta, on_thinking_delta=on_thinking_delta,
            on_tool_call_start=on_tool_call_start, on_first_delta=on_first_delta, is_interrupted=is_interrupted,
            tool_aliases=aliases,
        )
        eff_effort = reasoning_effort or (
            reasoning.get("effort") if isinstance(reasoning, dict)
            else (reasoning if isinstance(reasoning, str) else self._reasoning_effort)
        )
        eff_stale = resolve_stream_stale_timeout(
            target_model, stream_stale_timeout if stream_stale_timeout is not None else self._stream_stale_timeout,
            reasoning_effort=eff_effort,
        )
        client = self._get_sdk_client()
        common = dict(
            tools=tools, tool_choice=tool_choice, model=target_model, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, reasoning=reasoning, reasoning_effort=reasoning_effort,
            service_tier=service_tier, prompt_cache=prompt_cache, static_system_prefix=static_system_prefix,
            session_id=session_id, extra_headers=extra_headers, extra_body=extra_body, timeout=timeout,
        )

        if self._api_mode == "responses":
            issuer_kind = _responses_issuer_kind(self._base_url, self._provider_name)

            def _send(payload: dict[str, Any]) -> LLMResponse:
                if stream:
                    return _stream_responses_api(
                        client, payload, callbacks=resolved_cb, model=target_model,
                        issuer_kind=issuer_kind, stale_timeout=eff_stale,
                    )
                return normalize_responses_response(
                    client.responses.create(**payload), model=target_model, issuer_kind=issuer_kind
                )

            kwargs = self.build_responses_request_kwargs(messages, **common)
            try:
                result = _send(kwargs)
            except Exception as exc:
                if (
                    not any(item.get("encrypted_content") for item in kwargs["input"])
                    or classify_api_error(exc).reason is not FailoverReason.invalid_encrypted_content
                    or (resolved_cb.is_interrupted and resolved_cb.is_interrupted())
                ):
                    raise
                # Remove only provider-specific state on a fresh outbound copy.
                # Tool call IDs and the original stored transcript remain intact.
                clean_input = [
                    {k: v for k, v in item.items() if k != "id"}
                    for item in kwargs["input"] if item.get("type") != "reasoning"
                ]
                result = _send({**kwargs, "input": clean_input})
        else:
            kwargs = self.build_chat_request_kwargs(messages, stop=stop, **common)
            if stream:
                result = _stream_chat_completions(client, kwargs, callbacks=resolved_cb, model=target_model, stale_timeout=eff_stale)
            else:
                result = normalize_chat_completion_response(client.chat.completions.create(**kwargs), model=target_model)
        return restore_tool_names(result, aliases)

    def close(self) -> None:
        with self._lock:
            sdk_client, owned_http = self._sdk_client, self._owned_http_client
            self._sdk_client = self._owned_http_client = None
        _close_quietly(sdk_client)
        _close_quietly(owned_http)


__all__ = [
    "OPENAI_DEFAULT_BASE_URL", "OpenAIClient", "build_prompt_cache_key",
    "convert_messages_to_responses_input", "convert_tools_to_responses",
    "normalize_chat_completion_response", "normalize_responses_response",
    "sanitize_chat_messages", "sanitize_chat_tools",
]
