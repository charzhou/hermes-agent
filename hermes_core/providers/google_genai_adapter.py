"""Google GenAI SDK adapter (``ApiMode.GOOGLE_GENAI``) for ``hermes-core``.

Targets the official ``google-genai`` Python SDK (``from google import genai``)
with full enterprise LLM gateway support:
- Lazy ``google-genai`` import for fast startup and zero import-time side effects,
  raising a clear ``ImportError`` if the bundled ``google-genai`` package is unavailable.
- Strict ZERO ambient environment reads: always passes explicit ``vertexai=False``
  and explicit non-empty ``api_key`` (never ``None`` so ``genai.Client`` cannot read
  ``GOOGLE_API_KEY``/``GEMINI_API_KEY`` or invoke ADC). When an enterprise gateway
  authenticates solely via custom ``default_headers`` with no ``api_key``, injects
  an ``httpx`` request hook stripping the sentinel ``x-goog-api-key`` header.
- Full enterprise gateway routing via ``types.HttpOptions`` (``base_url``,
  ``api_version``, custom ``headers``, ``timeout``, and hardened per-client
  ``httpx_client`` honoring ``ssl_verify`` / ``ca_bundle`` / ``client_cert`` +
  same-origin redirect guard).
- Full protocol fidelity:
  - OpenAI messages -> ``system_instruction`` + Gemini ``Content`` list
    (``role="user"`` / ``role="model"``), merging consecutive same-role turns.
  - Multi-turn ``function_call`` / ``function_response`` mapping ``tool_call_id``
    -> tool ``name`` (preserving ``id`` on function calls & responses).
  - Multimodal ``data:`` base64 image parts -> ``Part.from_bytes``.
  - ``thought`` and ``thought_signature`` round-trip replay via
    ``assistant["google_content_parts"]`` (JSON-serializable dicts storing base64
    ``thought_signature`` bytes cleanly across SQLite/JSON persistence!).
  - OpenAI JSON Schema -> Gemini ``FunctionDeclaration`` (stripping unsupported
    ``$schema`` / ``additionalProperties`` / nullable unions), ``tool_choice`` ->
    ``FunctionCallingConfig``, and tool-history text degradation when ``tools=None``
    or ``tool_choice="none"``.
  - ``reasoning_effort`` -> ``ThinkingConfig(include_thoughts=True, ...)``.
  - Streaming via ``generate_content_stream`` (and non-streaming ``generate_content``)
    with ``on_text_delta``, ``on_thinking_delta``, ``on_tool_call_start``,
    ``on_first_delta``, mid-stream ``is_interrupted()``, and ``UsageInfo.from_google_genai``.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import re
import threading
import time
from typing import Any, Callable

from hermes_core.providers.base import (
    EmptyStreamError,
    InvalidProviderResponseError,
    LLMClient,
    LLMResponse,
    StreamCallbacks,
    StreamStallError,
    ToolCall,
    UsageInfo,
    build_httpx_client,
    coerce_tool_name,
    complete_tool_arguments,
    deterministic_call_id,
    normalize_finish_reason,
    normalize_reasoning_config,
    repair_tool_call_arguments_with_flag,
    resolve_callbacks,
    restore_tool_names,
    safe_invoke,
    sanitize_structure_surrogates,
    sanitize_surrogates,
    strip_nullable_unions,
    tool_history_for_request,
    tool_name_aliases,
)
from hermes_core.providers.metadata import get_model_max_output_tokens
from hermes_core.runtime.timeouts import resolve_stream_stale_timeout

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────────

GOOGLE_GENAI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"
_GATEWAY_AUTH_SENTINEL = "hermes-gateway-injected-auth"

_DATA_URL_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)
_THINKING_OFF_VALUES: frozenset[str] = frozenset({"none", "off", "false", "0", "disabled", "disable"})

# Gemini 2.5 thinking_budget mapping (tokens); Gemini 3+ also accepts thinking_level
_EFFORT_TO_THINKING_BUDGET: dict[str, int] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 24576,
    "max": 32768,
    "ultra": 32768,
}

_EFFORT_TO_THINKING_LEVEL: dict[str, str] = {
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
    "xhigh": "HIGH",
    "max": "HIGH",
    "ultra": "HIGH",
}

_UNSUPPORTED_GEMINI_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "additionalProperties",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "const",
        "examples",
        "default",
        "title",
    }
)

_GOOGLE_FINISH_REASON_MAP: dict[str, str] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "IMAGE_RECITATION": "content_filter",
    "MODEL_ARMOR": "content_filter",
    "JAILBREAK": "content_filter",
    "LANGUAGE": "failed",
    "NO_IMAGE": "failed",
    "IMAGE_OTHER": "failed",
    "MALFORMED_FUNCTION_CALL": "failed",
    "UNEXPECTED_TOOL_CALL": "failed",
    "FINISH_REASON_UNSPECIFIED": "stop",
    "OTHER": "failed",
}


# ── Lazy SDK Import ─────────────────────────────────────────────────────────


def require_google_genai_sdk() -> tuple[Any, Any]:
    """Lazily import ``google.genai`` and ``google.genai.types``."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is required for ApiMode.GOOGLE_GENAI "
            "(included with hermes-core)."
        ) from exc
    return genai, types


# ── Schema Sanitization ─────────────────────────────────────────────────────


def _sanitize_gemini_schema_node(
    node: Any, *, root: dict[str, Any], path: str, active_refs: frozenset[str] = frozenset()
) -> Any:
    """Recursively sanitize a JSON Schema for Google GenAI ``FunctionDeclaration``."""
    if isinstance(node, list):
        return [
            _sanitize_gemini_schema_node(item, root=root, path=f"{path}[{i}]", active_refs=active_refs)
            for i, item in enumerate(node)
        ]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        # Resolve before dropping definitions. Never fetch external references.
        from hermes_core.tools.schemas import resolve_local_schema_ref

        ref = node["$ref"]
        resolved = resolve_local_schema_ref(node, root)
        if not isinstance(ref, str) or ref in active_refs or "$ref" in resolved:
            raise ValueError(f"Invalid function schema at {path}: unresolved or recursive $ref {ref!r}")
        active_refs = active_refs | {ref}
        node = resolved

    # Handle OpenAI-style type: ["string", "null"] -> "string"
    cleaned: dict[str, Any] = {}
    for key, val in node.items():
        if key in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
            continue
        if key == "type" and isinstance(val, list):
            non_null = [t for t in val if t != "null"]
            cleaned["type"] = non_null[0] if non_null else "string"
            if "null" in val:
                cleaned["nullable"] = True
            continue
        if key == "enum" and isinstance(val, list):
            # Gemini enum values must be strings
            cleaned["enum"] = [str(v) for v in val if v is not None]
            continue
        if key == "properties" and isinstance(val, dict):
            cleaned["properties"] = {
                str(pk): _sanitize_gemini_schema_node(
                    pv, root=root, path=f"{path}.properties.{pk}", active_refs=active_refs
                )
                for pk, pv in val.items()
            }
            continue
        cleaned[key] = _sanitize_gemini_schema_node(val, root=root, path=f"{path}.{key}", active_refs=active_refs)

    # Ensure required keys exist in properties when properties is present
    if isinstance(cleaned.get("required"), list) and isinstance(cleaned.get("properties"), dict):
        props = cleaned["properties"]
        req = [r for r in cleaned["required"] if isinstance(r, str) and r in props]
        if req:
            cleaned["required"] = req
        else:
            cleaned.pop("required", None)

    return cleaned


def convert_tools_to_google_genai(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI-format tool definitions to Gemini ``FunctionDeclaration`` dicts."""
    if not tools:
        return []
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            raw_name = str(fn.get("name") or "")
            desc = str(fn.get("description") or "")
            params = fn.get("parameters")
        else:
            raw_name = str(tool.get("name") or "")
            desc = str(tool.get("description") or "")
            params = tool.get("parameters") or tool.get("input_schema")
        if not raw_name.strip():
            continue
        name = coerce_tool_name(raw_name)
        decl: dict[str, Any] = {
            "name": name,
            "description": sanitize_surrogates(desc) or name,
        }
        if isinstance(params, dict):
            collapsed = sanitize_structure_surrogates(strip_nullable_unions(params, keep_nullable_hint=True))
            sanitized = _sanitize_gemini_schema_node(collapsed, root=collapsed, path=f"{raw_name}.parameters")
            if isinstance(sanitized, dict) and sanitized.get("properties"):
                sanitized.setdefault("type", "object")
                decl["parameters"] = sanitized
        declarations.append(decl)
    return declarations


def build_google_tool_config(
    tool_choice: str | dict[str, Any] | None,
    *,
    has_tools: bool,
) -> dict[str, Any] | None:
    """Convert OpenAI ``tool_choice`` into Gemini ``ToolConfig`` dict."""
    if not has_tools or tool_choice is None:
        return None
    if tool_choice == "auto":
        return {"function_calling_config": {"mode": "AUTO"}}
    if tool_choice == "required":
        return {"function_calling_config": {"mode": "ANY"}}
    if tool_choice == "none":
        return {"function_calling_config": {"mode": "NONE"}}
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else tool_choice.get("name")
        if isinstance(name, str) and name.strip():
            return {
                "function_calling_config": {
                    "mode": "ANY",
                    "allowed_function_names": [coerce_tool_name(name)],
                }
            }
    return None


# ── Thinking Configuration ──────────────────────────────────────────────────


def _is_gemini_3_or_newer(model: str) -> bool:
    low = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bool(re.search(r"gemini-(?:[3-9]|\d{2,})(?:[.\-]|$)", low))


def resolve_google_thinking_config(
    model: str,
    reasoning_config: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Map normalized reasoning configuration to Gemini ``ThinkingConfig`` kwargs."""
    if not reasoning_config:
        return None
    enabled_flag = reasoning_config.get("enabled")
    raw_effort = str(reasoning_config.get("effort") or "").strip().lower()
    raw_budget = reasoning_config.get("budget_tokens")

    if enabled_flag is False or raw_effort in _THINKING_OFF_VALUES:
        return {"include_thoughts": False, "thinking_budget": 0}

    if isinstance(raw_budget, int) and raw_budget >= 0:
        return {"include_thoughts": raw_budget > 0, "thinking_budget": raw_budget}

    if not raw_effort:
        if enabled_flag is True:
            raw_effort = "medium"
        else:
            return None

    if _is_gemini_3_or_newer(model):
        level = _EFFORT_TO_THINKING_LEVEL.get(raw_effort, "HIGH")
        return {"include_thoughts": True, "thinking_level": level}

    budget = _EFFORT_TO_THINKING_BUDGET.get(raw_effort, 8192)
    return {"include_thoughts": True, "thinking_budget": budget}


# ── Thought Signature Encoding Helpers ──────────────────────────────────────


def _encode_signature(sig: Any) -> str | None:
    """Encode ``thought_signature`` bytes or str into a JSON-safe base64 string."""
    if sig is None:
        return None
    if isinstance(sig, (bytes, bytearray)):
        if not sig:
            return None
        return base64.b64encode(bytes(sig)).decode("ascii")
    if isinstance(sig, str) and sig:
        return sig
    return None


def _decode_signature(sig: Any) -> bytes | None:
    """Decode a stored ``thought_signature`` (base64 str or raw bytes) back to ``bytes``."""
    if sig is None:
        return None
    if isinstance(sig, (bytes, bytearray)):
        return bytes(sig) if sig else None
    if isinstance(sig, str) and sig:
        try:
            return base64.b64decode(sig, validate=True)
        except Exception:
            return sig.encode("utf-8")
    return None


# ── Message Conversion (OpenAI -> Google GenAI dicts / SDK types) ───────────


def _parse_tool_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return sanitize_structure_surrogates(copy.deepcopy(raw_args))
    if isinstance(raw_args, str):
        repaired, _ = repair_tool_call_arguments_with_flag(raw_args)
        try:
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                return sanitize_structure_surrogates(parsed)
            return {"value": sanitize_structure_surrogates(parsed)}
        except (json.JSONDecodeError, ValueError, TypeError):
            return {}
    return {}


def _convert_image_part_to_google_dict(part: dict[str, Any]) -> dict[str, Any] | None:
    ptype = part.get("type")
    if ptype == "image" and isinstance(part.get("source"), dict):
        src = part["source"]
        if src.get("type") == "base64":
            mime = str(src.get("media_type") or "image/png").strip().lower()
            if mime == "image/jpg":
                mime = "image/jpeg"
            b64 = src.get("data")
            if isinstance(b64, str) and b64:
                try:
                    raw = base64.b64decode(b64)
                    return {"inline_data": {"mime_type": mime, "data": raw}}
                except Exception:
                    return None
    url = ""
    if ptype == "image_url":
        img = part.get("image_url")
        url = img.get("url", "") if isinstance(img, dict) else str(img or "")
    elif ptype == "input_image":
        url = str(part.get("image_url") or part.get("url") or "")
    if not url:
        return None
    m = _DATA_URL_RE.match(url.strip())
    if m:
        mime = m.group(1).strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", m.group(2)))
            return {"inline_data": {"mime_type": mime, "data": raw}}
        except Exception:
            return None
    if url.startswith(("http://", "https://", "gs://")):
        return {"file_data": {"file_uri": url, "mime_type": "image/jpeg"}}
    return None


def _convert_content_to_google_parts(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        text = sanitize_surrogates(content)
        return [{"text": text}] if text else []
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                text = sanitize_surrogates(item)
                if text:
                    parts.append({"text": text})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype in ("text", "input_text", "output_text"):
                text = sanitize_surrogates(str(item.get("text") or ""))
                if text:
                    parts.append({"text": text})
            elif itype in ("image", "image_url", "input_image"):
                converted = _convert_image_part_to_google_dict(item)
                if converted is not None:
                    parts.append(converted)
        return parts
    text = sanitize_surrogates(str(content))
    return [{"text": text}] if text else []


def _parse_tool_result_payload(raw_content: Any) -> dict[str, Any]:
    """Wrap tool output into a JSON-object dict for Gemini ``function_response.response``."""
    if isinstance(raw_content, dict):
        return sanitize_structure_surrogates(copy.deepcopy(raw_content))
    if isinstance(raw_content, list):
        texts: list[str] = []
        for part in raw_content:
            if isinstance(part, str):
                texts.append(sanitize_surrogates(part))
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                texts.append(sanitize_surrogates(str(part.get("text") or "")))
        return {"result": "\n".join(texts)}
    text = sanitize_surrogates(str(raw_content or ""))
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return sanitize_structure_surrogates(parsed)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return {"result": text}


def _build_model_parts_from_assistant(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build Gemini ``model`` parts from an assistant message, replaying ``google_content_parts``."""
    canonical_list: list[dict[str, Any]] = []
    canonical_by_id: dict[str, list[dict[str, Any]]] = {}
    for idx, tc in enumerate(msg.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_name = str(fn.get("name") or tc.get("name") or "").strip()
        if not raw_name:
            continue
        name = coerce_tool_name(raw_name)
        args = _parse_tool_args_dict(fn.get("arguments") if "arguments" in fn else tc.get("arguments"))
        tid = str(tc.get("id") or deterministic_call_id(name, json.dumps(args, sort_keys=True), idx))
        sig = fn.get("thought_signature")
        if sig is None and isinstance(tc.get("extra_content"), dict):
            google_ec = tc["extra_content"].get("google")
            if isinstance(google_ec, dict):
                sig = google_ec.get("thought_signature")
        entry = {"id": tid, "name": name, "args": args, "thought_signature": sig}
        canonical_list.append(entry)
        canonical_by_id.setdefault(tid, []).append(entry)

    stored = msg.get("google_content_parts")
    if isinstance(stored, list) and stored:
        stored_fcs = [p for p in stored if isinstance(p, dict) and isinstance(p.get("function_call"), dict)]
        positional_align = bool(canonical_list) and len(stored_fcs) == len(canonical_list)
        fc_pos = 0
        rebuilt: list[dict[str, Any]] = []
        for part in stored:
            if not isinstance(part, dict):
                continue
            out_part: dict[str, Any] = {}
            if part.get("thought") is True:
                out_part["thought"] = True
            sig_bytes = _decode_signature(part.get("thought_signature"))
            if sig_bytes is not None:
                out_part["thought_signature"] = sig_bytes

            if isinstance(part.get("function_call"), dict):
                fc = part["function_call"]
                orig_id = str(fc.get("id") or "")
                canon: dict[str, Any] | None = None
                if positional_align and fc_pos < len(canonical_list):
                    canon = canonical_list[fc_pos]
                else:
                    q = canonical_by_id.get(orig_id)
                    if q:
                        canon = q.pop(0)
                fc_pos += 1
                out_fc: dict[str, Any] = {
                    "name": canon["name"] if canon else coerce_tool_name(fc.get("name")),
                    "args": canon["args"] if canon else _parse_tool_args_dict(fc.get("args")),
                }
                fc_id = canon["id"] if canon and canon["id"] else orig_id
                if fc_id:
                    out_fc["id"] = fc_id
                out_part["function_call"] = out_fc
                rebuilt.append(out_part)
            elif "text" in part and part.get("text") is not None:
                text = sanitize_surrogates(str(part.get("text") or ""))
                if text or sig_bytes is not None:
                    out_part["text"] = text
                    rebuilt.append(out_part)
        if rebuilt:
            return rebuilt

    parts = _convert_content_to_google_parts(msg.get("content"))
    for entry in canonical_list:
        fc_dict: dict[str, Any] = {"name": entry["name"], "args": entry["args"]}
        if entry["id"]:
            fc_dict["id"] = entry["id"]
        fc_part: dict[str, Any] = {"function_call": fc_dict}
        sig_bytes = _decode_signature(entry.get("thought_signature"))
        if sig_bytes is not None:
            fc_part["thought_signature"] = sig_bytes
        parts.append(fc_part)
    return parts


def convert_messages_to_google_genai(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI-format chat messages to ``(system_instruction, gemini_contents)``.

    Returns pure dict structures (safe for offline inspection and testing without
    importing ``google.genai``); :func:`_materialize_sdk_contents` converts them
    into ``types.Content`` / ``types.Part`` instances at request time.
    """
    effective = tool_history_for_request(messages, tools, tool_choice=tool_choice)
    system_parts: list[str] = []
    raw_turns: list[dict[str, Any]] = []
    # Map tool_call_id -> tool name from preceding assistant tool calls
    call_id_to_name: dict[str, str] = {}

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
            continue

        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_id = str(tc.get("id") or "")
                tc_name = str(fn.get("name") or tc.get("name") or "").strip()
                if tc_id and tc_name:
                    call_id_to_name[tc_id] = coerce_tool_name(tc_name)
            parts = _build_model_parts_from_assistant(msg)
            if parts:
                raw_turns.append({"role": "model", "parts": parts})
            continue

        if role == "tool":
            tid = str(msg.get("tool_call_id") or "")
            tool_name = (
                call_id_to_name.get(tid)
                or coerce_tool_name(msg.get("name"))
                if (tid in call_id_to_name or msg.get("name"))
                else "tool"
            )
            fr_dict: dict[str, Any] = {
                "name": tool_name,
                "response": _parse_tool_result_payload(msg.get("content")),
            }
            if tid:
                fr_dict["id"] = tid
            extra_parts: list[dict[str, Any]] = []
            if isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if isinstance(item, dict) and item.get("type") in ("image", "image_url", "input_image"):
                        img = _convert_image_part_to_google_dict(item)
                        if img is not None:
                            extra_parts.append(img)
            raw_turns.append({"role": "user", "parts": [{"function_response": fr_dict}, *extra_parts]})
            continue

        if role == "user":
            parts = _convert_content_to_google_parts(msg.get("content"))
            if not parts:
                parts = [{"text": "."}]
            raw_turns.append({"role": "user", "parts": parts})

    # Merge consecutive same-role turns (Gemini requires alternating user/model turns)
    merged: list[dict[str, Any]] = []
    for turn in raw_turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["parts"].extend(turn["parts"])
        else:
            merged.append({"role": turn["role"], "parts": list(turn["parts"])})

    if not merged or merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "parts": [{"text": "."}]})

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, merged


# ── SDK Materialization Helpers ─────────────────────────────────────────────


def _materialize_sdk_part(part_dict: dict[str, Any], types_mod: Any) -> Any:
    """Convert an internal Gemini part dict into a ``google.genai.types.Part``."""
    kwargs: dict[str, Any] = {}
    if part_dict.get("thought") is True:
        kwargs["thought"] = True
    if part_dict.get("thought_signature") is not None:
        kwargs["thought_signature"] = part_dict["thought_signature"]

    if "function_call" in part_dict:
        fc = part_dict["function_call"]
        fc_kwargs: dict[str, Any] = {"name": fc["name"], "args": fc.get("args") or {}}
        if fc.get("id"):
            fc_kwargs["id"] = fc["id"]
        kwargs["function_call"] = types_mod.FunctionCall(**fc_kwargs)
        return types_mod.Part(**kwargs)

    if "function_response" in part_dict:
        fr = part_dict["function_response"]
        fr_kwargs: dict[str, Any] = {"name": fr["name"], "response": fr.get("response") or {}}
        if fr.get("id"):
            fr_kwargs["id"] = fr["id"]
        kwargs["function_response"] = types_mod.FunctionResponse(**fr_kwargs)
        return types_mod.Part(**kwargs)

    if "inline_data" in part_dict:
        blob = part_dict["inline_data"]
        from_bytes = getattr(types_mod.Part, "from_bytes", None)
        if callable(from_bytes) and not kwargs:
            return from_bytes(data=blob["data"], mime_type=blob["mime_type"])
        kwargs["inline_data"] = types_mod.Blob(data=blob["data"], mime_type=blob["mime_type"])
        return types_mod.Part(**kwargs)

    if "file_data" in part_dict:
        fd = part_dict["file_data"]
        kwargs["file_data"] = types_mod.FileData(
            file_uri=fd["file_uri"],
            mime_type=fd.get("mime_type"),
        )
        return types_mod.Part(**kwargs)

    kwargs["text"] = str(part_dict.get("text") or "")
    return types_mod.Part(**kwargs)


def _materialize_sdk_contents(contents: list[dict[str, Any]], types_mod: Any) -> list[Any]:
    return [
        types_mod.Content(
            role=turn["role"],
            parts=[_materialize_sdk_part(p, types_mod) for p in turn["parts"]],
        )
        for turn in contents
    ]


def _materialize_sdk_config(
    config_dict: dict[str, Any],
    types_mod: Any,
) -> Any:
    kwargs: dict[str, Any] = {}
    for direct_key in (
        "system_instruction",
        "max_output_tokens",
        "temperature",
        "top_p",
        "stop_sequences",
    ):
        if direct_key in config_dict and config_dict[direct_key] is not None:
            kwargs[direct_key] = config_dict[direct_key]

    if config_dict.get("function_declarations"):
        decls = []
        for decl in config_dict["function_declarations"]:
            try:
                decls.append(types_mod.FunctionDeclaration(**decl))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid function schema for {decl['name']}: {exc}") from exc
        kwargs["tools"] = [types_mod.Tool(function_declarations=decls)]

    if isinstance(config_dict.get("tool_config"), dict):
        fcc = config_dict["tool_config"].get("function_calling_config")
        if isinstance(fcc, dict):
            kwargs["tool_config"] = types_mod.ToolConfig(
                function_calling_config=types_mod.FunctionCallingConfig(**fcc)
            )

    if isinstance(config_dict.get("thinking_config"), dict):
        kwargs["thinking_config"] = types_mod.ThinkingConfig(**config_dict["thinking_config"])

    if isinstance(config_dict.get("http_options"), dict):
        kwargs["http_options"] = types_mod.HttpOptions(**config_dict["http_options"])

    # Forward any caller extra_body fields supported on GenerateContentConfig
    extra_body = config_dict.get("extra_body")
    if isinstance(extra_body, dict):
        for k, v in extra_body.items():
            kwargs.setdefault(k, v)

    return types_mod.GenerateContentConfig(**kwargs)


# ── SDK Client Builder (Zero Ambient Env) ───────────────────────────────────


def build_google_genai_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    api_version: str | None = None,
    default_headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    ssl_verify: bool | str = True,
    ca_bundle: str | None = None,
    client_cert: str | tuple[str, str] | None = None,
    http_client: Any = None,
) -> tuple[Any, Any]:
    """Construct a zero-env ``google.genai.Client`` and its owned ``httpx.Client``.

    ALWAYS passes ``vertexai=False`` and a non-empty ``api_key`` so the SDK never
    reads ``GOOGLE_API_KEY`` / ``GEMINI_API_KEY`` from ``os.environ`` or invokes ADC.
    When ``api_key`` is omitted (enterprise gateway authenticating purely via
    ``default_headers``), installs a request hook stripping the sentinel
    ``x-goog-api-key`` header before wire dispatch.
    """
    genai, types_mod = require_google_genai_sdk()
    expected_url = (base_url or GOOGLE_GENAI_DEFAULT_BASE_URL).strip()
    using_sentinel = not (isinstance(api_key, str) and api_key.strip())
    effective_key = _GATEWAY_AUTH_SENTINEL if using_sentinel else api_key.strip()

    owned_http: Any = None
    if http_client is None:
        hooks: dict[str, list[Callable[..., Any]]] = {}
        if using_sentinel:
            def _strip_sentinel_api_key(request: Any) -> None:
                if request.headers.get("x-goog-api-key") == _GATEWAY_AUTH_SENTINEL:
                    del request.headers["x-goog-api-key"]

            setattr(_strip_sentinel_api_key, "_hermes_strip_google_sentinel", True)
            hooks["request"] = [_strip_sentinel_api_key]

        owned_http = build_httpx_client(
            timeout=timeout,
            ssl_verify=ssl_verify,
            ca_bundle=ca_bundle,
            client_cert=client_cert,
            expected_base_url=expected_url,
            event_hooks=hooks or None,
        )
        http_client = owned_http
    elif using_sentinel:
        existing_hooks = getattr(http_client, "event_hooks", None)
        if isinstance(existing_hooks, dict):
            req_hooks = existing_hooks.setdefault("request", [])
            if not any(getattr(fn, "_hermes_strip_google_sentinel", False) for fn in req_hooks):
                def _strip_provided_sentinel(request: Any) -> None:
                    if request.headers.get("x-goog-api-key") == _GATEWAY_AUTH_SENTINEL:
                        del request.headers["x-goog-api-key"]

                setattr(_strip_provided_sentinel, "_hermes_strip_google_sentinel", True)
                req_hooks.append(_strip_provided_sentinel)

    http_opts_kwargs: dict[str, Any] = {
        "httpx_client": http_client,
        # google-genai HttpOptions.timeout is in milliseconds (int)
        "timeout": max(1000, int(timeout * 1000)),
    }
    if base_url and base_url.strip():
        http_opts_kwargs["base_url"] = base_url.strip()
    if api_version and api_version.strip():
        http_opts_kwargs["api_version"] = api_version.strip()
    if default_headers:
        http_opts_kwargs["headers"] = dict(default_headers)

    http_options = types_mod.HttpOptions(**http_opts_kwargs)
    client = genai.Client(
        vertexai=False,
        api_key=effective_key,
        http_options=http_options,
    )
    return client, owned_http


# ── Response & Stream Normalization ─────────────────────────────────────────


def _read_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _google_reason_name(raw: Any) -> str:
    # Handle Enum members (e.g. FinishReason.STOP -> "STOP")
    val = getattr(raw, "value", raw)
    name = getattr(raw, "name", None)
    text = str(val or name or "").strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text


def _normalize_google_finish_reason(raw: Any, *, has_tool_calls: bool = False) -> str:
    text = _google_reason_name(raw)
    reason = _GOOGLE_FINISH_REASON_MAP.get(text, normalize_finish_reason(text))
    if has_tool_calls:
        if reason not in ("stop", "tool_calls") or text == "FINISH_REASON_UNSPECIFIED":
            raise InvalidProviderResponseError(f"Gemini tool turn ended with {text}")
        return "tool_calls"
    return reason


def _google_block_reason(response: Any) -> str | None:
    reason = _google_reason_name(_read_field(_read_field(response, "prompt_feedback"), "block_reason"))
    return reason if reason and not reason.endswith("UNSPECIFIED") else None


def _extract_part_fields(
    part: Any,
    *,
    call_index: int,
) -> tuple[str | None, str | None, ToolCall | None, dict[str, Any] | None]:
    """Extract ``(text, thinking, tool_call, replay_part_dict)`` from one Gemini Part."""
    is_thought = bool(_read_field(part, "thought", False))
    sig_raw = _read_field(part, "thought_signature")
    sig_encoded = _encode_signature(sig_raw)

    fc = _read_field(part, "function_call")
    if fc is not None:
        raw_name = str(_read_field(fc, "name") or "").strip()
        if not raw_name:
            return None, None, None, None
        name = coerce_tool_name(raw_name)
        raw_args = _read_field(fc, "args")
        args_dict = sanitize_structure_surrogates(copy.deepcopy(complete_tool_arguments({} if raw_args is None else raw_args, name)))
        args_str = json.dumps(args_dict, ensure_ascii=False)
        fc_id = str(_read_field(fc, "id") or "") or deterministic_call_id(name, args_str, call_index)
        pdata: dict[str, Any] | None = {"thought_signature": sig_encoded} if sig_encoded else None
        tc = ToolCall(
            id=fc_id,
            name=name,
            arguments=args_str,
            provider_data=pdata,
        )
        replay: dict[str, Any] = {
            "function_call": {"id": fc_id, "name": name, "args": args_dict},
        }
        if sig_encoded:
            replay["thought_signature"] = sig_encoded
        return None, None, tc, replay

    text_val = _read_field(part, "text")
    if isinstance(text_val, str) and (text_val or sig_encoded):
        replay = {"text": text_val}
        if is_thought:
            replay["thought"] = True
        if sig_encoded:
            replay["thought_signature"] = sig_encoded
        if is_thought:
            return None, text_val or None, None, replay
        return text_val or None, None, None, replay

    return None, None, None, None


def normalize_google_genai_response(response: Any, *, model: str = "") -> LLMResponse:
    """Normalize a ``google.genai`` ``GenerateContentResponse`` (or dict) into :class:`LLMResponse`."""
    candidates = _read_field(response, "candidates") or []
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    replay_parts: list[dict[str, Any]] = []
    raw_finish: Any = _google_block_reason(response)

    if candidates:
        cand = candidates[0]
        raw_finish = _read_field(cand, "finish_reason")
        content_obj = _read_field(cand, "content")
        parts = _read_field(content_obj, "parts") or []
        for part in parts:
            t_txt, th_txt, tc, rep = _extract_part_fields(part, call_index=len(tool_calls))
            if t_txt:
                text_parts.append(t_txt)
            if th_txt:
                thinking_parts.append(th_txt)
            if tc is not None:
                tool_calls.append(tc)
            if rep is not None:
                replay_parts.append(rep)

    usage = UsageInfo.from_google_genai(_read_field(response, "usage_metadata"))
    resp_model = str(_read_field(response, "model_version") or _read_field(response, "model") or model)
    resp_id = _read_field(response, "response_id") or _read_field(response, "id")
    finish_reason = _normalize_google_finish_reason(raw_finish, has_tool_calls=bool(tool_calls))

    content_text = "".join(text_parts) if text_parts else None
    reasoning_text = "".join(thinking_parts) if thinking_parts else None
    provider_data: dict[str, Any] = {"google_finish_reason": _google_reason_name(raw_finish)} if raw_finish else {}
    if replay_parts:
        provider_data["google_content_parts"] = replay_parts
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text

    return LLMResponse(
        content=content_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        reasoning=reasoning_text,
        usage=usage,
        model=resp_model,
        response_id=str(resp_id) if resp_id else None,
        provider_data=provider_data,
        raw_response=response,
    )


def _merge_stream_replay_part(replay_parts: list[dict[str, Any]], rep: dict[str, Any]) -> None:
    """Coalesce adjacent text/thought stream deltas while keeping thought_signature & function_call intact."""
    if (
        replay_parts
        and "text" in rep
        and "function_call" not in rep
        and "thought_signature" not in rep
        and "text" in replay_parts[-1]
        and "function_call" not in replay_parts[-1]
        and "thought_signature" not in replay_parts[-1]
        and bool(replay_parts[-1].get("thought")) == bool(rep.get("thought"))
    ):
        # Allocate a buffer only for runs that actually span multiple deltas.
        # Joining at finalization keeps copying linear in the total text size.
        parts = replay_parts[-1]["text"]
        if isinstance(parts, str):
            replay_parts[-1]["text"] = [parts, rep["text"]]
        else:
            parts.append(rep["text"])
    else:
        replay_parts.append(rep)


def stream_google_genai_with_callbacks(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
    callbacks: StreamCallbacks,
    stale_timeout: float = 180.0,
) -> LLMResponse:
    """Execute ``client.models.generate_content_stream(...)`` with delta callbacks and guards."""
    raw_stream = client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=config,
    )

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    replay_parts: list[dict[str, Any]] = []
    usage = UsageInfo()
    raw_finish: Any = None
    resp_model = model
    resp_id: str | None = None
    saw_any_chunk = False
    saw_first_delta = False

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
                raise StreamStallError(
                    f"Google GenAI stream stalled for {now - last_event_at:.1f}s (limit {stale_timeout:.0f}s)"
                )
            last_event_at = now
            saw_any_chunk = True

            if callbacks.is_interrupted is not None and callbacks.is_interrupted():
                break

            c_model = _read_field(chunk, "model_version") or _read_field(chunk, "model")
            if c_model:
                resp_model = str(c_model)
            c_id = _read_field(chunk, "response_id") or _read_field(chunk, "id")
            if c_id and not resp_id:
                resp_id = str(c_id)
            c_usage = _read_field(chunk, "usage_metadata")
            if c_usage is not None:
                usage = UsageInfo.from_google_genai(c_usage)

            candidates = _read_field(chunk, "candidates") or []
            if not candidates:
                raw_finish = _google_block_reason(chunk) or raw_finish
                continue
            cand = candidates[0]
            fr = _read_field(cand, "finish_reason")
            if fr is not None:
                raw_finish = fr
            content_obj = _read_field(cand, "content")
            parts = _read_field(content_obj, "parts") or []
            for part in parts:
                t_txt, th_txt, tc, rep = _extract_part_fields(part, call_index=len(tool_calls))
                if th_txt:
                    _emit_first()
                    thinking_parts.append(th_txt)
                    safe_invoke(callbacks.on_thinking_delta, th_txt)
                if t_txt:
                    _emit_first()
                    text_parts.append(t_txt)
                    safe_invoke(callbacks.on_text_delta, t_txt)
                if tc is not None:
                    _emit_first()
                    tool_calls.append(tc)
                    safe_invoke(callbacks.on_tool_call_start, tc.name)
                if rep is not None:
                    _merge_stream_replay_part(replay_parts, rep)
    finally:
        close_fn = getattr(raw_stream, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    was_interrupted = bool(callbacks.is_interrupted and callbacks.is_interrupted())
    if not saw_any_chunk and not was_interrupted:
        raise EmptyStreamError("Google GenAI stream returned zero chunks")

    content_text = "".join(text_parts) if text_parts else None
    reasoning_text = "".join(thinking_parts) if thinking_parts else None
    if not was_interrupted and _google_reason_name(raw_finish) in ("", "FINISH_REASON_UNSPECIFIED"):
        raise EmptyStreamError("Google GenAI stream closed without a finish reason")
    if was_interrupted:
        tool_calls.clear()
    finish_reason = _normalize_google_finish_reason(raw_finish, has_tool_calls=bool(tool_calls))
    if finish_reason == "stop" and not content_text and not reasoning_text and not was_interrupted:
        raise EmptyStreamError("Google GenAI stream closed with no content or tool calls")

    provider_data: dict[str, Any] = {"google_finish_reason": _google_reason_name(raw_finish)} if raw_finish else {}
    if replay_parts:
        for part in replay_parts:
            if isinstance(text_chunks := part.get("text"), list):
                part["text"] = "".join(text_chunks)
        provider_data["google_content_parts"] = replay_parts
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text

    return LLMResponse(
        content=content_text,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        reasoning=reasoning_text,
        usage=usage,
        model=resp_model,
        response_id=resp_id,
        provider_data=provider_data,
    )


# ── Unified GoogleGenAIClient ───────────────────────────────────────────────


class GoogleGenAIClient(LLMClient):
    """Enterprise Google GenAI SDK client implementing :class:`LLMClient`."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        api_version: str | None = None,
        provider_name: str = "google_genai",
        default_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        request_timeout: float = 120.0,
        stream_stale_timeout: float = 180.0,
        reasoning_effort: str | None = None,
        prompt_caching: bool = True,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        ssl_verify: bool | str = True,
        ca_bundle: str | None = None,
        client_cert: str | tuple[str, str] | None = None,
        sdk_client: Any = None,
        http_client: Any = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._api_version = api_version
        self._provider_name = provider_name
        self._default_headers = dict(default_headers or {})
        self._extra_body = dict(extra_body or {})
        self._request_timeout = float(request_timeout)
        self._stream_stale_timeout = float(stream_stale_timeout)
        self._reasoning_effort = reasoning_effort
        self._prompt_caching = bool(prompt_caching)
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._ssl_verify = ssl_verify
        self._ca_bundle = ca_bundle
        self._client_cert = client_cert
        self._sdk_client = sdk_client
        self._provided_http_client = http_client
        self._owned_http_client: Any = None
        self._lock = threading.Lock()

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    @property
    def api_mode(self) -> str:
        return "google_genai"

    def _get_sdk_client(self) -> Any:
        with self._lock:
            if self._sdk_client is not None:
                return self._sdk_client
            client, owned_http = build_google_genai_client(
                api_key=self._api_key,
                base_url=self._base_url,
                api_version=self._api_version,
                default_headers=self._default_headers,
                timeout=self._request_timeout,
                ssl_verify=self._ssl_verify,
                ca_bundle=self._ca_bundle,
                client_cert=self._client_cert,
                http_client=self._provided_http_client,
            )
            self._sdk_client = client
            self._owned_http_client = owned_http
            return client

    def build_request_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Build pure-dict ``(model, contents, config_dict)`` without requiring SDK import."""
        target_model = model or self._model
        system_instruction, contents = convert_messages_to_google_genai(
            messages,
            tools=tools,
            tool_choice=tool_choice,
        )
        declarations = [] if tool_choice == "none" else convert_tools_to_google_genai(tools)
        tool_config = build_google_tool_config(tool_choice, has_tools=bool(declarations))

        resolved_max = (
            max_tokens
            or self._max_output_tokens
            or get_model_max_output_tokens(target_model)
        )
        merged_reasoning = normalize_reasoning_config(
            reasoning,
            reasoning_effort if reasoning_effort is not None else self._reasoning_effort,
        )
        thinking_config = resolve_google_thinking_config(target_model, merged_reasoning)

        config_dict: dict[str, Any] = {}
        if system_instruction:
            config_dict["system_instruction"] = system_instruction
        if resolved_max is not None:
            config_dict["max_output_tokens"] = resolved_max
        eff_temp = temperature if temperature is not None else self._temperature
        if eff_temp is not None:
            config_dict["temperature"] = eff_temp
        if top_p is not None:
            config_dict["top_p"] = top_p
        if stop:
            config_dict["stop_sequences"] = list(stop)
        if declarations:
            config_dict["function_declarations"] = declarations
        if tool_config:
            config_dict["tool_config"] = tool_config
        if thinking_config:
            config_dict["thinking_config"] = thinking_config

        per_req_http: dict[str, Any] = {}
        if extra_headers:
            merged_hdrs = dict(self._default_headers)
            merged_hdrs.update(extra_headers)
            per_req_http["headers"] = merged_hdrs
        if timeout is not None:
            per_req_http["timeout"] = max(1000, int(float(timeout) * 1000))
        if per_req_http:
            config_dict["http_options"] = per_req_http

        merged_extra = dict(self._extra_body)
        if extra_body:
            merged_extra.update(extra_body)
        if merged_extra:
            config_dict["extra_body"] = merged_extra

        return target_model, contents, config_dict

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None,
        service_tier: str | None = None,
        stream: bool = True,
        on_text_delta: Callable[[str], None] | None = None,
        on_thinking_delta: Callable[[str], None] | None = None,
        on_tool_call_start: Callable[[str], None] | None = None,
        on_first_delta: Callable[[], None] | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        callbacks: StreamCallbacks | None = None,
        prompt_cache: bool = True,
        cache_ttl: str = "5m",
        static_system_prefix: str | None = None,
        session_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float | None = None,
        stream_stale_timeout: float | None = None,
    ) -> LLMResponse:
        del service_tier, prompt_cache, cache_ttl, static_system_prefix, session_id
        aliases = tool_name_aliases(tools)
        target_model, contents_dicts, config_dict = self.build_request_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            reasoning=reasoning,
            reasoning_effort=reasoning_effort,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout,
        )
        resolved_cb = resolve_callbacks(
            callbacks,
            on_text_delta=on_text_delta,
            on_thinking_delta=on_thinking_delta,
            on_tool_call_start=on_tool_call_start,
            on_first_delta=on_first_delta,
            is_interrupted=is_interrupted,
            tool_aliases=aliases,
        )

        client = self._get_sdk_client()
        # Materialize google.genai.types objects when SDK is installed (when a mock
        # sdk_client is injected in tests without google-genai installed, pass dicts).
        try:
            _, types_mod = require_google_genai_sdk()
        except ImportError:
            if self._sdk_client is None:
                raise
            sdk_contents: Any = contents_dicts
            sdk_config: Any = config_dict
        else:
            sdk_contents = _materialize_sdk_contents(contents_dicts, types_mod)
            sdk_config = _materialize_sdk_config(config_dict, types_mod)

        if stream:
            eff_effort = reasoning_effort or (
                reasoning.get("effort")
                if isinstance(reasoning, dict)
                else (reasoning if isinstance(reasoning, str) else self._reasoning_effort)
            )
            eff_stale = resolve_stream_stale_timeout(
                target_model,
                stream_stale_timeout if stream_stale_timeout is not None else self._stream_stale_timeout,
                reasoning_effort=eff_effort,
            )
            result = stream_google_genai_with_callbacks(
                client,
                model=target_model,
                contents=sdk_contents,
                config=sdk_config,
                callbacks=resolved_cb,
                stale_timeout=eff_stale,
            )
            return restore_tool_names(result, aliases)

        resp = client.models.generate_content(
            model=target_model,
            contents=sdk_contents,
            config=sdk_config,
        )
        return restore_tool_names(normalize_google_genai_response(resp, model=target_model), aliases)

    def close(self) -> None:
        with self._lock:
            sdk_client = self._sdk_client
            owned_http = self._owned_http_client
            self._sdk_client = None
            self._owned_http_client = None
        if sdk_client is not None:
            close_fn = getattr(sdk_client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if owned_http is not None:
            try:
                owned_http.close()
            except Exception:
                pass


__all__ = [
    "GOOGLE_GENAI_DEFAULT_BASE_URL",
    "GoogleGenAIClient",
    "build_google_genai_client",
    "build_google_tool_config",
    "convert_messages_to_google_genai",
    "convert_tools_to_google_genai",
    "normalize_google_genai_response",
    "require_google_genai_sdk",
    "resolve_google_thinking_config",
    "stream_google_genai_with_callbacks",
]
