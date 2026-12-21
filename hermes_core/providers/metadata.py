"""Static model metadata, context-length registry, token estimation, and error-limit parsers.

Zero network fetches, zero disk persistence, zero environment reads, and zero
mutable module globals. Callers may supply overrides per call or via a
per-instance :class:`ModelMetadataRegistry`.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from hermes_core._accel import NATIVE as _NATIVE
from hermes_core.runtime.fast_json import fast_dumps_bytes

DEFAULT_FALLBACK_CONTEXT, MINIMUM_CONTEXT_LENGTH = 256_000, 8_192
CHARS_PER_TOKEN, DEFAULT_IMAGE_TOKEN_COST, DEFAULT_MAX_OUTPUT_FALLBACK = 4, 1_600, 16_384

DEFAULT_CONTEXT_LENGTHS: Mapping[str, int] = MappingProxyType({
    "claude-opus-4-7": 1_000_000, "claude-opus-4-6": 1_000_000, "claude-sonnet-4-6": 1_000_000,
    "claude-sonnet-4-5": 200_000, "claude-haiku-4-5": 200_000, "claude-opus-4-5": 200_000,
    "claude-opus-4-1": 200_000, "claude-opus-4": 200_000, "claude-sonnet-4": 200_000,
    "claude-3-7-sonnet": 200_000, "claude-3-5-sonnet": 200_000, "claude-3-5-haiku": 200_000,
    "gpt-5": 400_000, "gpt-4.1": 1_047_576, "gpt-4o": 128_000, "gpt-4-turbo": 128_000,
    "o4-mini": 200_000, "o3-pro": 200_000, "o3-mini": 200_000, "o3": 200_000, "o1-pro": 200_000, "o1-mini": 128_000, "o1": 200_000,
    "gemini-3": 1_048_576, "gemini-2.5-pro": 1_048_576, "gemini-2.5-flash": 1_048_576, "gemini-2.0-flash": 1_048_576,
})

DEFAULT_MAX_OUTPUT_TOKENS: Mapping[str, int] = MappingProxyType({
    "claude-opus-4-7": 128_000, "claude-opus-4-6": 128_000, "claude-sonnet-4-6": 64_000, "claude-sonnet-4-5": 64_000,
    "claude-haiku-4-5": 64_000, "claude-opus-4-5": 64_000, "claude-opus-4": 32_000, "claude-sonnet-4": 64_000,
    "claude-3-7-sonnet": 64_000, "claude-3-5-sonnet": 8_192, "claude-3-5-haiku": 8_192,
    "gpt-5": 128_000, "gpt-4.1": 32_768, "gpt-4o": 16_384, "o4-mini": 100_000, "o3": 100_000, "o1": 100_000,
    "gemini-3": 65_536, "gemini-2.5": 65_536, "gemini-2.0": 8_192,
})

_OPENAI_NON_REASONING_RE = re.compile(r"^(?:gpt-4(?:o|-turbo|-0|-1|-32k|$)|gpt-3\.5|chatgpt-4o)")
_REASONING_MARKERS = ("o1", "o3", "o4-mini", "gpt-5", "claude-opus-4", "claude-sonnet-4", "claude-3-7", "gemini-2.5", "gemini-3", "thinking")


def openai_model_rejects_reasoning(model: str) -> bool:
    """True for legacy OpenAI chat models that reject ``reasoning`` / ``reasoning_effort``."""
    return bool(_OPENAI_NON_REASONING_RE.match((model or "").strip().lower().rsplit("/", 1)[-1]))


def is_reasoning_model(model: str | None) -> bool:
    """Heuristic check for models that run multi-minute thinking phases."""
    lowered = (model or "").strip().lower().replace(".", "-")
    return bool(lowered) and any(m.replace(".", "-") in lowered for m in _REASONING_MARKERS)


def _longest_key_match(table: Mapping[str, int], model_lower: str) -> int | None:
    norm = model_lower.replace(".", "-")
    for key, value in sorted(table.items(), key=lambda item: len(item[0]), reverse=True):
        k = key.lower()
        if k in model_lower or k.replace(".", "-") in norm:
            return value
    return None


def _lookup_limit(model: str, table: Mapping[str, int], overrides: Mapping[str, int] | None, default: int) -> int:
    clean = str(model or "").strip()
    if not clean:
        return default
    low = clean.lower()
    if overrides and (hit := overrides.get(clean) or _longest_key_match(overrides, low)) and hit > 0:
        return hit
    return _longest_key_match(table, low) or default


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Resolved static capabilities and token limits for a model."""

    model_id: str
    context_length: int
    max_output_tokens: int
    provider: str = ""
    supports_tools: bool = True
    supports_vision: bool = True
    supports_reasoning: bool = False
    supports_prompt_cache: bool = False


def get_model_context_length(
    model: str, *, provider: str = "", config_context_length: int | None = None, overrides: Mapping[str, int] | None = None,
) -> int:
    """Resolve a model's context window from caller override -> static table -> fallback."""
    del provider
    if isinstance(config_context_length, int) and not isinstance(config_context_length, bool) and config_context_length > 0:
        return config_context_length
    return _lookup_limit(model, DEFAULT_CONTEXT_LENGTHS, overrides, DEFAULT_FALLBACK_CONTEXT)


def get_model_max_output_tokens(
    model: str, *, default: int = DEFAULT_MAX_OUTPUT_FALLBACK, overrides: Mapping[str, int] | None = None,
) -> int:
    """Resolve max output tokens for ``model`` from overrides -> static table -> ``default``."""
    return _lookup_limit(model, DEFAULT_MAX_OUTPUT_TOKENS, overrides, default)


class ModelMetadataRegistry:
    """Per-instance, thread-safe model metadata registry with caller overrides."""

    def __init__(
        self, *, context_lengths: Mapping[str, int] | None = None, max_output_tokens: Mapping[str, int] | None = None,
        models: Mapping[str, ModelMetadata] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._context_overrides, self._max_output_overrides = dict(context_lengths or {}), dict(max_output_tokens or {})
        self._models: dict[str, ModelMetadata] = dict(models or {})

    def register(self, metadata: ModelMetadata) -> None:
        with self._lock:
            self._models[metadata.model_id] = metadata
            if metadata.context_length > 0:
                self._context_overrides[metadata.model_id] = metadata.context_length
            if metadata.max_output_tokens > 0:
                self._max_output_overrides[metadata.model_id] = metadata.max_output_tokens

    def set_context_length(self, model: str, context_length: int) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        with self._lock:
            self._context_overrides[model] = context_length

    def set_max_output_tokens(self, model: str, max_output_tokens: int) -> None:
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        with self._lock:
            self._max_output_overrides[model] = max_output_tokens

    def get_context_length(self, model: str, *, provider: str = "", config_context_length: int | None = None) -> int:
        with self._lock:
            return get_model_context_length(model, provider=provider, config_context_length=config_context_length, overrides=dict(self._context_overrides))

    def get_max_output_tokens(self, model: str, *, default: int = DEFAULT_MAX_OUTPUT_FALLBACK) -> int:
        with self._lock:
            return get_model_max_output_tokens(model, default=default, overrides=dict(self._max_output_overrides))

    def get_metadata(self, model: str, *, provider: str = "", config_context_length: int | None = None) -> ModelMetadata:
        with self._lock:
            explicit = self._models.get(model)
            ctx_overrides, out_overrides = dict(self._context_overrides), dict(self._max_output_overrides)
        if explicit is not None:
            if config_context_length and config_context_length > 0 and config_context_length != explicit.context_length:
                return ModelMetadata(explicit.model_id, config_context_length, explicit.max_output_tokens, explicit.provider or provider, explicit.supports_tools, explicit.supports_vision, explicit.supports_reasoning, explicit.supports_prompt_cache)
            return explicit
        low = (model or "").lower()
        return ModelMetadata(
            model, get_model_context_length(model, provider=provider, config_context_length=config_context_length, overrides=ctx_overrides),
            get_model_max_output_tokens(model, overrides=out_overrides), provider,
            supports_reasoning=is_reasoning_model(model), supports_prompt_cache=("claude" in low or "gpt-" in low or "gemini" in low),
        )


_CONTEXT_LIMIT_PATTERNS = (
    re.compile(r"maximum context length is (\d+)\s*tokens?", re.IGNORECASE),
    re.compile(r"context(?:_|\s+)window(?:\s+is|\s+of|\s+limit)?\s*[:=]?\s*(\d+)", re.IGNORECASE),
    re.compile(r"exceeds the maximum number of tokens(?: allowed)?\s*\(?(\d+)\)?", re.IGNORECASE),
    re.compile(r"prompt is too long:\s*\d+\s*tokens?\s*>\s*(\d+)\s*maximum", re.IGNORECASE),
    re.compile(r"maximum allowed(?: input)? tokens?\s*(?:is|:)\s*(\d+)", re.IGNORECASE),
)
_COMPLETION_SPLIT_RE = re.compile(r"\((\d+)\s+(?:tokens\s+)?in (?:the messages|your prompt|the prompt)\s*[;,]\s*(\d+)\s+(?:tokens\s+)?(?:in|for) the completion\)", re.IGNORECASE)
_OUTPUT_CAP_RE = re.compile(r"(?:max_tokens|max_output_tokens|max_completion_tokens)[^0-9]{0,40}(?:must be|cannot exceed|exceeds|<=?|at most)\s*(\d+)", re.IGNORECASE)


def parse_context_limit_from_error(error_message: str) -> int | None:
    """Extract an authoritative context-window token limit from a provider error string."""
    for pat in _CONTEXT_LIMIT_PATTERNS:
        if (m := pat.search(error_message or "")) and int(m.group(1)) >= 1024:
            return int(m.group(1))
    return None


def get_context_length_from_provider_error(error_message: str, current_context_length: int) -> int | None:
    """Return a tighter context length parsed from ``error_message``, if smaller than current."""
    parsed = parse_context_limit_from_error(error_message)
    return parsed if parsed is not None and MINIMUM_CONTEXT_LENGTH <= parsed < current_context_length else None


def parse_available_output_tokens_from_error(error_message: str) -> int | None:
    """Estimate remaining output token headroom from a context/output-cap error."""
    if not error_message:
        return None
    if m_cap := _OUTPUT_CAP_RE.search(error_message):
        return int(m_cap.group(1))
    limit, m_split = parse_context_limit_from_error(error_message), _COMPLETION_SPLIT_RE.search(error_message)
    return max(0, limit - int(m_split.group(1))) if limit is not None and m_split else None


def is_output_cap_error(error_message: str) -> bool:
    """True when the error specifically rejects requested ``max_tokens`` rather than prompt length."""
    low = (error_message or "").lower()
    if not low:
        return False
    if _OUTPUT_CAP_RE.search(error_message):
        return True
    return (
        any(k in low for k in ("max_tokens", "max_output_tokens", "max_completion_tokens"))
        and any(p in low for p in ("exceed", "too large", "must be <=", "at most", "maximum allowed"))
        and "prompt is too long" not in low
        and "input is too long" not in low
    )


_CJK_DENSE_RE = re.compile("[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
_IMAGE_PART_TYPES = frozenset({"image_url", "input_image", "image"})
_STALE_THINKING_KEYS = frozenset({"reasoning", "reasoning_content"})
_UNPRICED_SIDECAR_KEYS = frozenset({"anthropic_content_blocks", "google_content_parts", "codex_message_items", "reasoning_details", "timestamp", "display_metadata"})


def estimate_tokens_rough(text: str) -> int:
    """Rough token estimate: CJK/Hangul/Kana ~1 token/char; everything else ceil(UTF-8 bytes / 4)."""
    if not text:
        return 0
    s = str(text)
    if s.isascii():
        return (len(s) + 3) // CHARS_PER_TOKEN
    if _NATIVE is not None:
        try:
            return int(_NATIVE.estimate_tokens_rough_fast(s))
        except UnicodeEncodeError:
            # A lone UTF-16 surrogate cannot be borrowed as Rust &str.
            # Match the Python estimator's byte-replacement policy below.
            pass
    stripped = _CJK_DENSE_RE.sub("", s)
    return (len(s) - len(stripped)) + ((len(stripped.encode("utf-8", "replace")) + 3) // CHARS_PER_TOKEN)


def _estimate_message_tokens(msg: Any, image_token_cost: int) -> int:
    if not isinstance(msg, dict):
        return estimate_tokens_rough(str(msg))
    # Ultra-fast path for common plain text messages ({role, content[, name, tool_call_id]}).
    content = msg.get("content")
    if type(msg) is dict and len(msg) == 2 and type(content) is str and type(role := msg.get("role")) is str:
        return 6 + estimate_tokens_rough(role) + estimate_tokens_rough(content)
    if (
        isinstance(content, str)
        and len(msg) <= 4
        and "tool_calls" not in msg
        and "codex_reasoning_items" not in msg
        and "reasoning" not in msg
        and "reasoning_content" not in msg
    ):
        total = 6  # role/dict framing overhead
        for k, v in msg.items():
            if k in _UNPRICED_SIDECAR_KEYS or (isinstance(k, str) and k.startswith("_")):
                continue
            if isinstance(v, str):
                total += estimate_tokens_rough(v)
            elif v is not None:
                total += estimate_tokens_rough(str(v))
        return total

    shadow: dict[str, Any] = {}
    image_count = 0
    drop_dup = isinstance(msg.get("reasoning_content"), str) and bool(msg["reasoning_content"].strip())
    for k, v in msg.items():
        if k in _UNPRICED_SIDECAR_KEYS or (isinstance(k, str) and k.startswith("_")) or (k == "reasoning" and drop_dup):
            continue
        if k in ("content", "output") and isinstance(v, list):
            shadow[k] = [{"type": p.get("type"), "image": "[stripped]"} if isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES else p for p in v]
            image_count += sum(1 for p in v if isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES)
        elif k == "codex_reasoning_items" and isinstance(v, list):
            shadow[k] = [{ik: iv for ik, iv in item.items() if ik != "encrypted_content"} if isinstance(item, dict) else item for item in v]
        else:
            shadow[k] = v
    return estimate_tokens_rough(str(shadow)) + image_count * image_token_cost


def _estimate_text_batch(messages: Sequence[dict[str, Any]]) -> int | None:
    if _NATIVE is not None and type(messages) is list and len(messages) >= 8:
        batch = getattr(_NATIVE, "estimate_text_batch", None)
        if batch is not None:
            return batch(messages)
    return None


def estimate_messages_tokens_rough(messages: Sequence[dict[str, Any]], *, image_token_cost: int = DEFAULT_IMAGE_TOKEN_COST, charge_stale_thinking: bool = True) -> int:
    """Rough token estimate for a conversation message list."""
    if not messages:
        return 0
    if (tokens := _estimate_text_batch(messages)) is not None:
        return tokens
    effective: Sequence[dict[str, Any]] = messages
    if not charge_stale_thinking:
        newest = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict) and messages[i].get("role") == "assistant"), -1)
        effective = [{k: v for k, v in m.items() if k not in _STALE_THINKING_KEYS} if i != newest and isinstance(m, dict) and m.get("role") == "assistant" else m for i, m in enumerate(messages)]
    return sum(_estimate_message_tokens(m, image_token_cost) for m in effective)


def estimate_tools_tokens_rough(tools: Sequence[dict[str, Any]] | None) -> int:
    """Rough token estimate for tool schema definitions."""
    if not tools:
        return 0
    total_chars = 0
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        src = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        total_chars += sum(len(src[f]) for f in ("name", "description") if isinstance(src.get(f), str))
        params = src.get("parameters") or src.get("input_schema") or {}
        try:
            total_chars += len(fast_dumps_bytes(params))
        except (TypeError, ValueError):
            total_chars += len(str(params))
    return (total_chars + 3) // CHARS_PER_TOKEN


def estimate_request_tokens_rough(messages: Sequence[dict[str, Any]], *, system_prompt: str = "", tools: Sequence[dict[str, Any]] | None = None, image_token_cost: int = DEFAULT_IMAGE_TOKEN_COST, charge_stale_thinking: bool = True) -> int:
    """Rough token estimate for a complete API request (system prompt + messages + tools)."""
    total = estimate_tokens_rough(system_prompt) if system_prompt else 0
    if messages:
        total += estimate_messages_tokens_rough(messages, image_token_cost=image_token_cost, charge_stale_thinking=charge_stale_thinking)
    return total + (estimate_tools_tokens_rough(tools) if tools else 0)


__all__ = [
    "CHARS_PER_TOKEN", "DEFAULT_CONTEXT_LENGTHS", "DEFAULT_FALLBACK_CONTEXT", "DEFAULT_IMAGE_TOKEN_COST",
    "DEFAULT_MAX_OUTPUT_FALLBACK", "DEFAULT_MAX_OUTPUT_TOKENS", "MINIMUM_CONTEXT_LENGTH", "ModelMetadata",
    "ModelMetadataRegistry", "estimate_messages_tokens_rough", "estimate_request_tokens_rough",
    "estimate_tokens_rough", "estimate_tools_tokens_rough", "get_context_length_from_provider_error",
    "get_model_context_length", "get_model_max_output_tokens", "is_output_cap_error", "is_reasoning_model",
    "openai_model_rejects_reasoning", "parse_available_output_tokens_from_error", "parse_context_limit_from_error",
]
