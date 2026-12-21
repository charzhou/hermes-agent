"""Native Anthropic Messages API adapter for ``hermes-core``.

- Adaptive and manual extended thinking policy (Claude 3.7 through 4.7+) with sampling
  parameter stripping (``temperature``/``top_p``/``top_k``)
- Per-instance cross-route thinking signature replay validation and rejection tracking
- Dimension- and byte-budget-aware screenshot eviction with cache-preserving step batching
- Copy-on-write 4-breakpoint prompt caching (5m / 1h TTL) with recursive tool-result strip,
  blank-text scrubbing, and trailing assistant padding
- Mid-stream ``usage: null`` sanitization, ``message_stop`` completeness guard, and
  stream-unavailable fallback to non-streaming ``messages.create()``
- Zero ambient ``os.environ`` reads (explicit ``sdk.Omit()`` on unused auth headers)
- Lazy ``anthropic`` SDK import for fast startup and zero import-time side effects
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import re
import struct
import threading
import time
from collections import OrderedDict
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

# ── Constants & Tiny Helpers ────────────────────────────────────────────────

ANTHROPIC_OFFICIAL_HOST = "api.anthropic.com"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
_ANTHROPIC_GATEWAY_SENTINEL = "hermes-gateway-injected-auth"

ANTHROPIC_BETA_FINE_GRAINED_TOOLS = "fine-grained-tool-streaming-2025-05-14"
ANTHROPIC_BETA_INTERLEAVED_THINKING = "interleaved-thinking-2025-05-14"
ANTHROPIC_BETA_CONTEXT_1M = "context-1m-2025-08-07"
ANTHROPIC_BETA_HEADER = f"{ANTHROPIC_BETA_FINE_GRAINED_TOOLS},{ANTHROPIC_BETA_INTERLEAVED_THINKING}"

_MAX_CACHE_BREAKPOINTS = 4
_DEFAULT_MAX_IMAGES = 100
_SOFT_IMAGE_LIMIT = 20
_MAX_IMAGE_BYTES = 24 * 1024 * 1024
_MAX_IMAGE_DIM_SOFT = 2000

_MANUAL_EFFORT_BUDGETS: dict[str, int] = {
    "low": 2048, "medium": 8192, "high": 16384, "xhigh": 24576, "max": 32768, "ultra": 32768,
}
_THINKING_OFF_VALUES: frozenset[str] = frozenset({"none", "off", "false", "0", "disabled", "disable"})
_VERSION_RE = re.compile(r"(?:claude-(?:opus|sonnet|haiku|mythos|fable)-)(\d+)(?:[.\-](\d+))?")
_DATA_URL_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)
_JPEG_SOF_MARKERS: frozenset[int] = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_USAGE_FIELDS: tuple[str, ...] = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _close_quietly(obj: Any) -> None:
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


# ── Lazy SDK Import & Endpoint Helpers ──────────────────────────────────────


def require_anthropic_sdk() -> Any:
    """Lazily import the ``anthropic`` SDK."""
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for ApiMode.ANTHROPIC (included with hermes-core)."
        ) from exc
    return anthropic


def is_anthropic_official_base_url(base_url: str | None) -> bool:
    return not (base_url and base_url.strip()) or base_url_hostname(base_url) == ANTHROPIC_OFFICIAL_HOST


def normalize_anthropic_base_url(base_url: str | None) -> str | None:
    """Strip trailing ``/v1`` because the Anthropic SDK appends ``/v1/messages``."""
    if not base_url or not base_url.strip():
        return None
    cleaned = base_url.strip().rstrip("/")
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned or None


def anthropic_beta_header_for_route(
    base_url: str | None = None,
    *,
    model: str = "",
    include_1m_beta: bool = False,
    extra_betas: list[str] | tuple[str, ...] = (),
) -> str:
    """Compute the ``anthropic-beta`` header for an Anthropic Messages request."""
    del base_url, model
    betas: list[str] = [ANTHROPIC_BETA_FINE_GRAINED_TOOLS, ANTHROPIC_BETA_INTERLEAVED_THINKING]
    if include_1m_beta:
        betas.append(ANTHROPIC_BETA_CONTEXT_1M)
    for beta in extra_betas:
        if (b := str(beta).strip()) and b not in betas:
            betas.append(b)
    return ",".join(dict.fromkeys(betas))


# ── Thinking Policy ─────────────────────────────────────────────────────────


def _canonical_claude_model_name(model: str) -> str:
    return (model or "").strip().lower().rsplit("/", 1)[-1]


def _claude_major_minor(model: str) -> tuple[int, int] | None:
    name = re.sub(r"-\d{8}(?=$|[-:])", "", _canonical_claude_model_name(model))
    m = _VERSION_RE.search(name)
    return (int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 0) if m else None


def is_anthropic_opus_47_or_newer(model: str) -> bool:
    ver = _claude_major_minor(model)
    return ver is not None and ver >= (4, 7)


def is_anthropic_adaptive_model(model: str, base_url: str | None = None) -> bool:
    del base_url
    name = _canonical_claude_model_name(model)
    ver = _claude_major_minor(name)
    if ver is None or ("haiku" in name and ver < (5, 5)):
        return False
    return ver >= (4, 6)


def is_anthropic_haiku_no_thinking(model: str) -> bool:
    name = _canonical_claude_model_name(model)
    if "haiku" not in name:
        return False
    ver = _claude_major_minor(name)
    return ver is None or ver < (4, 5)


def resolve_anthropic_thinking(
    model: str,
    reasoning_config: dict[str, Any] | None,
    max_tokens: int,
    *,
    base_url: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool, int]:
    """Resolve Anthropic ``thinking`` and ``output_config`` request fields.

    Returns ``(thinking_param, output_config, strip_sampling_params, adjusted_max_tokens)``.
    """
    strip_sampling = is_anthropic_opus_47_or_newer(model)
    if not reasoning_config:
        return None, None, strip_sampling, max_tokens

    raw_effort = str(reasoning_config.get("effort") or "").strip().lower()
    raw_budget = reasoning_config.get("budget_tokens")
    if reasoning_config.get("enabled") is False or raw_effort in _THINKING_OFF_VALUES or is_anthropic_haiku_no_thinking(model):
        return None, None, strip_sampling, max_tokens

    # Adaptive thinking (Claude 4.6+)
    if is_anthropic_adaptive_model(model, base_url=base_url) and raw_budget is None:
        effort = raw_effort or "high"
        ver = _claude_major_minor(model)
        if effort == "ultra" or (effort == "xhigh" and ver is not None and ver < (4, 7)):
            effort = "max"
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            effort = "high"
        thinking_param: dict[str, Any] = {"type": "adaptive"}
        if (display := str(reasoning_config.get("display") or "summarized")) in ("summarized", "omitted"):
            thinking_param["display"] = display
        return thinking_param, {"effort": effort}, True, max_tokens

    # Manual budget thinking (Claude 3.7 / 4.0 / 4.1 / 4.5 or explicit budget_tokens)
    budget = max(1024, raw_budget) if isinstance(raw_budget, int) and raw_budget > 0 else _MANUAL_EFFORT_BUDGETS.get(raw_effort or "medium", 8192)
    adjusted_max = max(max_tokens, budget + 1024)
    if budget >= adjusted_max:
        budget = max(1024, adjusted_max - 1024)
    return {"type": "enabled", "budget_tokens": budget}, None, strip_sampling, adjusted_max


# ── Per-Instance Thinking Signature Rejection Tracker ───────────────────────


def thinking_replay_route_key(base_url: str | None = None, model: str = "", provider_name: str = "anthropic") -> str:
    """Stable route identifier for thinking signature provenance checks."""
    host = base_url_hostname(base_url) or ANTHROPIC_OFFICIAL_HOST
    return f"{(provider_name or 'anthropic').lower()}:{host}:{_canonical_claude_model_name(model)}"


def _thinking_fingerprint(blocks: list[dict[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "thinking":
            hasher.update(f"T:{blk.get('signature') or ''}:{str(blk.get('thinking') or '')[:256]}".encode("utf-8", "ignore"))
        elif btype == "redacted_thinking":
            hasher.update(f"R:{str(blk.get('data') or '')[:256]}".encode("utf-8", "ignore"))
    return hasher.hexdigest()[:24]


class RejectedThinkingTracker:
    """Per-instance, thread-safe tracker for thinking signatures rejected by an upstream route."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._rejected_fingerprints: OrderedDict[str, None] = OrderedDict()
        self._rejected_routes: set[str] = set()

    def mark_rejected(self, route_key: str, blocks: list[dict[str, Any]] | None = None) -> None:
        with self._lock:
            if blocks:
                fp = f"{route_key}:{_thinking_fingerprint(blocks)}"
                self._rejected_fingerprints[fp] = None
                self._rejected_fingerprints.move_to_end(fp)
                while len(self._rejected_fingerprints) > self._max_entries:
                    self._rejected_fingerprints.popitem(last=False)
            else:
                self._rejected_routes.add(route_key)

    def mark_messages_rejected(self, route_key: str, messages: list[dict[str, Any]]) -> int:
        marked = 0
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                blocks = msg.get("anthropic_content_blocks")
                if isinstance(blocks, list) and any(isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking") for b in blocks):
                    self.mark_rejected(route_key, blocks)
                    marked += 1
        if marked == 0:
            self.mark_rejected(route_key, None)
        return marked

    def is_rejected(self, route_key: str, blocks: list[dict[str, Any]]) -> bool:
        with self._lock:
            return route_key in self._rejected_routes or f"{route_key}:{_thinking_fingerprint(blocks)}" in self._rejected_fingerprints

    def clear(self) -> None:
        with self._lock:
            self._rejected_fingerprints.clear()
            self._rejected_routes.clear()


def should_replay_thinking_blocks(
    msg: dict[str, Any],
    *,
    route_key: str,
    tracker: RejectedThinkingTracker | None = None,
) -> bool:
    """Return True when ``msg['anthropic_content_blocks']`` thinking blocks may be replayed."""
    blocks = msg.get("anthropic_content_blocks")
    if not isinstance(blocks, list) or not blocks:
        return False
    if tracker is not None and tracker.is_rejected(route_key, blocks):
        return False
    for blk in blocks:
        if isinstance(blk, dict) and blk.get("type") == "thinking":
            if not blk.get("signature"):
                return False
            issuer = blk.get("_route_key")
            if issuer and route_key and issuer.split(":", 2)[:2] != route_key.split(":", 2)[:2]:
                return False
    return True


# ── Dimension-Aware Image Eviction Policy ───────────────────────────────────


def parse_image_dimensions_from_bytes(data: bytes) -> tuple[int, int] | None:
    """Header-only image dimension parser supporting PNG, GIF, JPEG, and WEBP."""
    n = len(data)
    if n < 16:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return struct.unpack("<HH", data[6:10])
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and n >= 25:
        chunk = data[12:16]
        if chunk == b"VP8X" and n >= 30:
            return (1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little"))
        if chunk == b"VP8 " and n >= 30:
            w, h = struct.unpack("<HH", data[26:30])
            return (w & 0x3FFF, h & 0x3FFF)
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    if data[:2] == b"\xff\xd8":
        idx = 2
        while idx + 4 <= n:
            if data[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and data[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = data[idx]
            idx += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > n:
                break
            if marker in _JPEG_SOF_MARKERS:
                return (struct.unpack(">HH", data[idx + 3 : idx + 7])[::-1]) if idx + 7 <= n else None
            idx += seg_len
    return None


def _image_block_stats(block: dict[str, Any]) -> tuple[int, bool]:
    src = block.get("source")
    b64 = src.get("data") if isinstance(src, dict) and src.get("type") == "base64" else None
    if not isinstance(b64, str) or not b64:
        return (0, False)
    oversized = False
    try:
        dims = parse_image_dimensions_from_bytes(base64.b64decode(b64[:87384], validate=False))
        oversized = bool(dims and max(dims) > _MAX_IMAGE_DIM_SOFT)
    except Exception:
        pass
    return ((len(b64) * 3) // 4, oversized)


def evict_excess_anthropic_images(
    wire_messages: list[dict[str, Any]],
    *,
    max_images: int = _DEFAULT_MAX_IMAGES,
    soft_limit: int = _SOFT_IMAGE_LIMIT,
    max_total_bytes: int = _MAX_IMAGE_BYTES,
) -> int:
    """Evict oldest image blocks when count or byte budget is exceeded (protecting final user turn)."""
    locations: list[tuple[int, int, int, bool, list[dict[str, Any]]]] = []
    last_user_idx = -1
    for m_idx, msg in enumerate(wire_messages):
        if msg.get("role") == "user":
            last_user_idx = m_idx
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for b_idx, blk in enumerate(content):
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "image":
                locations.append((m_idx, b_idx, *_image_block_stats(blk), content))
            elif blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                tr_list = blk["content"]
                for t_idx, t_blk in enumerate(tr_list):
                    if isinstance(t_blk, dict) and t_blk.get("type") == "image":
                        locations.append((m_idx, t_idx, *_image_block_stats(t_blk), tr_list))

    total_count, total_bytes = len(locations), sum(loc[2] for loc in locations)
    effective_limit = soft_limit if any(loc[3] for loc in locations) else max_images
    if total_count <= effective_limit and total_bytes <= max_total_bytes:
        return 0

    target_count, target_bytes, evicted = max(1, int(effective_limit * 0.7)), int(max_total_bytes * 0.7), 0
    for m_idx, b_idx, nbytes, _oversized, container in locations:
        if total_count <= target_count and total_bytes <= target_bytes:
            break
        if m_idx == last_user_idx and total_count <= effective_limit and total_bytes <= max_total_bytes:
            break
        if b_idx < len(container) and isinstance(container[b_idx], dict) and container[b_idx].get("type") == "image":
            placeholder: dict[str, Any] = {"type": "text", "text": "[Earlier image omitted to stay within Anthropic image/payload limits]"}
            if "cache_control" in container[b_idx]:
                placeholder["cache_control"] = container[b_idx]["cache_control"]
            container[b_idx] = placeholder
            total_count -= 1
            total_bytes -= nbytes
            evicted += 1
    return evicted


# ── Prompt Caching Helpers ──────────────────────────────────────────────────


def _is_one_shot_anthropic_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> bool:
    if tools:
        return False
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    return roles.count("user") <= 1 and not any(r in ("assistant", "tool") for r in roles)


def _strip_cache_control_from_blocks(blocks: list[Any]) -> None:
    for blk in blocks:
        if isinstance(blk, dict):
            blk.pop("cache_control", None)
            if blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                _strip_cache_control_from_blocks(blk["content"])


def strip_anthropic_cache_control(
    system_blocks: list[dict[str, Any]] | None,
    wire_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> None:
    """Remove all ``cache_control`` keys in-place from request-local Anthropic payloads."""
    if system_blocks:
        _strip_cache_control_from_blocks(system_blocks)
    for msg in wire_messages:
        if isinstance(msg, dict):
            msg.pop("cache_control", None)
            if isinstance(msg.get("content"), list):
                _strip_cache_control_from_blocks(msg["content"])
    if tools:
        for tool in tools:
            if isinstance(tool, dict):
                tool.pop("cache_control", None)


def apply_anthropic_prompt_caching(
    system_blocks: list[dict[str, Any]],
    wire_messages: list[dict[str, Any]],
    wire_tools: list[dict[str, Any]] | None,
    *,
    cache_ttl: str = "5m",
    provider: str = "anthropic",
    static_system_prefix: str | None = None,
) -> None:
    """Apply up to 4 idempotent ``cache_control`` breakpoints on request-local payloads."""
    del provider
    strip_anthropic_cache_control(system_blocks, wire_messages, wire_tools)
    marker = {"type": "ephemeral", "ttl": "1h"} if cache_ttl == "1h" else {"type": "ephemeral"}
    remaining = _MAX_CACHE_BREAKPOINTS

    if system_blocks and remaining > 0:
        if (
            static_system_prefix
            and len(system_blocks) == 1
            and isinstance(system_blocks[0].get("text"), str)
            and system_blocks[0]["text"].startswith(static_system_prefix)
        ):
            suffix = system_blocks[0]["text"][len(static_system_prefix) :]
            if suffix.strip():
                system_blocks[:] = [
                    {"type": "text", "text": static_system_prefix, "cache_control": dict(marker)},
                    {"type": "text", "text": suffix, "cache_control": dict(marker)},
                ]
                remaining -= 2
            else:
                system_blocks[0]["cache_control"] = dict(marker)
                remaining -= 1
        else:
            system_blocks[-1]["cache_control"] = dict(marker)
            remaining -= 1

    if wire_tools and remaining > 1:
        wire_tools[-1]["cache_control"] = dict(marker)
        remaining -= 1

    if remaining > 0 and wire_messages:
        def _is_cacheable(b: Any) -> bool:
            if not isinstance(b, dict) or b.get("type") in ("thinking", "redacted_thinking"):
                return False
            return (isinstance(b.get("text"), str) and bool(b["text"].strip())) if b.get("type") == "text" else True

        eligible = [i for i, m in enumerate(wire_messages) if isinstance(m.get("content"), list) and any(_is_cacheable(b) for b in m["content"])]
        for idx in eligible[-remaining:]:
            for blk in reversed(wire_messages[idx]["content"]):
                if _is_cacheable(blk):
                    blk["cache_control"] = dict(marker)
                    break


# ── Message & Tool Wire Conversion ──────────────────────────────────────────


def _convert_image_part(part: dict[str, Any]) -> dict[str, Any] | None:
    ptype = part.get("type")
    if ptype == "image" and isinstance(part.get("source"), dict):
        return copy.deepcopy(part)
    if ptype == "image_url":
        img = part.get("image_url")
        url = img.get("url", "") if isinstance(img, dict) else str(img or "")
    elif ptype == "input_image":
        url = str(part.get("image_url") or part.get("url") or "")
    else:
        url = ""
    if not url:
        return None
    if m := _DATA_URL_RE.match(url.strip()):
        media_type = "image/jpeg" if m.group(1).strip().lower() == "image/jpg" else m.group(1).strip().lower()
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": re.sub(r"\s+", "", m.group(2))}}
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    return None


def _convert_content_to_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        text = sanitize_surrogates(content)
        return [{"type": "text", "text": text}] if text else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                if text := sanitize_surrogates(item):
                    blocks.append({"type": "text", "text": text})
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    if text := sanitize_surrogates(str(item.get("text") or "")):
                        blk: dict[str, Any] = {"type": "text", "text": text}
                        if "cache_control" in item:
                            blk["cache_control"] = copy.deepcopy(item["cache_control"])
                        blocks.append(blk)
                elif itype in ("image", "image_url", "input_image"):
                    if (converted := _convert_image_part(item)) is not None:
                        if "cache_control" in item:
                            converted["cache_control"] = copy.deepcopy(item["cache_control"])
                        blocks.append(converted)
                elif itype in ("document", "tool_use", "tool_result"):
                    blocks.append(sanitize_structure_surrogates(copy.deepcopy(item)))
        return blocks
    text = sanitize_surrogates(str(content))
    return [{"type": "text", "text": text}] if text else []


def _parse_tool_input(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return sanitize_structure_surrogates(copy.deepcopy(raw_args))
    if isinstance(raw_args, str):
        repaired, _ = repair_tool_call_arguments_with_flag(raw_args)
        try:
            parsed = json.loads(repaired)
            return sanitize_structure_surrogates(parsed) if isinstance(parsed, dict) else {"value": sanitize_structure_surrogates(parsed)}
        except (json.JSONDecodeError, ValueError, TypeError):
            return {}
    return {}


def _build_assistant_blocks(
    msg: dict[str, Any],
    *,
    route_key: str,
    tracker: RejectedThinkingTracker | None,
) -> list[dict[str, Any]]:
    """Build Anthropic content blocks for an assistant turn, replaying thinking safely."""
    canonical_list: list[dict[str, Any]] = []
    canonical_by_id: dict[str, list[dict[str, Any]]] = {}
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        entry = {
            "id": str(tc.get("id") or ""),
            "name": coerce_tool_name(fn.get("name") or tc.get("name"), fallback=""),
            "input": _parse_tool_input(fn.get("arguments") if "arguments" in fn else tc.get("arguments")),
        }
        canonical_list.append(entry)
        if entry["id"]:
            canonical_by_id.setdefault(entry["id"], []).append(entry)

    stored_blocks = msg.get("anthropic_content_blocks")
    if isinstance(stored_blocks, list) and stored_blocks:
        replay_thinking = should_replay_thinking_blocks(msg, route_key=route_key, tracker=tracker)
        stored_tool_uses = [b for b in stored_blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        positional_align = bool(canonical_list) and len(stored_tool_uses) == len(canonical_list)
        tool_use_pos, rebuilt = 0, []
        for blk in stored_blocks:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype in ("thinking", "redacted_thinking"):
                if replay_thinking:
                    rebuilt.append({k: copy.deepcopy(v) for k, v in blk.items() if not str(k).startswith("_")})
            elif btype == "text":
                text = sanitize_surrogates(str(blk.get("text") or ""))
                if text.strip():
                    clean_text: dict[str, Any] = {"type": "text", "text": text}
                    if "cache_control" in blk:
                        clean_text["cache_control"] = copy.deepcopy(blk["cache_control"])
                    rebuilt.append(clean_text)
            elif btype == "tool_use":
                tid = str(blk.get("id") or "")
                canon: dict[str, Any] | None = None
                if positional_align and tool_use_pos < len(canonical_list):
                    canon = canonical_list[tool_use_pos]
                elif queue := canonical_by_id.get(tid):
                    canon = queue.pop(0)
                tool_use_pos += 1
                rebuilt.append({
                    "type": "tool_use",
                    "id": (canon["id"] if canon and canon["id"] else tid),
                    "name": (canon["name"] if canon and canon["name"] else str(blk.get("name") or "")),
                    "input": (canon["input"] if canon else _parse_tool_input(blk.get("input"))),
                })
        if rebuilt:
            return rebuilt

    blocks = _convert_content_to_blocks(msg.get("content"))
    for entry in canonical_list:
        if entry["id"] and entry["name"]:
            blocks.append({"type": "tool_use", "id": entry["id"], "name": entry["name"], "input": entry["input"]})
    return blocks


def _build_tool_result_block(msg: dict[str, Any]) -> dict[str, Any]:
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        result_content: Any = _convert_content_to_blocks(raw_content) or ""
    else:
        result_content = "" if raw_content is None else sanitize_surrogates(str(raw_content))
    blk: dict[str, Any] = {"type": "tool_result", "tool_use_id": str(msg.get("tool_call_id") or ""), "content": result_content}
    if msg.get("is_error") is True:
        blk["is_error"] = True
    if "cache_control" in msg:
        blk["cache_control"] = copy.deepcopy(msg["cache_control"])
    return blk


def _scrub_blank_text_blocks(wire_messages: list[dict[str, Any]]) -> None:
    """Remove empty or whitespace-only text blocks and relocate any ``cache_control`` onto a valid sibling."""
    for msg in wire_messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        cleaned: list[dict[str, Any]] = []
        orphaned_cache: dict[str, Any] | None = None
        for blk in content:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text" and (not isinstance(blk.get("text"), str) or not blk["text"].strip()):
                if "cache_control" in blk:
                    orphaned_cache = blk["cache_control"]
                continue
            cleaned.append(blk)
        if orphaned_cache is not None and cleaned:
            for blk in reversed(cleaned):
                if blk.get("type") not in ("thinking", "redacted_thinking"):
                    blk.setdefault("cache_control", orphaned_cache)
                    break
        if not cleaned:
            fallback_blk: dict[str, Any] = {"type": "text", "text": "."}
            if orphaned_cache is not None:
                fallback_blk["cache_control"] = orphaned_cache
            cleaned = [fallback_blk]
        msg["content"] = cleaned


def _merge_same_role_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"].extend(turn["content"])
        else:
            merged.append({"role": turn["role"], "content": list(turn["content"])})
    return merged


def _repair_tool_pairing(wire_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce Anthropic strict tool_use / tool_result pairing across adjacent turns."""
    # Pass 1: drop orphan tool_result blocks and order tool_result before text in user turns
    repaired: list[dict[str, Any]] = []
    for msg in wire_messages:
        if msg["role"] != "user":
            repaired.append({"role": "assistant", "content": list(msg["content"])})
            continue
        prev_ids = (
            {str(b.get("id") or "") for b in repaired[-1]["content"] if isinstance(b, dict) and b.get("type") == "tool_use"}
            if repaired and repaired[-1]["role"] == "assistant"
            else set()
        )
        kept = [b for b in msg["content"] if b.get("type") != "tool_result" or str(b.get("tool_use_id") or "") in prev_ids]
        if kept:
            repaired.append({
                "role": "user",
                "content": [b for b in kept if b.get("type") == "tool_result"] + [b for b in kept if b.get("type") != "tool_result"],
            })

    # Pass 2: strip unanswered tool_use blocks (and thinking blocks on modified assistant turns)
    final: list[dict[str, Any]] = []
    for idx, msg in enumerate(repaired):
        if msg["role"] != "assistant":
            final.append(msg)
            continue
        tool_uses = [b for b in msg["content"] if b.get("type") == "tool_use"]
        if not tool_uses:
            final.append(msg)
            continue
        next_ids = (
            {str(b.get("tool_use_id") or "") for b in repaired[idx + 1]["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
            if idx + 1 < len(repaired) and repaired[idx + 1]["role"] == "user"
            else set()
        )
        if all(str(b.get("id") or "") in next_ids for b in tool_uses):
            final.append(msg)
            continue
        kept_blocks = [
            b for b in msg["content"]
            if b.get("type") not in ("thinking", "redacted_thinking")
            and (b.get("type") != "tool_use" or str(b.get("id") or "") in next_ids)
        ]
        if kept_blocks:
            final.append({"role": "assistant", "content": kept_blocks})
    return final


def convert_messages_to_anthropic(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    route_key: str = "",
    tracker: RejectedThinkingTracker | None = None,
    evict_images: bool = True,
    pad_trailing_assistant: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert canonical OpenAI-shaped messages to ``(system_blocks, anthropic_messages)``."""
    system_blocks: list[dict[str, Any]] = []
    raw_turns: list[dict[str, Any]] = []

    for msg in tool_history_for_request(messages, tools, tool_choice=tool_choice):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role in ("system", "developer"):
            system_blocks.extend(b for b in _convert_content_to_blocks(msg.get("content")) if b.get("type") == "text")
        elif role == "tool":
            raw_turns.append({"role": "user", "content": [_build_tool_result_block(msg)]})
        elif role == "assistant":
            if blocks := _build_assistant_blocks(msg, route_key=route_key, tracker=tracker):
                raw_turns.append({"role": "assistant", "content": blocks})
        elif role == "user":
            blocks = _convert_content_to_blocks(msg.get("content")) or [{"type": "text", "text": "."}]
            if "cache_control" in msg:
                blocks[-1].setdefault("cache_control", copy.deepcopy(msg["cache_control"]))
            raw_turns.append({"role": "user", "content": blocks})

    alternating = _merge_same_role_turns(_repair_tool_pairing(_merge_same_role_turns(raw_turns)))
    if not alternating or alternating[0]["role"] != "user":
        alternating.insert(0, {"role": "user", "content": [{"type": "text", "text": "."}]})
    if pad_trailing_assistant and alternating and alternating[-1]["role"] == "assistant":
        alternating.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    if evict_images:
        evict_excess_anthropic_images(alternating)
    _scrub_blank_text_blocks(alternating)
    return system_blocks, alternating


def convert_tools_to_anthropic(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI-format tool definitions to Anthropic tool schemas."""
    if not tools:
        return []
    result: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        src = tool["function"] if tool.get("type") == "function" and isinstance(tool.get("function"), dict) else tool
        name = str(src.get("name") or "")
        if not name:
            continue
        params = src.get("parameters") if src is not tool else (tool.get("input_schema") or tool.get("parameters"))
        schema = strip_nullable_unions(params) if isinstance(params, dict) else {"type": "object", "properties": {}}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        entry: dict[str, Any] = {
            "name": coerce_tool_name(name),
            "description": sanitize_surrogates(str(src.get("description") or "")),
            "input_schema": sanitize_structure_surrogates(schema),
        }
        if "cache_control" in tool:
            entry["cache_control"] = copy.deepcopy(tool["cache_control"])
        result.append(entry)
    return result


# ── SDK Client Builder ──────────────────────────────────────────────────────


def _attach_sentinel_header_strip(http_client: Any, header_name: str, sentinel: str) -> None:
    """Idempotently register an httpx request hook stripping a sentinel auth header."""
    hooks = getattr(http_client, "event_hooks", None)
    if not isinstance(hooks, dict):
        return
    req_hooks = hooks.setdefault("request", [])
    marker = f"_hermes_strip_{header_name}"
    if any(getattr(fn, marker, False) for fn in req_hooks):
        return

    def _strip(request: Any) -> None:
        if request.headers.get(header_name) == sentinel:
            del request.headers[header_name]

    setattr(_strip, marker, True)
    req_hooks.append(_strip)


def build_anthropic_client(
    *, api_key: str | None = None, auth_token: str | None = None, base_url: str | None = None,
    default_headers: dict[str, str] | None = None, default_query: dict[str, str] | None = None,
    timeout: float = 120.0, ssl_verify: bool | str = True, ca_bundle: str | None = None,
    client_cert: str | tuple[str, str] | None = None, http_client: Any = None,
    model: str = "", include_1m_beta: bool = False,
) -> tuple[Any, Any]:
    """Construct a zero-env ``anthropic.Anthropic`` client and its owned ``httpx.Client``.

    Always passes explicit ``base_url`` and explicit auth credentials (plus ``sdk.Omit()``
    or a sentinel-stripping ``httpx`` hook) so the Anthropic SDK never reads
    ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``, or ``ANTHROPIC_BASE_URL`` from ``os.environ``.
    """
    sdk = require_anthropic_sdk()
    normalized_url = normalize_anthropic_base_url(base_url)
    effective_base_url = normalized_url or ANTHROPIC_DEFAULT_BASE_URL
    using_sentinel = not auth_token and not api_key

    owned_http: Any = None
    if http_client is None:
        owned_http = build_httpx_client(
            timeout=timeout, ssl_verify=ssl_verify, ca_bundle=ca_bundle,
            client_cert=client_cert, expected_base_url=effective_base_url,
        )
        http_client = owned_http

    if using_sentinel:
        _attach_sentinel_header_strip(http_client, "x-api-key", _ANTHROPIC_GATEWAY_SENTINEL)

    headers: dict[str, Any] = {}
    if beta_val := anthropic_beta_header_for_route(base_url, model=model, include_1m_beta=include_1m_beta):
        headers["anthropic-beta"] = beta_val
    if default_headers:
        headers.update(default_headers)

    omit_sentinel = getattr(sdk, "Omit", None)
    omit_obj = omit_sentinel() if callable(omit_sentinel) else None

    client_kwargs: dict[str, Any] = {
        "base_url": effective_base_url,
        "max_retries": 0,
        "timeout": timeout,
        "http_client": http_client,
    }

    if auth_token:
        client_kwargs.update(auth_token=auth_token, api_key=None)
        if omit_obj is not None and "X-Api-Key" not in headers and "x-api-key" not in headers:
            headers["X-Api-Key"] = omit_obj
    elif api_key:
        client_kwargs.update(api_key=api_key, auth_token=None)
        if omit_obj is not None and "Authorization" not in headers and "authorization" not in headers:
            headers["Authorization"] = omit_obj
    else:
        # Sentinel satisfies anthropic>=0.125 _validate_headers without reading os.environ;
        # the httpx request hook removes x-api-key before wire dispatch.
        client_kwargs.update(api_key=_ANTHROPIC_GATEWAY_SENTINEL, auth_token=None)

    client_kwargs["default_headers"] = headers
    if default_query:
        client_kwargs["default_query"] = dict(default_query)
    return sdk.Anthropic(**client_kwargs), owned_http


# ── Response & Stream Normalization ─────────────────────────────────────────


class _UsageNormalizingStream:
    """Wrap an Anthropic raw event stream to sanitize mid-stream ``usage: null`` fields."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __iter__(self) -> _UsageNormalizingStream:
        return self

    def __next__(self) -> Any:
        event = next(self._inner)
        if getattr(event, "type", None) == "message_delta" and (usage := getattr(event, "usage", None)) is not None:
            for attr in _USAGE_FIELDS:
                if getattr(usage, attr, None) is None:
                    try:
                        setattr(usage, attr, 0)
                    except Exception:
                        pass
        return event

    def close(self) -> None:
        _close_quietly(self._inner)


def _assemble_anthropic_llm_response(
    *, content_text: str | None, reasoning_text: str | None, tool_calls: list[ToolCall],
    replay_blocks: list[dict[str, Any]], stop_reason: Any, usage: UsageInfo,
    model: str, response_id: Any, raw_response: Any = None,
) -> LLMResponse:
    if tool_calls and normalize_finish_reason(stop_reason, has_tool_calls=True) not in ("tool_calls", "stop"):
        raise InvalidProviderResponseError(f"Anthropic tool turn ended with {stop_reason}")
    provider_data: dict[str, Any] = {}
    if replay_blocks:
        provider_data["anthropic_content_blocks"] = replay_blocks
    if reasoning_text:
        provider_data["reasoning_content"] = reasoning_text
    return LLMResponse(
        content=content_text, tool_calls=tool_calls,
        finish_reason=normalize_finish_reason(stop_reason, has_tool_calls=bool(tool_calls)),
        reasoning=reasoning_text, usage=usage, model=str(model or ""),
        response_id=str(response_id) if response_id else None,
        provider_data=provider_data, raw_response=raw_response,
    )


def normalize_anthropic_response(response: Any, *, model: str = "", route_key: str = "") -> LLMResponse:
    """Normalize an Anthropic ``Message`` response object or dict into :class:`LLMResponse`."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    replay_blocks: list[dict[str, Any]] = []

    for blk in _field(response, "content") or []:
        btype = _field(blk, "type")
        if btype == "text":
            text = str(_field(blk, "text") or "")
            text_parts.append(text)
            if text:
                replay_blocks.append({"type": "text", "text": text})
        elif btype == "thinking":
            thinking = str(_field(blk, "thinking") or "")
            if thinking:
                thinking_parts.append(thinking)
            entry: dict[str, Any] = {"type": "thinking", "thinking": thinking}
            if sig := _field(blk, "signature"):
                entry["signature"] = str(sig)
            if route_key:
                entry["_route_key"] = route_key
            replay_blocks.append(entry)
        elif btype == "redacted_thinking":
            entry = {"type": "redacted_thinking", "data": str(_field(blk, "data") or "")}
            if route_key:
                entry["_route_key"] = route_key
            replay_blocks.append(entry)
        elif btype == "tool_use":
            tid, name, raw_input = str(_field(blk, "id") or ""), str(_field(blk, "name") or ""), _field(blk, "input")
            input_dict = complete_tool_arguments(raw_input, name)
            args_str = json.dumps(input_dict, ensure_ascii=False)
            tool_calls.append(ToolCall(id=tid, name=name, arguments=args_str))
            replay_blocks.append({"type": "tool_use", "id": tid, "name": name, "input": input_dict})

    return _assemble_anthropic_llm_response(
        content_text="".join(text_parts) if text_parts else None,
        reasoning_text="\n\n".join(thinking_parts) if thinking_parts else None,
        tool_calls=tool_calls,
        replay_blocks=replay_blocks,
        stop_reason=_field(response, "stop_reason"),
        usage=UsageInfo.from_anthropic(_field(response, "usage")),
        model=str(_field(response, "model") or model),
        response_id=_field(response, "id"),
        raw_response=response,
    )


def _is_stream_unsupported_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) not in (400, 404, 405, 422, 501):
        return False
    msg = str(exc).lower()
    return any(n in msg for n in ("stream is not supported", "streaming is not supported", "streaming not supported", "stream=true", "does not support stream"))


def stream_anthropic_with_callbacks(
    client: Any, request_kwargs: dict[str, Any], *, callbacks: StreamCallbacks,
    model: str = "", route_key: str = "", stale_timeout: float = 180.0,
) -> LLMResponse:
    """Execute a streaming Anthropic Messages call with event callbacks and completeness guards."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    # Buffer replay fields per block. Rebuilding a growing string for every
    # delta copies the entire prefix repeatedly on long text/thinking streams.
    blocks_by_index: dict[int, dict[str, Any]] = {}
    tool_json_parts: dict[int, list[str]] = {}
    usage_totals: dict[str, int] = dict.fromkeys(_USAGE_FIELDS, 0)
    stop_reason, response_id, response_model = None, None, model
    saw_message_stop, saw_first_delta = False, False

    def _emit_first() -> None:
        nonlocal saw_first_delta
        if not saw_first_delta:
            saw_first_delta = True
            safe_invoke(callbacks.on_first_delta)

    def _emit_stream_chunk(chunk: str, *, is_thinking: bool, idx: int | None = None) -> None:
        _emit_first()
        (thinking_parts if is_thinking else text_parts).append(chunk)
        if idx is not None and idx in blocks_by_index:
            key = "thinking" if is_thinking else "text"
            blocks_by_index[idx].setdefault(key, []).append(chunk)
        safe_invoke(callbacks.on_thinking_delta if is_thinking else callbacks.on_text_delta, chunk)

    try:
        raw_stream = client.messages.create(**{**request_kwargs, "stream": True})
    except Exception as exc:
        if _is_stream_unsupported_error(exc):
            fallback_kwargs = {k: v for k, v in request_kwargs.items() if k != "stream"}
            return normalize_anthropic_response(client.messages.create(**fallback_kwargs), model=model, route_key=route_key)
        raise

    last_event_at = time.monotonic()
    wrapped = _UsageNormalizingStream(raw_stream)
    try:
        for event in wrapped:
            now = time.monotonic()
            if stale_timeout > 0 and (now - last_event_at) > stale_timeout:
                raise StreamStallError(f"Anthropic stream stalled for {now - last_event_at:.1f}s (limit {stale_timeout:.0f}s)")
            last_event_at = now
            if callbacks.is_interrupted is not None and callbacks.is_interrupted():
                break

            etype = _field(event, "type")
            if etype == "error":
                err_obj = _field(event, "error") or {}
                err_dict = err_obj.model_dump() if hasattr(err_obj, "model_dump") else (err_obj if isinstance(err_obj, dict) else {"message": str(err_obj)})
                raise ProviderStreamError(status_code=None, body={"error": err_dict}, raw_text=json.dumps({"error": err_dict}, default=str))

            if etype == "message_start":
                if (msg_obj := _field(event, "message")) is not None:
                    response_id = _field(msg_obj, "id") or response_id
                    response_model = str(_field(msg_obj, "model") or response_model)
                    if (u := _field(msg_obj, "usage")) is not None:
                        u_norm = UsageInfo.from_anthropic(u)
                        usage_totals.update(
                            cache_read_input_tokens=u_norm.cached_tokens,
                            cache_creation_input_tokens=u_norm.cache_creation_tokens,
                            input_tokens=max(0, u_norm.prompt_tokens - u_norm.cached_tokens - u_norm.cache_creation_tokens),
                            output_tokens=u_norm.completion_tokens,
                        )
            elif etype == "content_block_start":
                idx, cb = int(_field(event, "index", 0) or 0), _field(event, "content_block")
                cb_type = _field(cb, "type")
                if cb_type == "text":
                    initial = str(_field(cb, "text") or "")
                    blocks_by_index[idx] = {"type": "text", "text": [initial]}
                    if initial:
                        _emit_stream_chunk(initial, is_thinking=False)
                elif cb_type == "thinking":
                    initial = str(_field(cb, "thinking") or "")
                    blk: dict[str, Any] = {"type": "thinking", "thinking": [initial]}
                    if sig := _field(cb, "signature"):
                        blk["signature"] = [str(sig)]
                    if route_key:
                        blk["_route_key"] = route_key
                    blocks_by_index[idx] = blk
                    if initial:
                        _emit_stream_chunk(initial, is_thinking=True)
                elif cb_type == "redacted_thinking":
                    blk = {"type": "redacted_thinking", "data": str(_field(cb, "data") or "")}
                    if route_key:
                        blk["_route_key"] = route_key
                    blocks_by_index[idx] = blk
                elif cb_type == "tool_use":
                    tid, tname = str(_field(cb, "id") or ""), str(_field(cb, "name") or "")
                    blocks_by_index[idx] = {"type": "tool_use", "id": tid, "name": tname, "input": _field(cb, "input", {})}
                    tool_json_parts[idx] = []
                    if tname:
                        _emit_first()
                        safe_invoke(callbacks.on_tool_call_start, tname)
            elif etype == "content_block_delta":
                idx, delta = int(_field(event, "index", 0) or 0), _field(event, "delta")
                dtype = _field(delta, "type")
                if dtype == "text_delta" and (chunk := str(_field(delta, "text") or "")):
                    _emit_stream_chunk(chunk, is_thinking=False, idx=idx)
                elif dtype == "thinking_delta" and (chunk := str(_field(delta, "thinking") or "")):
                    _emit_stream_chunk(chunk, is_thinking=True, idx=idx)
                elif dtype == "signature_delta" and (sig_chunk := str(_field(delta, "signature") or "")) and idx in blocks_by_index:
                    blocks_by_index[idx].setdefault("signature", []).append(sig_chunk)
                elif dtype == "input_json_delta" and (pj := str(_field(delta, "partial_json") or "")):
                    tool_json_parts.setdefault(idx, []).append(pj)
            elif etype == "message_delta":
                if sr := _field(_field(event, "delta"), "stop_reason"):
                    stop_reason = str(sr)
                if (u := _field(event, "usage")) is not None:
                    for key in _USAGE_FIELDS:
                        if isinstance(val := _field(u, key), int) and val > 0:
                            usage_totals[key] = val
            elif etype == "message_stop":
                saw_message_stop = True
    finally:
        wrapped.close()

    was_interrupted = bool(callbacks.is_interrupted and callbacks.is_interrupted())
    if not saw_message_stop and not was_interrupted:
        raise EmptyStreamError("Anthropic stream closed prematurely without a message_stop event")

    tool_calls: list[ToolCall] = []
    replay_blocks: list[dict[str, Any]] = []
    for idx in sorted(blocks_by_index):
        blk = blocks_by_index[idx]
        for key in ("text", "thinking", "signature"):
            if key in blk:
                blk[key] = "".join(blk[key])
        if blk.get("type") == "tool_use":
            if was_interrupted:
                continue
            raw_args = "".join(tool_json_parts.get(idx, [])) or blk["input"]
            blk["input"] = complete_tool_arguments(raw_args, blk["name"])
            tool_calls.append(ToolCall(id=blk["id"], name=blk["name"], arguments=json.dumps(blk["input"], ensure_ascii=False)))
            replay_blocks.append(blk)
        elif blk.get("type") != "text" or blk.get("text"):
            replay_blocks.append(blk)

    return _assemble_anthropic_llm_response(
        content_text="".join(text_parts) if text_parts else None,
        reasoning_text="".join(thinking_parts) if thinking_parts else None,
        tool_calls=tool_calls, replay_blocks=replay_blocks, stop_reason=stop_reason,
        usage=UsageInfo.from_anthropic(usage_totals), model=response_model, response_id=response_id,
    )


# ── Unified AnthropicClient ─────────────────────────────────────────────────


class AnthropicClient(LLMClient):
    """Enterprise Anthropic Messages API client implementing :class:`LLMClient`."""

    def __init__(
        self, *, model: str, api_key: str | None = None, auth_token: str | None = None,
        base_url: str | None = None, provider_name: str = "anthropic",
        default_headers: dict[str, str] | None = None, default_query: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None, request_timeout: float = 120.0,
        stream_stale_timeout: float = 180.0, reasoning_effort: str | None = None,
        service_tier: str | None = None, prompt_caching: bool = True,
        max_output_tokens: int | None = None, temperature: float | None = None,
        ssl_verify: bool | str = True, ca_bundle: str | None = None,
        client_cert: str | tuple[str, str] | None = None, sdk_client: Any = None,
        http_client: Any = None, include_1m_beta: bool = False,
        thinking_tracker: RejectedThinkingTracker | None = None,
    ) -> None:
        self._model, self._api_key, self._auth_token = model, api_key, auth_token
        self._base_url, self._provider_name = base_url, provider_name
        self._default_headers = dict(default_headers or {})
        self._default_query = dict(default_query or {})
        self._extra_body = dict(extra_body or {})
        self._request_timeout, self._stream_stale_timeout = float(request_timeout), float(stream_stale_timeout)
        self._reasoning_effort, self._service_tier = reasoning_effort, service_tier
        self._prompt_caching, self._max_output_tokens, self._temperature = bool(prompt_caching), max_output_tokens, temperature
        self._ssl_verify, self._ca_bundle, self._client_cert = ssl_verify, ca_bundle, client_cert
        self._include_1m_beta = include_1m_beta
        self._thinking_tracker = thinking_tracker or RejectedThinkingTracker()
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
        return "anthropic"

    @property
    def thinking_tracker(self) -> RejectedThinkingTracker:
        return self._thinking_tracker

    def _get_sdk_client(self) -> Any:
        with self._lock:
            if self._sdk_client is not None:
                return self._sdk_client
            client, owned_http = build_anthropic_client(
                api_key=self._api_key, auth_token=self._auth_token, base_url=self._base_url,
                default_headers=self._default_headers, default_query=self._default_query or None,
                timeout=self._request_timeout, ssl_verify=self._ssl_verify, ca_bundle=self._ca_bundle,
                client_cert=self._client_cert, http_client=self._provided_http_client,
                model=self._model, include_1m_beta=self._include_1m_beta,
            )
            self._sdk_client, self._owned_http_client = client, owned_http
            return client

    def build_request_kwargs(
        self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None, model: str | None = None,
        max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
        stop: list[str] | None = None, reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None, service_tier: str | None = None,
        prompt_cache: bool = True, cache_ttl: str = "5m", static_system_prefix: str | None = None,
        extra_headers: dict[str, str] | None = None, extra_body: dict[str, Any] | None = None,
        timeout: float | None = None, disable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Build the request dictionary for ``client.messages.create(**kwargs)``."""
        target_model = model or self._model
        route_key = thinking_replay_route_key(self._base_url, target_model, self._provider_name)
        resolved_max = max_tokens or self._max_output_tokens or get_model_max_output_tokens(target_model) or 16384
        merged_reasoning = (
            None if disable_thinking
            else normalize_reasoning_config(reasoning, reasoning_effort if reasoning_effort is not None else self._reasoning_effort)
        )
        thinking_param, output_config, strip_sampling, adjusted_max = resolve_anthropic_thinking(
            target_model, merged_reasoning, resolved_max, base_url=self._base_url,
        )

        pad_trailing = bool(thinking_param is not None or is_anthropic_adaptive_model(target_model, base_url=self._base_url))
        system_blocks, wire_messages = convert_messages_to_anthropic(
            messages, tools=tools, tool_choice=tool_choice,
            route_key=route_key, tracker=self._thinking_tracker, pad_trailing_assistant=pad_trailing,
        )
        wire_tools = [] if tool_choice == "none" else convert_tools_to_anthropic(tools)

        if self._prompt_caching and prompt_cache and not _is_one_shot_anthropic_request(messages, tools):
            apply_anthropic_prompt_caching(
                system_blocks, wire_messages, wire_tools or None,
                cache_ttl=cache_ttl, provider=self._provider_name, static_system_prefix=static_system_prefix,
            )

        kwargs: dict[str, Any] = {"model": target_model, "messages": wire_messages, "max_tokens": adjusted_max}
        if system_blocks:
            kwargs["system"] = system_blocks
        if wire_tools:
            kwargs["tools"] = wire_tools
            if tool_choice in ("auto", "none"):
                kwargs["tool_choice"] = {"type": tool_choice}
            elif tool_choice == "required":
                kwargs["tool_choice"] = {"type": "any"}
            elif isinstance(tool_choice, dict):
                fn = tool_choice.get("function")
                chosen = fn.get("name") if isinstance(fn, dict) else tool_choice.get("name")
                kwargs["tool_choice"] = {"type": "tool", "name": coerce_tool_name(chosen)} if chosen else dict(tool_choice)

        if thinking_param is not None:
            kwargs["thinking"] = thinking_param
        if output_config is not None:
            kwargs["output_config"] = output_config

        thinking_type = thinking_param.get("type") if isinstance(thinking_param, dict) else None
        if thinking_type == "enabled":
            kwargs["temperature"] = 1
        elif thinking_type != "adaptive" and not strip_sampling:
            if (eff_temp := (temperature if temperature is not None else self._temperature)) is not None:
                kwargs["temperature"] = eff_temp
            if top_p is not None:
                kwargs["top_p"] = top_p

        if stop:
            kwargs["stop_sequences"] = list(stop)
        if eff_tier := (service_tier or self._service_tier):
            kwargs["service_tier"] = eff_tier
        if extra_headers:
            kwargs["extra_headers"] = dict(extra_headers)

        merged_extra_body = {**self._extra_body, **(extra_body or {})}
        if thinking_type in ("enabled", "adaptive") or strip_sampling:
            for key in ("temperature", "top_p", "top_k"):
                merged_extra_body.pop(key, None)
        if merged_extra_body:
            kwargs["extra_body"] = merged_extra_body
        if timeout is not None:
            kwargs["timeout"] = float(timeout)
        return kwargs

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
        del session_id  # Anthropic Messages API caches by prefix markers, not session_id
        target_model = model or self._model
        aliases = tool_name_aliases(tools)
        route_key = thinking_replay_route_key(self._base_url, target_model, self._provider_name)
        resolved_cb = resolve_callbacks(
            callbacks, on_text_delta=on_text_delta, on_thinking_delta=on_thinking_delta,
            on_tool_call_start=on_tool_call_start, on_first_delta=on_first_delta, is_interrupted=is_interrupted,
            tool_aliases=aliases,
        )
        client = self._get_sdk_client()
        req_opts = dict(
            tools=tools, tool_choice=tool_choice, model=target_model, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, stop=stop, reasoning=reasoning,
            reasoning_effort=reasoning_effort, service_tier=service_tier, prompt_cache=prompt_cache,
            cache_ttl=cache_ttl, static_system_prefix=static_system_prefix,
            extra_headers=extra_headers, extra_body=extra_body, timeout=timeout,
        )

        def _execute(*, disable_thinking: bool = False) -> LLMResponse:
            kwargs = self.build_request_kwargs(messages, disable_thinking=disable_thinking, **req_opts)
            if stream:
                eff_effort = None if disable_thinking else (
                    reasoning_effort or (
                        reasoning.get("effort") if isinstance(reasoning, dict)
                        else (reasoning if isinstance(reasoning, str) else self._reasoning_effort)
                    )
                )
                eff_stale = resolve_stream_stale_timeout(
                    target_model, stream_stale_timeout if stream_stale_timeout is not None else self._stream_stale_timeout,
                    reasoning_effort=eff_effort,
                )
                return stream_anthropic_with_callbacks(
                    client, kwargs, callbacks=resolved_cb, model=target_model, route_key=route_key, stale_timeout=eff_stale,
                )
            return normalize_anthropic_response(client.messages.create(**kwargs), model=target_model, route_key=route_key)

        try:
            return restore_tool_names(_execute(), aliases)
        except Exception as exc:
            err_msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "invalid `signature` in `thinking`" in err_msg
                or ("thinking" in err_msg and "signature" in err_msg)
                or "thinking blocks cannot be modified" in err_msg
            ):
                if self._thinking_tracker.mark_messages_rejected(route_key, messages) > 0:
                    logger.info("Anthropic rejected replayed thinking signature on route %s; retrying with thinking disabled", route_key)
                    return restore_tool_names(_execute(disable_thinking=True), aliases)
            raise

    def close(self) -> None:
        with self._lock:
            sdk_client, owned_http = self._sdk_client, self._owned_http_client
            self._sdk_client = self._owned_http_client = None
        _close_quietly(sdk_client)
        _close_quietly(owned_http)


__all__ = [
    "ANTHROPIC_BETA_CONTEXT_1M", "ANTHROPIC_BETA_FINE_GRAINED_TOOLS", "ANTHROPIC_BETA_HEADER",
    "ANTHROPIC_BETA_INTERLEAVED_THINKING", "ANTHROPIC_DEFAULT_BASE_URL", "ANTHROPIC_OFFICIAL_HOST",
    "AnthropicClient", "RejectedThinkingTracker", "anthropic_beta_header_for_route",
    "apply_anthropic_prompt_caching", "build_anthropic_client", "convert_messages_to_anthropic",
    "convert_tools_to_anthropic", "evict_excess_anthropic_images", "is_anthropic_adaptive_model",
    "is_anthropic_haiku_no_thinking", "is_anthropic_official_base_url", "is_anthropic_opus_47_or_newer",
    "normalize_anthropic_base_url", "normalize_anthropic_response", "parse_image_dimensions_from_bytes",
    "require_anthropic_sdk", "resolve_anthropic_thinking", "should_replay_thinking_blocks",
    "stream_anthropic_with_callbacks", "strip_anthropic_cache_control", "thinking_replay_route_key",
]
