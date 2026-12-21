"""Normalized enterprise LLM protocol contract and shared pure helpers.

Every provider adapter in ``hermes_core.providers`` implements :class:`LLMClient`
and returns :class:`LLMResponse`, so ``hermes_core.agent`` interacts with one
clean protocol-agnostic contract regardless of ``ApiMode``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

from hermes_core._accel import NATIVE as _NATIVE

logger = logging.getLogger(__name__)


# ── Exceptions ──────────────────────────────────────────────────────────────


class LLMError(Exception):
    """Base exception for provider-layer protocol failures."""


class EmptyStreamError(LLMError):
    """Raised when a provider closes a stream without yielding a complete response."""


class RedirectRefusedError(LLMError):
    """Raised when an endpoint attempts a cross-origin redirect that could leak credentials."""


class InvalidProviderResponseError(LLMError):
    """Raised on an HTTP 200 response whose payload carries no usable assistant output."""

    def __init__(self, message: str, *, provider_error: Any = None) -> None:
        super().__init__(message)
        self.provider_error = provider_error


class ProviderStreamError(LLMError):
    """Raised when a provider encodes an API error inside a streaming payload."""

    def __init__(
        self,
        *,
        status_code: int | None,
        body: dict[str, Any],
        raw_text: str,
        headers: Any = None,
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.raw_text = raw_text
        self.headers = headers or {}
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        error_obj = self.body.get("error", {}) if isinstance(self.body, dict) else {}
        if not isinstance(error_obj, dict):
            error_obj = {}
        parts = ["Provider stream returned an error event"]
        if self.status_code:
            parts.append(f"HTTP {self.status_code}")
        if error_obj.get("code"):
            parts.append(str(error_obj["code"]))
        text = " - ".join(parts)
        if error_obj.get("message"):
            text += f": {error_obj['message']}"
        return text


class StreamStallError(TimeoutError, LLMError):
    """Raised when a stream stops producing events past its liveness threshold."""


# ── Normalized Contract Types ───────────────────────────────────────────────


def _coerce_nonneg_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, str):
        try:
            return max(int(value), 0)
        except ValueError:
            return 0
    return 0


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    val = getattr(obj, name, None)
    if val is None:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            val = extra.get(name)
    return default if val is None else val


@dataclass(slots=True)
class ToolCall:
    """A normalized tool call emitted by any LLM provider."""

    id: str
    name: str
    arguments: str = "{}"
    provider_data: dict[str, Any] | None = field(default=None, repr=False)
    args_repaired: bool = False

    def parse_arguments(self) -> dict[str, Any]:
        """Parse ``arguments`` JSON into a dict, returning ``{}`` on malformed/non-dict JSON."""
        if not self.arguments:
            return {}
        try:
            parsed = json.loads(self.arguments)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize to OpenAI chat-history tool_call dict, preserving replay metadata."""
        tc: dict[str, Any] = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments if isinstance(self.arguments, str) else json.dumps(self.arguments),
            },
        }
        if isinstance(self.provider_data, dict):
            for key in ("call_id", "response_item_id", "_codex_output_index", "extra_content"):
                if key in self.provider_data and self.provider_data[key] is not None:
                    tc[key] = self.provider_data[key]
            if self.provider_data.get("thought_signature") is not None:
                tc["function"]["thought_signature"] = self.provider_data["thought_signature"]
        return tc


@dataclass(frozen=True, slots=True)
class UsageInfo:
    """Normalized token usage accounting across all LLM wire protocols.

    ``prompt_tokens`` is always the TOTAL input token count including cached read
    and cache creation tokens (matching OpenAI Chat/Responses convention and
    normalizing Anthropic where ``input_tokens`` excludes cache tokens).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0

    @classmethod
    def from_openai(cls, usage: Any) -> UsageInfo:
        """Normalize an OpenAI Chat Completions usage object or dict."""
        if usage is None:
            return cls()
        prompt = _coerce_nonneg_int(_read_attr_or_key(usage, "prompt_tokens"))
        completion = _coerce_nonneg_int(_read_attr_or_key(usage, "completion_tokens"))
        total = _coerce_nonneg_int(_read_attr_or_key(usage, "total_tokens")) or (prompt + completion)

        prompt_details = _read_attr_or_key(usage, "prompt_tokens_details")
        cached = _coerce_nonneg_int(_read_attr_or_key(prompt_details, "cached_tokens"))
        cache_creation = _coerce_nonneg_int(_read_attr_or_key(prompt_details, "cache_write_tokens"))
        if cached == 0:
            cached = _coerce_nonneg_int(
                _read_attr_or_key(usage, "prompt_cache_hit_tokens")
                or _read_attr_or_key(usage, "cache_read_input_tokens")
            )
        if cache_creation == 0:
            cache_creation = _coerce_nonneg_int(_read_attr_or_key(usage, "cache_creation_input_tokens"))

        completion_details = _read_attr_or_key(usage, "completion_tokens_details")
        reasoning = _coerce_nonneg_int(_read_attr_or_key(completion_details, "reasoning_tokens"))
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cached_tokens=cached,
            cache_creation_tokens=cache_creation,
            reasoning_tokens=reasoning,
        )

    @classmethod
    def from_responses(cls, usage: Any) -> UsageInfo:
        """Normalize an OpenAI Responses API usage object or dict."""
        if usage is None:
            return cls()
        prompt = _coerce_nonneg_int(
            _read_attr_or_key(usage, "input_tokens") or _read_attr_or_key(usage, "prompt_tokens")
        )
        completion = _coerce_nonneg_int(
            _read_attr_or_key(usage, "output_tokens") or _read_attr_or_key(usage, "completion_tokens")
        )
        total = _coerce_nonneg_int(_read_attr_or_key(usage, "total_tokens")) or (prompt + completion)

        input_details = _read_attr_or_key(usage, "input_tokens_details")
        cached = _coerce_nonneg_int(_read_attr_or_key(input_details, "cached_tokens"))
        cache_creation = _coerce_nonneg_int(_read_attr_or_key(input_details, "cache_write_tokens"))

        output_details = _read_attr_or_key(usage, "output_tokens_details")
        reasoning = _coerce_nonneg_int(_read_attr_or_key(output_details, "reasoning_tokens"))
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cached_tokens=cached,
            cache_creation_tokens=cache_creation,
            reasoning_tokens=reasoning,
        )

    @classmethod
    def from_anthropic(cls, usage: Any) -> UsageInfo:
        """Normalize an Anthropic Messages API usage object or dict.

        Anthropic ``input_tokens`` excludes cache read and cache creation tokens,
        so they are summed into ``prompt_tokens``.
        """
        if usage is None:
            return cls()
        uncached_input = _coerce_nonneg_int(_read_attr_or_key(usage, "input_tokens"))
        cache_read = _coerce_nonneg_int(_read_attr_or_key(usage, "cache_read_input_tokens"))
        cache_write = _coerce_nonneg_int(_read_attr_or_key(usage, "cache_creation_input_tokens"))
        output = _coerce_nonneg_int(_read_attr_or_key(usage, "output_tokens"))
        prompt = uncached_input + cache_read + cache_write
        return cls(
            prompt_tokens=prompt,
            completion_tokens=output,
            total_tokens=prompt + output,
            cached_tokens=cache_read,
            cache_creation_tokens=cache_write,
            reasoning_tokens=0,
        )

    @classmethod
    def from_google_genai(cls, usage: Any) -> UsageInfo:
        """Normalize a ``google.genai`` ``usage_metadata`` object or dict."""
        if usage is None:
            return cls()
        prompt = _coerce_nonneg_int(
            _read_attr_or_key(usage, "prompt_token_count")
            or _read_attr_or_key(usage, "input_token_count")
        )
        completion = _coerce_nonneg_int(
            _read_attr_or_key(usage, "candidates_token_count")
            or _read_attr_or_key(usage, "output_token_count")
        )
        cached = _coerce_nonneg_int(_read_attr_or_key(usage, "cached_content_token_count"))
        reasoning = _coerce_nonneg_int(_read_attr_or_key(usage, "thoughts_token_count"))
        total = _coerce_nonneg_int(_read_attr_or_key(usage, "total_token_count")) or (
            prompt + completion + reasoning
        )
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cached_tokens=cached,
            cache_creation_tokens=0,
            reasoning_tokens=reasoning,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass(slots=True)
class LLMResponse:
    """Normalized LLM completion response returned by every :class:`LLMClient`."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    reasoning: str | None = None
    usage: UsageInfo = field(default_factory=UsageInfo)
    model: str = ""
    response_id: str | None = None
    provider_data: dict[str, Any] = field(default_factory=dict, repr=False)
    raw_response: Any = field(default=None, repr=False)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def reasoning_details(self) -> list[dict[str, Any]] | None:
        val = self.provider_data.get("reasoning_details")
        return val if isinstance(val, list) else None

    @property
    def anthropic_content_blocks(self) -> list[dict[str, Any]] | None:
        val = self.provider_data.get("anthropic_content_blocks")
        return val if isinstance(val, list) else None

    @property
    def google_content_parts(self) -> list[dict[str, Any]] | None:
        val = self.provider_data.get("google_content_parts")
        return val if isinstance(val, list) else None

    @property
    def codex_reasoning_items(self) -> list[dict[str, Any]] | None:
        val = self.provider_data.get("codex_reasoning_items")
        return val if isinstance(val, list) else None

    @property
    def codex_message_items(self) -> list[dict[str, Any]] | None:
        val = self.provider_data.get("codex_message_items")
        return val if isinstance(val, list) else None

    def to_assistant_message(self) -> dict[str, Any]:
        """Materialize a canonical OpenAI-shaped assistant history dict with replay sidecars."""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content,
        }
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        reasoning_content = self.provider_data.get("reasoning_content")
        if isinstance(reasoning_content, str) and reasoning_content:
            msg["reasoning_content"] = reasoning_content
        elif isinstance(self.reasoning, str) and self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if isinstance(self.reasoning, str) and self.reasoning:
            msg["reasoning"] = self.reasoning
        for key in (
            "reasoning_details",
            "anthropic_content_blocks",
            "google_content_parts",
            "codex_reasoning_items",
            "codex_message_items",
            "extra_content",
        ):
            val = self.provider_data.get(key)
            if val is not None:
                msg[key] = val
        return msg


@dataclass(frozen=True, slots=True)
class StreamCallbacks:
    """Optional streaming callbacks invoked during an :meth:`LLMClient.complete` call."""

    on_text_delta: Callable[[str], None] | None = None
    on_thinking_delta: Callable[[str], None] | None = None
    on_tool_call_start: Callable[[str], None] | None = None
    on_first_delta: Callable[[], None] | None = None
    is_interrupted: Callable[[], bool] | None = None


def resolve_callbacks(
    callbacks: StreamCallbacks | None = None,
    *,
    on_text_delta: Callable[[str], None] | None = None,
    on_thinking_delta: Callable[[str], None] | None = None,
    on_tool_call_start: Callable[[str], None] | None = None,
    on_first_delta: Callable[[], None] | None = None,
    is_interrupted: Callable[[], bool] | None = None,
    tool_aliases: dict[str, str] | None = None,
) -> StreamCallbacks:
    """Merge an optional :class:`StreamCallbacks` container with direct callback kwargs."""
    base = callbacks or StreamCallbacks()
    on_start = on_tool_call_start if on_tool_call_start is not None else base.on_tool_call_start
    return StreamCallbacks(
        on_text_delta=on_text_delta if on_text_delta is not None else base.on_text_delta,
        on_thinking_delta=on_thinking_delta if on_thinking_delta is not None else base.on_thinking_delta,
        on_tool_call_start=(
            (lambda name: on_start(tool_aliases.get(name, name))) if tool_aliases and on_start else on_start
        ),
        on_first_delta=on_first_delta if on_first_delta is not None else base.on_first_delta,
        is_interrupted=is_interrupted if is_interrupted is not None else base.is_interrupted,
    )


def safe_invoke(fn: Callable[..., Any] | None, *args: Any) -> None:
    """Best-effort callback invocation so display hooks never tear down a stream."""
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        logger.debug("Stream callback raised", exc_info=True)


class LLMClient(ABC):
    """Unified interface for all enterprise LLM provider adapters."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g. ``openai``, ``anthropic``, ``google_genai``)."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Default configured model identifier."""

    @property
    @abstractmethod
    def api_mode(self) -> str:
        """Wire protocol mode string matching :class:`hermes_core.config.ApiMode` values
        (``chat_completions``, ``responses``, ``anthropic``, ``google_genai``)."""

    @abstractmethod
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
        """Execute a single model turn (streaming or non-streaming) and return a normalized :class:`LLMResponse`."""

    async def acomplete(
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
        """Async counterpart to :meth:`complete`.

        Subclasses supporting native async HTTP/SDK clients may override this
        method to avoid thread-pool hops; the default bridges :meth:`complete`
        via ``asyncio.to_thread`` so all synchronous clients work transparently.
        """
        return await self._acomplete_request(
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
            service_tier=service_tier,
            stream=stream,
            on_text_delta=on_text_delta,
            on_thinking_delta=on_thinking_delta,
            on_tool_call_start=on_tool_call_start,
            on_first_delta=on_first_delta,
            is_interrupted=is_interrupted,
            callbacks=callbacks,
            prompt_cache=prompt_cache,
            cache_ttl=cache_ttl,
            static_system_prefix=static_system_prefix,
            session_id=session_id,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout,
            stream_stale_timeout=stream_stale_timeout,
        )

    async def _acomplete_request(self, messages: list[dict[str, Any]], **options: Any) -> LLMResponse:
        from hermes_core.runtime.execution import run_blocking

        return await run_blocking("model", self.complete, messages, **options)

    def close(self) -> None:
        """Release underlying HTTP or SDK client resources."""

    async def aclose(self) -> None:
        """Async counterpart to :meth:`close`."""
        self.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ── Shared Pure URL, Wire, and Schema Utilities ─────────────────────────────


def base_url_hostname(url: str | None) -> str:
    """Extract the normalized lowercased hostname from ``url`` (``""`` if invalid/empty)."""
    text = str(url or "").strip()
    if not text:
        return ""
    candidate = text if "://" in text else f"https://{text}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return ""
    return (parsed.hostname or "").lower().rstrip(".")


def request_origin(url: Any) -> tuple[str, str, int | None]:
    """``(scheme, host, port)`` matching httpx origin comparison (accepts httpx.URL or str)."""
    if isinstance(url, str):
        parsed = urlparse(url if "://" in url else f"https://{url}")
        scheme = (parsed.scheme or "https").lower()
        host = (parsed.hostname or "").lower()
        port = parsed.port
    else:
        scheme = str(url.scheme).lower()
        host = str(url.host).lower()
        port = url.port
    if port is None:
        port = {"http": 80, "https": 443}.get(scheme)
    return scheme, host, port


def make_same_origin_redirect_hook(
    expected_base_url: str | Callable[[str, Any], Exception] | None = None,
    *,
    error_factory: Callable[[str, Any], Exception] | None = None,
) -> Callable[[Any], None]:
    """Return an ``httpx`` request event hook that refuses cross-origin redirects.

    A 307/308 redirect replays the body and non-Authorization headers (including
    ``x-api-key`` and caller ``extra_headers``) to the redirect target. Refusing
    cross-origin hops prevents credential exfiltration.
    """
    if callable(expected_base_url) and error_factory is None:
        error_factory = expected_base_url
        expected_base_url = None

    expected_origin = (
        request_origin(expected_base_url)
        if isinstance(expected_base_url, str) and expected_base_url.strip()
        else None
    )

    def _same_origin_only(request: Any) -> None:
        first = request.extensions.setdefault("hermes_redirect_start", request)
        start = expected_origin if expected_origin is not None else request_origin(first.url)
        origin = request_origin(request.url)
        if start != origin:
            msg = (
                f"Refused a redirect from {start[0]}://{start[1]}:{start[2]} "
                f"to a different origin ({origin[0]}://{origin[1]}:{origin[2]})"
            )
            if error_factory is not None:
                raise error_factory(msg, first)
            raise RedirectRefusedError(msg)

    return _same_origin_only


_FINISH_REASON_ALIASES: dict[str, str] = {
    "max_tokens": "length",
    "max_output_tokens": "length",
    "end": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "function_call": "tool_calls",
    "refusal": "content_filter",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
    "model_context_window_exceeded": "length",
}


def normalize_finish_reason(raw: Any, *, has_tool_calls: bool = False) -> str:
    """Normalize provider stop/finish reasons to the OpenAI contract vocabulary."""
    if raw is None:
        return "tool_calls" if has_tool_calls else "stop"
    if isinstance(raw, int):
        raw = str(raw)
    if not isinstance(raw, str) or not raw.strip():
        return "tool_calls" if has_tool_calls else "stop"
    lowered = raw.strip().lower()
    return _FINISH_REASON_ALIASES.get(lowered, lowered)


def deterministic_call_id(fn_name: str, arguments: str, index: int = 0) -> str:
    """Deterministic tool-call ID fallback when a provider omits one (cache-stable)."""
    seed = f"{fn_name}:{arguments}:{index}"
    return f"call_{hashlib.sha256(seed.encode('utf-8', errors='replace')).hexdigest()[:12]}"


_VALID_TOOL_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def coerce_tool_name(name: Any, fallback: str = "invalid_tool_call") -> str:
    """Coerce a replayed tool name to ``^[A-Za-z0-9_-]{1,64}$`` deterministically."""
    if not isinstance(name, str):
        return fallback
    if _VALID_TOOL_NAME_RE.fullmatch(name):
        return name
    coerced = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]", "_", name.strip())).strip("_")
    if not name.strip():
        return fallback
    # Preserve valid names verbatim. Distinct names such as "docs.search" and
    # "docs_search" must never identify the same handler on the wire.
    suffix = hashlib.sha256(name.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{(coerced or 'tool')[:51]}_{suffix}"


def tool_name_aliases(tools: list[dict[str, Any]] | None) -> dict[str, str]:
    """Build an inverse name map for one request, rejecting even explicit alias collisions."""
    originals: dict[str, str] = {}
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        definition = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = definition.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        wire = coerce_tool_name(name)
        if originals.setdefault(wire, name) != name:
            raise ValueError(f"Invalid function schema: conflicting tool names for {wire!r}")
    return {wire: name for wire, name in originals.items() if wire != name}


def restore_tool_names(response: LLMResponse, aliases: dict[str, str]) -> LLMResponse:
    """Resolve provider aliases back to registry names before the agent dispatches calls."""
    for call in response.tool_calls:
        call.name = aliases.get(call.name, call.name)
    return response


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _clean_chat_batch(messages: Any) -> list[dict[str, str]] | None:
    """Detach plain UTF-8 text rows. Richer requests use their normal transformations."""
    if _NATIVE is not None and type(messages) is list and len(messages) >= 8:
        batch = getattr(_NATIVE, "clean_chat_batch", None)
        if batch is not None:
            return batch(messages)
    return None


def sanitize_surrogates(text: str) -> str:
    """Replace lone UTF-16 surrogate code points with U+FFFD (safe for JSON/UTF-8)."""
    if not isinstance(text, str) or text.isascii():
        return text
    # Strict UTF-8 encoding checks valid non-ASCII text in native code. Keep
    # the exact per-code-point replacement below for malformed input.
    if type(text) is str and 64 <= len(text) <= 1_048_576:
        try:
            text.encode("utf-8")
            return text
        except UnicodeEncodeError:
            pass
    return _SURROGATE_RE.sub("\ufffd", text)


def sanitize_structure_surrogates(value: Any) -> Any:
    """Recursively replace lone surrogates in strings inside nested dicts/lists, returning a safe copy when changed."""
    if isinstance(value, str):
        return sanitize_surrogates(value)
    if isinstance(value, list):
        changed = False
        out_list: list[Any] = []
        for item in value:
            fixed = sanitize_structure_surrogates(item)
            if fixed is not item:
                changed = True
            out_list.append(fixed)
        return out_list if changed else value
    if isinstance(value, dict):
        changed = False
        out_dict: dict[Any, Any] = {}
        for k, v in value.items():
            fk = sanitize_surrogates(k) if isinstance(k, str) else k
            fv = sanitize_structure_surrogates(v)
            if fk is not k or fv is not v:
                changed = True
            out_dict[fk] = fv
        return out_dict if changed else value
    return value


_JSON_CLOSERS: dict[str, str] = {"{": "}", "[": "]"}


def _loads_ok(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError, ValueError):
        return False


def _rebalance_json_closers(raw: str) -> str | None:
    """Close unclosed JSON braces/brackets in stack order, ignoring delimiters inside strings."""
    out: list[str] = []
    stack: list[str] = []
    in_string = False
    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        if in_string:
            if ch == "\\":
                out.append(raw[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in _JSON_CLOSERS:
            stack.append(ch)
        elif ch in "}]" and ch in (_JSON_CLOSERS[o] for o in stack):
            while _JSON_CLOSERS[stack[-1]] != ch:
                out.append(_JSON_CLOSERS[stack.pop()])
            stack.pop()
        out.append(ch)
        i += 1
    if in_string:
        # Close truncated string literal before closing open braces/brackets
        if out and out[-1] == "\\":
            out.pop()
        out.append('"')
    return "".join(out) + "".join(_JSON_CLOSERS[ch] for ch in reversed(stack))


def _escape_invalid_chars_in_json_strings(raw: str) -> str:
    """Escape literal control characters (0x00-0x1F) inside JSON string values."""
    out: list[str] = []
    in_string = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if in_string and ch == "\\" and i + 1 < len(raw):
            out.append(raw[i : i + 2])
            i += 2
            continue
        if ch == '"':
            in_string = not in_string
        out.append(f"\\u{ord(ch):04x}" if in_string and ord(ch) < 0x20 else ch)
        i += 1
    return "".join(out)


def repair_tool_call_arguments_with_flag(raw_args: Any, tool_name: str = "?") -> tuple[str, bool]:
    """Repair malformed tool-call JSON and return ``(repaired_json, was_repaired)``.

    Handles ``dict``, ``str``, ``None``, and non-string inputs cleanly.
    """
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, separators=(",", ":"), sort_keys=True, ensure_ascii=False), False
    raw_stripped = raw_args.strip() if isinstance(raw_args, str) else ""
    if not raw_stripped or raw_stripped == "None":
        return "{}", False
    try:
        parsed = json.loads(raw_stripped, strict=False)
        reserialized = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        return reserialized, False
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    fixed = re.sub(r",\s*([}\]])", r"\1", raw_stripped)
    fixed = _rebalance_json_closers(fixed) or fixed
    for _ in range(50):
        if _loads_ok(fixed) or not (
            (fixed.endswith("}") and fixed.count("}") > fixed.count("{"))
            or (fixed.endswith("]") and fixed.count("]") > fixed.count("["))
        ):
            break
        fixed = fixed[:-1]

    if _loads_ok(fixed):
        logger.warning("Repaired malformed tool_call arguments for %s", tool_name)
        return fixed, True

    escaped = _escape_invalid_chars_in_json_strings(fixed)
    if escaped != fixed and _loads_ok(escaped):
        logger.warning("Repaired control-char tool_call arguments for %s", tool_name)
        return escaped, True

    logger.warning("Unrepairable tool_call arguments for %s — replaced with empty object", tool_name)
    return "{}", True


def repair_tool_call_arguments(raw_args: Any, tool_name: str = "?") -> str:
    """Repair common malformed tool-call JSON (control chars, trailing commas, unclosed braces).

    Returns ``"{}"`` when the payload is empty, non-string/non-dict, or unrepairable.
    """
    repaired, _ = repair_tool_call_arguments_with_flag(raw_args, tool_name)
    return repaired


def complete_tool_arguments(raw: Any, name: str) -> dict[str, Any]:
    """Require a complete argument object before dispatch, without guessing missing fields."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise InvalidProviderResponseError(f"Invalid or incomplete arguments for {name}") from exc
    if not isinstance(raw, dict):
        raise InvalidProviderResponseError(f"Expected a JSON argument object for {name}")
    return raw


def _text_of_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part
            if isinstance(part, str)
            else (part.get("text") or "")
            if isinstance(part, dict) and part.get("type") in (None, "text", "input_text", "output_text")
            else "[non-text content]"
            for part in content
        )
    return "" if content is None else str(content)


_TOOL_HISTORY_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "tool_calls",
        "anthropic_content_blocks",
        "google_content_parts",
        "codex_message_items",
    }
)


def tool_history_for_request(
    messages: list[dict[str, Any]],
    tools: Any,
    tool_choice: Any = None,
) -> list[dict[str, Any]]:
    """Rewrite ``tool_calls`` / ``role=tool`` rows into assistant text when no tools are declared.

    Anthropic Messages and Google GenAI reject tool blocks when ``tools``
    is omitted or ``tool_choice == "none"``. Tool results are placed in the
    ``assistant`` role so tool output never impersonates user instructions, and
    adjacent synthetic assistant chunks are merged to preserve strict role
    alternation on OpenAI-compatible routes.
    """
    if tools and tool_choice != "none":
        return messages
    if not any(isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls")) for m in messages):
        return messages

    def _append_or_merge_assistant(target: list[dict[str, Any]], entry: dict[str, Any], *, converted: bool) -> None:
        if (
            converted
            and target
            and isinstance(target[-1], dict)
            and target[-1].get("role") == "assistant"
            and target[-1].get("_tool_history_converted")
        ):
            prev = target[-1]
            prev_text = _text_of_content(prev.get("content"))
            new_text = _text_of_content(entry.get("content"))
            if prev_text and new_text:
                prev["content"] = f"{prev_text}\n{new_text}"
            elif new_text:
                prev["content"] = new_text
            return
        if converted:
            entry = {**entry, "_tool_history_converted": True}
        target.append(entry)

    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        role = msg.get("role")
        if role == "tool":
            _append_or_merge_assistant(
                out,
                {
                    "role": "assistant",
                    "content": f"[Tool result {msg.get('tool_call_id') or ''}]: {_text_of_content(msg.get('content'))}",
                },
                converted=True,
            )
        elif role == "assistant" and msg.get("tool_calls"):
            calls = "\n".join(
                f"  {(tc.get('function') or {}).get('name') or 'tool'}({(tc.get('function') or {}).get('arguments') or ''})"
                for tc in msg["tool_calls"]
                if isinstance(tc, dict)
            )
            text = _text_of_content(msg.get("content"))
            rewritten = {k: v for k, v in msg.items() if k not in _TOOL_HISTORY_STRIP_KEYS}
            rewritten["content"] = (text + "\n" if text else "") + f"[Tool calls:\n{calls}\n]"
            _append_or_merge_assistant(out, rewritten, converted=True)
        elif role == "assistant" and out and isinstance(out[-1], dict) and out[-1].get("_tool_history_converted"):
            # Merge a subsequent plain assistant row with the preceding converted tool turn
            # so no route sees consecutive assistant turns after tool degradation.
            stripped = {k: v for k, v in msg.items() if k not in _TOOL_HISTORY_STRIP_KEYS}
            _append_or_merge_assistant(out, stripped, converted=True)
        else:
            out.append(msg)

    # Remove internal merge marker before returning wire messages
    cleaned: list[dict[str, Any]] = []
    for msg in out:
        if isinstance(msg, dict) and "_tool_history_converted" in msg:
            msg = {k: v for k, v in msg.items() if k != "_tool_history_converted"}
        cleaned.append(msg)
    return cleaned


# ── JSON Schema Sanitizers (Anthropic / Responses / strict backends) ────────

_UNION_KEYS = ("anyOf", "oneOf")
_UNION_META_KEYS = ("title", "description", "default", "examples")
_STRIP_ON_RECOVERY_KEYS = frozenset({"pattern", "format"})
_SCHEMA_MARKERS = frozenset({"type", "anyOf", "oneOf", "allOf"})


def _rewrite_schema(schema: Any, fn: Callable[[dict[str, Any]], Any]) -> Any:
    if isinstance(schema, list):
        return [_rewrite_schema(item, fn) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return fn({k: _rewrite_schema(v, fn) for k, v in schema.items()})


def _is_null_branch(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "null"


def _copy_clean_schema(schema: Any) -> dict[str, Any] | None:
    if _NATIVE is not None and type(schema) is dict:
        fast = getattr(_NATIVE, "copy_clean_schema", None)
        if fast is not None:
            return fast(schema)
    return None


def _wire_schema(schema: Any, *, keep_nullable_hint: bool = False) -> Any:
    """Fuse detachment, nullable-union detection and Unicode checks for plain schemas."""
    if (clean := _copy_clean_schema(schema)) is not None:
        return clean
    return sanitize_structure_surrogates(strip_nullable_unions(schema, keep_nullable_hint=keep_nullable_hint))


def strip_nullable_unions(schema: Any, *, keep_nullable_hint: bool = False) -> Any:
    """Collapse ``anyOf``/``oneOf`` nullable unions to the single non-null branch."""

    def _collapse(node: dict[str, Any]) -> Any:
        for key in _UNION_KEYS:
            variants = node.get(key)
            if not isinstance(variants, list):
                continue
            non_null = [item for item in variants if not _is_null_branch(item)]
            if len(non_null) == 1 and len(non_null) != len(variants):
                replacement = dict(non_null[0]) if isinstance(non_null[0], dict) else {}
                if keep_nullable_hint:
                    replacement.setdefault("nullable", True)
                for meta_key in _UNION_META_KEYS:
                    if meta_key in node and meta_key not in replacement:
                        if not (meta_key == "default" and "$ref" in replacement):
                            replacement[meta_key] = node[meta_key]
                return _rewrite_schema(replacement, _collapse)
        return node

    return _rewrite_schema(copy.deepcopy(schema), _collapse)


def _iter_dict_nodes(node: Any):
    if isinstance(node, dict):
        yield node
        for child in node.values():
            yield from _iter_dict_nodes(child)
    elif isinstance(node, list):
        for child in node:
            yield from _iter_dict_nodes(child)


def _reactive_strip_tools(
    tools: list[dict[str, Any]],
    strip_node: Callable[[dict[str, Any]], int],
    log_msg: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    if not tools:
        return tools, 0
    cleaned = copy.deepcopy(tools)
    stripped = 0
    for tool in cleaned:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        params = fn.get("parameters") if isinstance(fn, dict) else None
        params = params if isinstance(params, dict) else tool.get("parameters")
        if isinstance(params, dict):
            stripped += sum(strip_node(node) for node in _iter_dict_nodes(params))
    if stripped and log_msg:
        logger.info(log_msg, stripped)
    return cleaned, stripped


def strip_pattern_and_format(tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Strip ``pattern``/``format`` keywords from schema nodes (strict grammar recovery)."""

    def _strip(node: dict[str, Any]) -> int:
        if not (node.keys() & _SCHEMA_MARKERS):
            return 0
        hits = [k for k in node if k in _STRIP_ON_RECOVERY_KEYS]
        for k in hits:
            del node[k]
        return len(hits)

    return _reactive_strip_tools(
        tools,
        _strip,
        "schema_sanitizer: stripped %d pattern/format keyword(s) from tool schemas",
    )


def strip_slash_enum(tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Strip ``enum`` lists containing ``/`` values (strict grammar compilers such as xAI)."""

    def _strip(node: dict[str, Any]) -> int:
        enum_val = node.get("enum")
        if isinstance(enum_val, list) and any(isinstance(v, str) and "/" in v for v in enum_val):
            del node["enum"]
            return 1
        return 0

    return _reactive_strip_tools(
        tools,
        _strip,
        "schema_sanitizer: stripped %d enum keyword(s) containing '/' from tool schemas",
    )


def normalize_reasoning_config(
    reasoning: dict[str, Any] | str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any] | None:
    """Merge ``reasoning`` and ``reasoning_effort`` arguments into a normalized dict."""
    if isinstance(reasoning, dict):
        merged = dict(reasoning)
        if reasoning_effort and "effort" not in merged:
            merged["effort"] = reasoning_effort
        return merged or None
    if isinstance(reasoning, str) and reasoning.strip():
        return {"effort": reasoning.strip()}
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        return {"effort": reasoning_effort.strip()}
    return None


def build_httpx_client(
    *,
    timeout: float = 120.0,
    ssl_verify: bool | str = True,
    ca_bundle: str | None = None,
    client_cert: str | tuple[str, str] | None = None,
    expected_base_url: str | None = None,
    auth: Any = None,
    event_hooks: dict[str, list[Callable[..., Any]]] | None = None,
    follow_redirects: bool = True,
    _async: bool = False,
) -> Any:
    """Create a per-client HTTP transport with enterprise TLS and same-origin redirect guards."""
    import httpx

    from hermes_core.runtime.ssl_verify import resolve_httpx_verify

    verify = resolve_httpx_verify(
        ca_bundle=ca_bundle,
        ssl_verify=ssl_verify,
        client_cert=client_cert,
    )
    hooks: dict[str, list[Callable[..., Any]]] = {}
    if event_hooks:
        for k, vals in event_hooks.items():
            hooks[k] = list(vals)
    if expected_base_url:
        hooks.setdefault("request", []).append(make_same_origin_redirect_hook(expected_base_url))

    kwargs: dict[str, Any] = {
        "verify": verify,
        "trust_env": False,
        "timeout": httpx.Timeout(timeout, connect=min(30.0, timeout)),
        "follow_redirects": follow_redirects,
    }
    if hooks:
        kwargs["event_hooks"] = hooks
    if auth is not None:
        kwargs["auth"] = auth
    if _async:
        # Wrap the synchronous origin guard before httpx awaits its hooks.
        async def guard(request: Any) -> None:
            for check in hooks.get("request", ()):
                check(request)

        return httpx.AsyncClient(**{**kwargs, "event_hooks": {"request": [guard]}})
    return httpx.Client(**kwargs)


__all__ = [
    "EmptyStreamError",
    "InvalidProviderResponseError",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "ProviderStreamError",
    "RedirectRefusedError",
    "StreamCallbacks",
    "StreamStallError",
    "ToolCall",
    "UsageInfo",
    "base_url_hostname",
    "build_httpx_client",
    "coerce_tool_name",
    "deterministic_call_id",
    "make_same_origin_redirect_hook",
    "normalize_finish_reason",
    "normalize_reasoning_config",
    "repair_tool_call_arguments",
    "repair_tool_call_arguments_with_flag",
    "request_origin",
    "resolve_callbacks",
    "safe_invoke",
    "sanitize_structure_surrogates",
    "sanitize_surrogates",
    "strip_nullable_unions",
    "strip_pattern_and_format",
    "strip_slash_enum",
    "tool_history_for_request",
]
