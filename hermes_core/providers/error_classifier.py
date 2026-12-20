"""Focused enterprise API error classification for retry, compaction, and failover.

Maps OpenAI, Anthropic, Google GenAI, and ``httpx``/transport exceptions into a
structured :class:`ClassifiedError` carrying :class:`FailoverReason` and explicit
recovery hints. Zero ambient environment reads and zero global mutable state.
"""

from __future__ import annotations

import enum
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from hermes_core.providers.base import (
    EmptyStreamError,
    InvalidProviderResponseError,
    RedirectRefusedError,
    StreamStallError,
)

logger = logging.getLogger(__name__)


class FailoverReason(str, enum.Enum):
    """Structured reason why an LLM API call failed."""

    auth = "auth"
    auth_permanent = "auth_permanent"
    billing = "billing"
    rate_limit = "rate_limit"
    overloaded = "overloaded"
    server_error = "server_error"
    timeout = "timeout"
    stream_stall = "stream_stall"
    ssl_cert_verification = "ssl_cert_verification"
    context_overflow = "context_overflow"
    payload_too_large = "payload_too_large"
    model_not_found = "model_not_found"
    content_policy_blocked = "content_policy_blocked"
    incomplete_response = "incomplete_response"
    cancelled = "cancelled"
    format_error = "format_error"
    role_alternation = "role_alternation"
    invalid_encrypted_content = "invalid_encrypted_content"
    thinking_signature = "thinking_signature"
    reasoning_configuration = "reasoning_configuration"
    grammar_schema_error = "grammar_schema_error"
    unknown = "unknown"


TRANSIENT_REASONS = frozenset({FailoverReason.timeout, FailoverReason.stream_stall, FailoverReason.overloaded, FailoverReason.server_error})
POLICY_REFUSAL_REASONS = frozenset({FailoverReason.content_policy_blocked})
CONTEXT_PRESSURE_REASONS = frozenset({FailoverReason.context_overflow, FailoverReason.payload_too_large})
RETRYABLE_CLIENT_REASONS = CONTEXT_PRESSURE_REASONS | frozenset({FailoverReason.rate_limit, FailoverReason.overloaded, FailoverReason.thinking_signature})


@dataclass(slots=True)
class ClassifiedError:
    """Structured classification of an LLM API error with recovery guidance."""

    reason: FailoverReason
    status_code: int | None = None
    provider: str = ""
    model: str = ""
    message: str = ""
    error_context: dict[str, Any] = field(default_factory=dict)
    retryable: bool = True
    should_compress: bool = False
    should_rotate_credential: bool = False
    should_fallback: bool = False
    retry_after_seconds: float | None = None

    @property
    def is_auth(self) -> bool:
        return self.reason in {FailoverReason.auth, FailoverReason.auth_permanent}

    @property
    def is_transient(self) -> bool:
        return self.reason in TRANSIENT_REASONS

    @property
    def is_context_pressure(self) -> bool:
        return self.reason in CONTEXT_PRESSURE_REASONS


_QUOTA_PATTERNS = ("insufficient_quota", "quota exceeded", "exceeded your current quota", "insufficient credits", "credit balance is too low", "billing hard limit", "payment required", "spend limit", "budget exceeded")
_OVERFLOW_PATTERNS = ("context_length_exceeded", "context window", "maximum context length", "prompt is too long", "input is too long", "exceeds the maximum number of tokens", "exceeds the model's maximum context", "too many input tokens", "request too large", "max_tokens_exceeded")
_MISSING_MODEL_PATTERNS = ("model_not_found", "model not found", "does not exist", "is not found for api version", "unknown model", "invalid model", "no such model", "not_found")
_ROLE_ALT_PATTERNS = ("roles must alternate", "must alternate between", "consecutive user", "consecutive assistant", "conversation roles must alternate")
_THINKING_SIG_PATTERNS = ("invalid `signature` in `thinking`", "thinking block signature", "thinking blocks cannot be modified", "thinking block in the latest assistant message", "thought_signature", "invalid signature in thinking")
_ENCRYPTED_PATTERNS = ("invalid_encrypted_content", "encrypted content could not be verified", "invalid encrypted_content")
_REASONING_CFG_PATTERNS = ("reasoning_effort", "thinking.budget_tokens", "thinking_config", "thinking is not supported", "does not support reasoning")
_SCHEMA_PATTERNS = ("grammar compilation", "invalid json schema", "invalid function schema", "function_declarations", "input_schema")
_POLICY_PATTERNS = ("content_policy_violation", "content management policy", "safety filter", "prohibited_content", "blocked by safety", "usage policy")
_AUTH_PERM_PATTERNS = ("account deactivated", "organization has been deactivated", "api key has been revoked", "api key expired")
_SSL_PATTERNS = ("certificate_verify_failed", "sslcertverificationerror", "self signed certificate", "unable to get local issuer certificate")
_TRANSPORT_TIMEOUT_NAMES = frozenset({"TimeoutError", "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "APITimeoutError", "APIConnectionError", "ConnectError", "RemoteProtocolError", "ReadError", "WriteError", "CloseError", "ConnectionError", "ConnectionResetError", "BrokenPipeError"})
_RETRY_AFTER_TEXT_RE = re.compile(r"(?:retry|try again|wait|reset(?:s)?)\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?|m|min|minutes?|h|hr|hours?)\b", re.IGNORECASE)


def parse_retry_after_seconds(value: Any) -> float | None:
    """Parse an HTTP ``Retry-After`` header (numeric seconds or RFC-7231 date)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        secs = float(text)
        return secs if secs >= 0 else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    except Exception:
        return None


def reset_delay_from_message(message: str) -> float | None:
    """Extract a retry/reset delay in seconds from a provider error message."""
    m = _RETRY_AFTER_TEXT_RE.search(message or "")
    if not m:
        return None
    qty, unit = float(m.group(1)), m.group(2).lower()
    if unit.startswith(("ms", "milli")):
        return qty / 1000.0
    if unit.startswith("h"):
        return qty * 3600.0
    if unit.startswith("m"):
        return qty * 60.0
    return qty


def names_quota_exhaustion(message: str) -> bool:
    """True when ``message`` signals account quota/billing exhaustion vs short-term rate limit."""
    low = (message or "").lower()
    return any(p in low for p in _QUOTA_PATTERNS)


def names_missing_model(message: str) -> bool:
    """True when ``message`` indicates the requested model identifier does not exist."""
    low = (message or "").lower()
    return any(p in low for p in _MISSING_MODEL_PATTERNS)


def _iter_cause_chain(error: BaseException):
    cur: BaseException | None = error
    seen: set[int] = set()
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)


def _extract_status_code(error: Exception) -> int | None:
    for exc in _iter_cause_chain(error):
        for attr in ("status_code", "code", "status"):
            val = getattr(exc, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and 100 <= val < 600:
                return val
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code < 600:
            return code
    return None


def _extract_headers(error: Exception) -> Any:
    for exc in _iter_cause_chain(error):
        for candidate in (getattr(exc, "headers", None), getattr(getattr(exc, "response", None), "headers", None)):
            if candidate and hasattr(candidate, "get"):
                return candidate
    return None


def _extract_body(error: Exception) -> dict[str, Any]:
    for exc in _iter_cause_chain(error):
        for attr in ("body", "details"):
            val = getattr(exc, attr, None)
            if isinstance(val, dict):
                return val
        status_str = getattr(exc, "status", None)
        if isinstance(status_str, str) and status_str.strip():
            return {"error": {"status": status_str.strip(), "code": status_str.strip(), "message": str(getattr(exc, "message", None) or exc)}}
        resp = getattr(exc, "response", None)
        if isinstance(resp, dict):
            return resp
        if resp is not None and callable(getattr(resp, "json", None)):
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return {}


def _extract_error_code(body: dict[str, Any]) -> str:
    err = body.get("error") if isinstance(body, dict) else None
    sources = (err, body) if isinstance(err, dict) else (body,)
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in ("status", "code", "type", "error_code"):
            val = src.get(key)
            if isinstance(val, str) and val.strip() and val.strip() != "400":
                return val.strip().lower()
    return ""


def _extract_message(error: Exception, body: dict[str, Any]) -> str:
    err = body.get("error") if isinstance(body, dict) else None
    for candidate in (
        err.get("message") if isinstance(err, dict) else None,
        body.get("message") if isinstance(body, dict) else None,
        getattr(error, "message", None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return str(error)


def provider_retry_after_seconds(error: Exception) -> float | None:
    """Extract ``Retry-After`` or rate-limit reset delay from exception headers or message."""
    headers = _extract_headers(error)
    if headers is not None:
        for hdr in ("retry-after-ms", "Retry-After-Ms"):
            raw = headers.get(hdr)
            if raw is not None:
                try:
                    return max(0.0, float(raw) / 1000.0)
                except ValueError:
                    pass
        for hdr in ("retry-after", "Retry-After"):
            parsed = parse_retry_after_seconds(headers.get(hdr))
            if parsed is not None:
                return parsed
        for hdr in ("x-ratelimit-reset", "X-RateLimit-Reset"):
            raw = headers.get(hdr)
            if raw is not None:
                try:
                    ts = float(raw)
                    return max(0.0, ts - time.time()) if ts > 1_000_000_000 else max(0.0, ts)
                except ValueError:
                    pass
    return reset_delay_from_message(str(error))


def classify_api_error(
    error: Exception,
    *,
    provider: str = "",
    model: str = "",
    approx_tokens: int = 0,
    context_length: int = 200_000,
    num_messages: int = 0,
    base_url: str = "",
) -> ClassifiedError:
    """Classify an API or transport exception into a :class:`ClassifiedError` recovery verdict."""
    del approx_tokens, context_length, num_messages, base_url
    status_code = _extract_status_code(error)
    body = _extract_body(error)
    code = _extract_error_code(body)
    message = _extract_message(error, body)
    msg_lower = f"{message} {error}".lower()
    if body:
        try:
            msg_lower = f"{msg_lower} {json.dumps(body, default=str).lower()}"
        except Exception:
            pass
    retry_after = provider_retry_after_seconds(error)

    def _verdict(reason: FailoverReason, **flags: bool) -> ClassifiedError:
        return ClassifiedError(
            reason=reason,
            status_code=status_code,
            provider=provider,
            model=model,
            message=message,
            retryable=flags.get("retryable", False),
            should_compress=flags.get("should_compress", False),
            should_rotate_credential=flags.get("should_rotate_credential", False),
            should_fallback=flags.get("should_fallback", False),
            retry_after_seconds=retry_after,
        )

    if isinstance(error, StreamStallError):
        return _verdict(FailoverReason.stream_stall, retryable=True, should_fallback=True)
    if isinstance(error, (EmptyStreamError, InvalidProviderResponseError)):
        return _verdict(FailoverReason.incomplete_response, retryable=True, should_fallback=True)
    if isinstance(error, RedirectRefusedError):
        return _verdict(FailoverReason.auth, should_fallback=True)
    if body.get("status") in ("cancelled", "canceled") or code in ("cancelled", "canceled"):
        return _verdict(FailoverReason.cancelled)
    if code == "invalid_prompt" or code.startswith("invalid_image"):
        return _verdict(FailoverReason.format_error)

    chain_names = {type(exc).__name__ for exc in _iter_cause_chain(error)}
    if any(p in msg_lower for p in _SSL_PATTERNS) or "SSLCertVerificationError" in chain_names:
        return _verdict(FailoverReason.ssl_cert_verification)
    if chain_names & _TRANSPORT_TIMEOUT_NAMES or code == "deadline_exceeded":
        return _verdict(FailoverReason.timeout, retryable=True, should_fallback=True)

    if status_code == 413:
        return _verdict(FailoverReason.payload_too_large, retryable=True, should_compress=True)
    if status_code == 402 or code in ("insufficient_quota", "billing_hard_limit_reached"):
        return _verdict(FailoverReason.billing, should_rotate_credential=True, should_fallback=True)
    if status_code == 429 or code in ("rate_limit_exceeded", "rate_limit_error", "resource_exhausted"):
        if names_quota_exhaustion(msg_lower):
            return _verdict(FailoverReason.billing, should_rotate_credential=True, should_fallback=True)
        return _verdict(FailoverReason.rate_limit, retryable=True, should_rotate_credential=True, should_fallback=True)
    if status_code in (401, 403) or code in ("authentication_error", "unauthenticated", "permission_denied"):
        reason = FailoverReason.auth_permanent if any(p in msg_lower for p in _AUTH_PERM_PATTERNS) else FailoverReason.auth
        return _verdict(reason, should_rotate_credential=True, should_fallback=True)
    if status_code == 404 or code in ("model_not_found", "not_found") or (names_missing_model(msg_lower) and "model" in msg_lower):
        return _verdict(FailoverReason.model_not_found, should_fallback=True)
    if status_code in (502, 503, 529) or code in ("overloaded_error", "unavailable"):
        return _verdict(FailoverReason.overloaded, retryable=True, should_fallback=True)
    if (status_code is not None and status_code >= 500) or code in ("internal", "server_error", "api_error"):
        return _verdict(FailoverReason.server_error, retryable=True, should_fallback=True)

    # Message-driven protocol recovery classes (400 / 422 / provider messages)
    for patterns, reason, flags in (
        (_OVERFLOW_PATTERNS, FailoverReason.context_overflow, {"retryable": True, "should_compress": True}),
        (_THINKING_SIG_PATTERNS, FailoverReason.thinking_signature, {"retryable": True}),
        (_ROLE_ALT_PATTERNS, FailoverReason.role_alternation, {"retryable": True}),
        # The Responses adapter owns the single sanitized replay attempt.
        (_ENCRYPTED_PATTERNS, FailoverReason.invalid_encrypted_content, {}),
        (_POLICY_PATTERNS, FailoverReason.content_policy_blocked, {}),
        (_SCHEMA_PATTERNS, FailoverReason.grammar_schema_error, {}),
        (_REASONING_CFG_PATTERNS, FailoverReason.reasoning_configuration, {}),
    ):
        if any(p in msg_lower for p in patterns):
            return _verdict(reason, **flags)

    if names_quota_exhaustion(msg_lower):
        return _verdict(FailoverReason.billing, should_rotate_credential=True, should_fallback=True)
    if status_code in (400, 422):
        return _verdict(FailoverReason.format_error)
    if "rate limit" in msg_lower or "too many requests" in msg_lower:
        return _verdict(FailoverReason.rate_limit, retryable=True, should_rotate_credential=True, should_fallback=True)
    if "overloaded" in msg_lower or "service unavailable" in msg_lower:
        return _verdict(FailoverReason.overloaded, retryable=True, should_fallback=True)
    if "timed out" in msg_lower or "timeout" in msg_lower:
        return _verdict(FailoverReason.timeout, retryable=True, should_fallback=True)
    return _verdict(FailoverReason.unknown, retryable=True)


CustomClassifierFn = Callable[[Exception, str, str], ClassifiedError | None]


class ErrorClassifier:
    """Per-instance configurable error classifier supporting custom enterprise rules."""

    def __init__(self, *, custom_classifiers: Sequence[CustomClassifierFn] = ()) -> None:
        self._custom_classifiers = tuple(custom_classifiers)

    def classify(
        self,
        error: Exception,
        *,
        provider: str = "",
        model: str = "",
        approx_tokens: int = 0,
        context_length: int = 200_000,
        num_messages: int = 0,
        base_url: str = "",
    ) -> ClassifiedError:
        """Run custom classifiers first, falling back to :func:`classify_api_error`."""
        for fn in self._custom_classifiers:
            try:
                verdict = fn(error, provider, model)
                if isinstance(verdict, ClassifiedError):
                    return verdict
            except Exception:
                logger.debug("Custom error classifier raised", exc_info=True)
        return classify_api_error(error, provider=provider, model=model, approx_tokens=approx_tokens, context_length=context_length, num_messages=num_messages, base_url=base_url)


__all__ = [
    "CONTEXT_PRESSURE_REASONS",
    "POLICY_REFUSAL_REASONS",
    "RETRYABLE_CLIENT_REASONS",
    "TRANSIENT_REASONS",
    "ClassifiedError",
    "CustomClassifierFn",
    "ErrorClassifier",
    "FailoverReason",
    "classify_api_error",
    "names_missing_model",
    "names_quota_exhaustion",
    "parse_retry_after_seconds",
    "provider_retry_after_seconds",
    "reset_delay_from_message",
]
