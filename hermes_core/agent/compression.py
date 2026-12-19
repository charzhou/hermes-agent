"""Battle-tested conversation context compressor for ``hermes-core``.

Compaction pipeline (in priority order):
1. **Deterministic tool-result pruning (zero LLM call)**:
   - Pass 1: Lossless deduplication of byte-identical tool results older than the
     protected tail.
   - Pass 2: 1-line structured stubbing of large older tool results while keeping
     the matching assistant ``tool_calls`` arguments intact and preserving the
     protected tail (never splitting parallel tool-call runs).
2. **Safe boundary selection**:
   - Protects the system prompt + head context and a token/message-bounded recent
     tail (always keeping the latest user message in the tail when present).
   - NEVER splits an ``assistant(tool_calls)`` message from its matching
     ``role="tool"`` results.
3. **Structured LLM summary via :class:`AuxiliaryClient`**:
   - Iterative summary updates when a prior summary already exists.
   - Secret redaction on serialized transcript excerpts before summarizing.
   - Fires ``pre_auxiliary_call`` / ``post_auxiliary_call`` (NEVER turn-level
     ``pre_llm_call`` / ``post_llm_call``).
4. **Deterministic static fallback summary + failure cooldown**:
   - When no auxiliary client is available, the summary call fails/stalls/refuses,
     or summary cooldown is active, emits a deterministic anchor-rich fallback
     summary preserving user asks, tool targets, modified files, errors, and the
     final dropped turns.
   - Provider-proven overflow passes ``bypass_cooldown=True`` and falls back to
     hard pruning when no middle span exists so recovery always reduces size.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from hermes_core.agent.auxiliary import AuxiliaryClient
from hermes_core.agent.message_flow import (
    flatten_message_text,
    sanitize_tool_pairs,
    strip_think_blocks,
)
from hermes_core.config import CompressionConfig
from hermes_core.providers.metadata import (
    DEFAULT_FALLBACK_CONTEXT,
    estimate_messages_tokens_rough,
    estimate_tokens_rough,
    get_model_context_length,
)
from hermes_core.runtime.protocols import ContextEngine
from hermes_core.runtime.redaction import redact_text

logger = logging.getLogger(__name__)

SUMMARY_PREFIX = "[Context Summary — earlier conversation turns compacted]"
SUMMARY_END_MARKER = "[End of Context Summary]"

_PRUNE_MIN_CHARS = 500
_PRUNE_PREVIEW_CHARS = 160
_HARD_TOOL_RESULT_CAP_CHARS = 2000
_MAX_SUMMARY_INPUT_CHARS = 120_000
_MIN_SUMMARY_OUTPUT_CHARS = 40
_MAX_SUMMARY_FAILURES_BEFORE_COOLDOWN = 2
_SUMMARY_COOLDOWN_TURNS = 3
_DEFAULT_PROTECT_FIRST_N = 3
_DEFAULT_PROTECT_LAST_N = 6
_DEFAULT_PRUNE_TOOL_RESULTS_FIRST = True

_SUMMARY_SYSTEM_PROMPT = (
    "You are a precise conversation context compactor for an AI coding and research agent. "
    "Produce a concise, structured handoff summary that preserves exact technical facts so the "
    "agent can continue seamlessly without re-doing work or losing constraints.\n\n"
    "Include ONLY grounded facts present in the transcript under these sections:\n"
    "## Goal & Constraints\n"
    "## Completed Actions & Findings\n"
    "## Key Files, Paths & Identifiers\n"
    "## Current State & Open Work\n"
    "## Decisions & Blockers\n\n"
    "Rules:\n"
    "- Preserve exact file paths, function/class names, command results, error messages, and user constraints.\n"
    "- Never invent facts or omit unresolved errors.\n"
    "- Keep it compact and high-signal; do not quote raw file dumps verbatim."
)

_REFUSAL_PATTERNS = (
    re.compile(r"^\s*i(?:'m| am) sorry,?\s+i can(?:not|'t)\b", re.IGNORECASE),
    re.compile(r"^\s*as an ai\b.*cannot\b", re.IGNORECASE),
    re.compile(r"^\s*i cannot fulfill this request\b", re.IGNORECASE),
)

_PATH_LIKE_RE = re.compile(
    r"(?:^|[\s`'\"(])((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+(?:\.[A-Za-z0-9]+)?)"
)


def _message_text(msg: Mapping[str, Any]) -> str:
    return flatten_message_text(msg.get("content"))


def _is_summary_message(msg: Mapping[str, Any]) -> bool:
    if not isinstance(msg, Mapping):
        return False
    if msg.get("metadata", {}).get("is_context_summary") if isinstance(msg.get("metadata"), Mapping) else False:
        return True
    text = _message_text(msg)
    return text.startswith(SUMMARY_PREFIX)


def _extract_tool_call_meta(messages: Sequence[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Map ``tool_call_id -> (tool_name, short_target_hint)`` from assistant messages."""
    meta: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            call_id = str(tc.get("id") or "").strip()
            if not call_id:
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or tc.get("name") or "tool").strip()
            raw_args = fn.get("arguments", "")
            target = ""
            if isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        for key in ("path", "file_path", "command", "query", "pattern", "name", "url", "goal"):
                            val = parsed.get(key)
                            if isinstance(val, str) and val.strip():
                                target = val.strip().replace("\n", " ")[:120]
                                break
                except (ValueError, TypeError):
                    pass
            meta[call_id] = (name, target)
    return meta


def _is_already_pruned_stub(text: str) -> bool:
    return text.startswith(("[Old ", "[Duplicate of earlier ", "[Tool output trimmed"))


def _align_boundary_forward(messages: Sequence[dict[str, Any]], idx: int, limit: int) -> int:
    """Move ``idx`` forward so it never starts inside a ``role='tool'`` response group."""
    n = min(limit, len(messages))
    pos = max(0, min(idx, n))
    while pos < n and isinstance(messages[pos], dict) and messages[pos].get("role") == "tool":
        pos += 1
    return pos


def _align_boundary_backward(messages: Sequence[dict[str, Any]], idx: int, floor: int) -> int:
    """Move ``idx`` backward so a protected tail NEVER starts on a ``role='tool'`` message
    or leaves its owning ``assistant(tool_calls)`` in the dropped region.
    """
    pos = max(floor, min(idx, len(messages)))
    while pos > floor:
        cur = messages[pos] if pos < len(messages) else None
        prev = messages[pos - 1]
        # Never let tail begin with a tool result — step back until we include its assistant(tool_calls)
        if isinstance(cur, dict) and cur.get("role") == "tool":
            pos -= 1
            continue
        # If the message right before `pos` is assistant(tool_calls) and `pos` is its tool result,
        # the check above already stepped back; guard against `pos == len(messages)` or partial groups.
        if (
            isinstance(prev, dict)
            and prev.get("role") == "assistant"
            and prev.get("tool_calls")
            and pos < len(messages)
            and isinstance(messages[pos], dict)
            and messages[pos].get("role") == "tool"
        ):
            pos -= 1
            continue
        break
    return pos


def _count_tool_result_group_start(messages: Sequence[dict[str, Any]], tail_start: int, floor: int) -> int:
    """Given a candidate ``tail_start``, align strictly so no tool_call/tool_result pair is split."""
    aligned = _align_boundary_backward(messages, tail_start, floor)
    # Double-check: if aligned landed on a tool row because we hit floor, advance past it instead.
    if aligned < len(messages) and isinstance(messages[aligned], dict) and messages[aligned].get("role") == "tool":
        aligned = _align_boundary_forward(messages, aligned, len(messages))
    return aligned


def _find_latest_user_index(messages: Sequence[dict[str, Any]], start: int = 0) -> int | None:
    for idx in range(len(messages) - 1, max(start, 0) - 1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "user" and not _is_summary_message(msg):
            return idx
    return None


def _build_static_fallback_summary(
    dropped: Sequence[dict[str, Any]],
    *,
    previous_summary: str = "",
    focus_topic: str | None = None,
    redact: bool = True,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Build a deterministic, structured fallback summary when no LLM summary is available."""
    user_asks: list[str] = []
    tool_actions: list[str] = []
    files_seen: list[str] = []
    seen_files_set: set[str] = set()
    errors: list[str] = []
    tail_notes: list[str] = []

    def _safe(text: str) -> str:
        return redact_text(text, extra_secrets=extra_secrets) if redact else text

    def _collect_paths(text: str) -> None:
        for match in _PATH_LIKE_RE.finditer(text):
            candidate = match.group(1).rstrip(".,;:)")
            if candidate and candidate not in seen_files_set and len(files_seen) < 20:
                seen_files_set.add(candidate)
                files_seen.append(candidate)

    for msg in dropped:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        raw_text = strip_think_blocks(_message_text(msg)).strip()
        if raw_text:
            _collect_paths(raw_text)

        if role == "user" and not _is_summary_message(msg):
            if raw_text:
                line = " ".join(raw_text.split())[:240]
                if len(user_asks) < 8:
                    user_asks.append(_safe(line))
        elif role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = str(fn.get("name") or tc.get("name") or "tool")
                    args_str = str(fn.get("arguments") or "")
                    _collect_paths(args_str)
                    compact_args = " ".join(args_str.split())[:100]
                    if len(tool_actions) < 25:
                        tool_actions.append(_safe(f"{name}({compact_args})"))
            if raw_text:
                note = " ".join(raw_text.split())[:220]
                tail_notes.append(_safe(f"Assistant: {note}"))
        elif role == "tool":
            if raw_text and any(k in raw_text.lower() for k in ("error", "failed", "exception", "traceback")):
                snippet = " ".join(raw_text.split())[:180]
                if len(errors) < 10:
                    errors.append(_safe(snippet))

    sections: list[str] = []
    if focus_topic:
        sections.append(f"## Focus Topic\n- {_safe(focus_topic.strip())}")
    if previous_summary.strip():
        trimmed_prev = previous_summary.strip()
        if len(trimmed_prev) > 2000:
            trimmed_prev = trimmed_prev[:2000] + "\n... [earlier summary truncated]"
        sections.append(f"## Earlier Summary\n{trimmed_prev}")
    if user_asks:
        sections.append("## Goal & User Requests\n" + "\n".join(f"- {a}" for a in user_asks))
    if tool_actions:
        sections.append("## Completed Tool Actions\n" + "\n".join(f"- {a}" for a in tool_actions))
    if files_seen:
        sections.append("## Key Files & Paths\n" + "\n".join(f"- `{p}`" for p in files_seen))
    if errors:
        sections.append("## Notable Errors & Blockers\n" + "\n".join(f"- {e}" for e in errors))
    if tail_notes:
        sections.append("## Recent Dropped Context\n" + "\n".join(f"- {n}" for n in tail_notes[-4:]))

    if not sections:
        sections.append(
            f"## Compacted History\n- {len(dropped)} earlier conversation messages were compacted to fit context budget."
        )
    return "\n\n".join(sections)


def _format_transcript_for_summary(
    dropped: Sequence[dict[str, Any]],
    *,
    max_chars: int = _MAX_SUMMARY_INPUT_CHARS,
    redact: bool = True,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Serialize dropped turns into a compact, secret-redacted transcript for the summarizer."""
    lines: list[str] = []
    for idx, msg in enumerate(dropped, 1):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "unknown").upper()
        parts: list[str] = []
        text = strip_think_blocks(_message_text(msg)).strip()
        if text:
            if len(text) > 4000:
                text = text[:2600] + f"\n... [{len(text) - 3400} chars omitted] ...\n" + text[-800:]
            parts.append(text)
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            tc_strs: list[str] = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or tc.get("name") or "tool")
                args = str(fn.get("arguments") or "")
                if len(args) > 400:
                    args = args[:400] + "…"
                tc_strs.append(f"{name}({args})")
            if tc_strs:
                parts.append("Tool calls: " + "; ".join(tc_strs))
        if role == "TOOL":
            name = msg.get("name") or msg.get("tool_call_id") or ""
            header = f"[{idx}] TOOL({name}):"
        else:
            header = f"[{idx}] {role}:"
        entry = f"{header} " + ("\n".join(parts) if parts else "(empty)")
        lines.append(entry)

    joined = "\n\n".join(lines)
    if redact:
        joined = redact_text(joined, extra_secrets=extra_secrets)
    if len(joined) > max_chars:
        head = int(max_chars * 0.65)
        tail = max_chars - head - 80
        joined = (
            joined[:head]
            + f"\n\n... [{len(joined) - head - max(tail, 0)} chars of middle transcript omitted] ...\n\n"
            + (joined[-tail:] if tail > 0 else "")
        )
    return joined


def _is_valid_llm_summary(text: str) -> bool:
    cleaned = strip_think_blocks(text or "").strip()
    if len(cleaned) < _MIN_SUMMARY_OUTPUT_CHARS:
        return False
    for pat in _REFUSAL_PATTERNS:
        if pat.search(cleaned):
            return False
    return True


def _wrap_summary_block(
    summary_body: str,
    *,
    memory_context: str = "",
    todo_injection: str | None = None,
) -> str:
    parts = [SUMMARY_PREFIX, summary_body.strip(), SUMMARY_END_MARKER]
    if memory_context and memory_context.strip():
        parts.append(memory_context.strip())
    if todo_injection and todo_injection.strip():
        parts.append(todo_injection.strip())
    return "\n\n".join(parts)


class ContextCompressor(ContextEngine):
    """Hermes-style multi-stage context compressor implementing :class:`ContextEngine`."""

    def __init__(
        self,
        config: CompressionConfig | None = None,
        *,
        model: str = "",
        provider: str = "",
        context_length: int | None = None,
        auxiliary_client: AuxiliaryClient | None = None,
        redact_secrets: bool = True,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        cfg = config or CompressionConfig()
        self.config = cfg
        self.enabled: bool = cfg.enabled
        self.model: str = model
        self.provider: str = provider
        self.threshold_percent: float = cfg.threshold_ratio
        self.target_ratio: float = cfg.target_ratio
        self.protect_first_n: int = _DEFAULT_PROTECT_FIRST_N
        self.protect_last_n: int = _DEFAULT_PROTECT_LAST_N
        self.prune_tool_results_first: bool = _DEFAULT_PRUNE_TOOL_RESULTS_FIRST
        self.summary_max_tokens: int = cfg.summary_max_tokens
        self.auxiliary_client: AuxiliaryClient | None = auxiliary_client
        self._redact_secrets: bool = redact_secrets
        self._extra_secrets: tuple[str, ...] = tuple(extra_secrets)

        resolved_ctx = get_model_context_length(
            model,
            provider=provider,
            config_context_length=context_length,
        )
        self.context_length: int = resolved_ctx if resolved_ctx > 0 else DEFAULT_FALLBACK_CONTEXT
        self.threshold_tokens: int = max(1, int(self.context_length * self.threshold_percent))
        self.target_tokens: int = max(1, int(self.context_length * self.target_ratio))

        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.compression_count: int = 0

        self._previous_summary: str = ""
        self._summary_failure_count: int = 0
        self._summary_cooldown_until_turn: int = 0
        self._turn_counter: int = 0
        self._last_used_fallback: bool = False

    @property
    def name(self) -> str:
        return "default"

    @property
    def last_used_fallback(self) -> bool:
        """True when the most recent compression used the deterministic fallback summary."""
        return self._last_used_fallback

    def update_model(self, model: str, context_length: int) -> None:
        self.model = model
        if context_length > 0:
            self.context_length = context_length
            self.threshold_tokens = max(1, int(context_length * self.threshold_percent))
            self.target_tokens = max(1, int(context_length * self.target_ratio))

    def reconfigure(
        self,
        config: CompressionConfig,
        *,
        redact_secrets: bool | None = None,
        extra_secrets: Sequence[str] | None = None,
    ) -> None:
        """Hot-reconfigure compression policy thresholds and redaction settings."""
        if not isinstance(config, CompressionConfig):
            raise TypeError(f"config must be CompressionConfig, got {type(config).__name__}")
        self.config = config
        self.enabled = config.enabled
        self.threshold_percent = config.threshold_ratio
        self.target_ratio = config.target_ratio
        self.summary_max_tokens = config.summary_max_tokens
        if self.context_length > 0:
            self.threshold_tokens = max(1, int(self.context_length * self.threshold_percent))
            self.target_tokens = max(1, int(self.context_length * self.target_ratio))
        if redact_secrets is not None:
            self._redact_secrets = bool(redact_secrets)
        if extra_secrets is not None:
            self._extra_secrets = tuple(extra_secrets)

    def update_from_response(self, usage: Mapping[str, Any]) -> None:
        super().update_from_response(usage)
        cached = int(usage.get("cached_tokens", usage.get("cache_read_input_tokens", 0)) or 0)
        if cached >= 0:
            self.last_cached_tokens = cached

    def on_session_reset(self) -> None:
        super().on_session_reset()
        self.last_cached_tokens = 0
        self._previous_summary = ""
        self._summary_failure_count = 0
        self._summary_cooldown_until_turn = 0
        self._turn_counter = 0
        self._last_used_fallback = False

    def on_turn_complete(
        self,
        messages: list[dict[str, Any]],
        usage: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._turn_counter += 1
        if usage:
            self.update_from_response(usage)

    def estimate_tokens(self, messages: Sequence[dict[str, Any]]) -> int:
        return estimate_messages_tokens_rough(messages)

    def should_compress_info(
        self,
        prompt_tokens: int | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, "disabled"
        effective_tokens = 0
        if isinstance(prompt_tokens, int) and prompt_tokens > 0:
            effective_tokens = prompt_tokens
        elif self.last_prompt_tokens > 0:
            effective_tokens = self.last_prompt_tokens
        if messages:
            rough = self.estimate_tokens(messages)
            effective_tokens = max(effective_tokens, rough)
        if effective_tokens >= self.threshold_tokens:
            return True, None
        return False, "below_threshold"

    def should_compress(
        self,
        prompt_tokens: int | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> bool:
        needed, _ = self.should_compress_info(prompt_tokens=prompt_tokens, messages=messages)
        return needed

    # ── Stage 1: Deterministic tool-result pruning (zero LLM calls) ──────────

    def _protected_tail_floor(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        turn_start: int | None = None,
    ) -> int:
        n = len(messages)
        floor = 1 if (n > 0 and isinstance(messages[0], dict) and messages[0].get("role") == "system") else 0
        raw_tail = max(floor, n - max(self.protect_last_n, 2))
        if turn_start is not None and 0 <= turn_start <= n:
            raw_tail = min(raw_tail, turn_start)
        latest_user = _find_latest_user_index(messages, start=floor)
        if latest_user is not None:
            raw_tail = min(raw_tail, latest_user)
        return _count_tool_result_group_start(messages, raw_tail, floor)

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        *,
        cold_cache: bool = False,
        turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deduplicate identical tool results and stub large old tool results without LLM calls.

        Never mutates caller's list or dicts in place. Never touches protected tail
        messages or ``tool_calls`` arguments.
        """
        if not messages:
            return [], 0

        working = [dict(m) if isinstance(m, dict) else m for m in messages]
        tail_start = self._protected_tail_floor(working, turn_start=turn_start)
        if tail_start <= 0:
            return working, 0

        call_meta = _extract_tool_call_meta(working)
        tokens_saved = 0

        # Pass 1: Lossless deduplication of identical tool outputs before tail_start
        seen_digests: dict[str, tuple[str, str]] = {}
        for idx in range(tail_start):
            msg = working[idx]
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if not isinstance(content, str) or len(content) < _PRUNE_MIN_CHARS:
                continue
            if _is_already_pruned_stub(content):
                continue
            digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
            call_id = str(msg.get("tool_call_id") or "")
            tool_name, _target = call_meta.get(call_id, (str(msg.get("name") or "tool"), ""))
            prior = seen_digests.get(digest)
            if prior is not None:
                first_tool, first_call_id = prior
                stub = (
                    f"[Duplicate of earlier {first_tool} result (call {first_call_id or 'earlier'}), "
                    f"{len(content)} chars omitted]"
                )
                saved = max(0, estimate_tokens_rough(content) - estimate_tokens_rough(stub))
                if saved > 0:
                    msg["content"] = stub
                    tokens_saved += saved
            else:
                seen_digests[digest] = (tool_name, call_id)

        # Pass 2: Replace large stale tool outputs before tail_start with compact 1-line stubs
        min_chars = _PRUNE_MIN_CHARS // 2 if cold_cache else _PRUNE_MIN_CHARS
        for idx in range(tail_start):
            msg = working[idx]
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if not isinstance(content, str) or len(content) < min_chars:
                continue
            if _is_already_pruned_stub(content):
                continue
            call_id = str(msg.get("tool_call_id") or "")
            tool_name, target = call_meta.get(call_id, (str(msg.get("name") or "tool"), ""))
            first_line = " ".join(content[:_PRUNE_PREVIEW_CHARS].split())
            target_part = f" target={target!r}" if target else ""
            stub = (
                f"[Old {tool_name} result cleared to save context ({len(content)} chars){target_part}. "
                f"Preview: {first_line}… Re-run tool if full output is needed.]"
            )
            if len(stub) < len(content):
                saved = max(0, estimate_tokens_rough(content) - estimate_tokens_rough(stub))
                msg["content"] = stub
                tokens_saved += saved

        return working, tokens_saved

    # ── Stage 2: Safe head / middle / tail split ─────────────────────────────

    def _select_split(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        aggressive: bool = False,
    ) -> tuple[int, int, int]:
        """Return ``(sys_end, head_end, tail_start)`` indices partitioning ``messages``.

        - ``messages[:sys_end]``: leading system message (0 or 1 item)
        - ``messages[sys_end:head_end]``: protected head turns
        - ``messages[head_end:tail_start]``: middle turns to summarize/compact
        - ``messages[tail_start:]``: protected recent tail
        """
        n = len(messages)
        sys_end = 1 if (n > 0 and isinstance(messages[0], dict) and messages[0].get("role") == "system") else 0
        non_sys = n - sys_end
        if non_sys <= 2:
            return sys_end, sys_end, sys_end

        keep_head = 0 if aggressive else min(self.protect_first_n, max(0, non_sys - 2))
        head_end = sys_end + keep_head
        # Do not include an old summary row in the protected head — let it fold into middle!
        while head_end > sys_end and _is_summary_message(messages[head_end - 1]):
            head_end -= 1
        head_end = _align_boundary_forward(messages, head_end, n)
        # If head_end landed right on an assistant(tool_calls), pull its tool results with it or drop it to middle
        if head_end > sys_end:
            prev = messages[head_end - 1]
            if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls"):
                # Advance across its contiguous tool results if there's still room; else back up before it
                after_tools = _align_boundary_forward(messages, head_end, n)
                if after_tools < n - 1:
                    head_end = after_tools
                else:
                    head_end -= 1

        # Compute tail_start by message count AND tail token budget
        min_tail_msgs = 1 if aggressive else max(2, self.protect_last_n)
        tail_by_count = max(head_end, n - min_tail_msgs)

        tail_token_budget = max(1024, int(self.target_tokens * (0.45 if aggressive else 0.65)))
        acc_tokens = 0
        tail_by_tokens = n
        for idx in range(n - 1, head_end - 1, -1):
            msg_toks = estimate_messages_tokens_rough([messages[idx]])
            if tail_by_tokens < n and acc_tokens + msg_toks > tail_token_budget:
                break
            acc_tokens += msg_toks
            tail_by_tokens = idx

        # Pick the smaller (earlier) tail only if it stays within token budget; otherwise honor token budget
        tail_start = max(tail_by_count, tail_by_tokens) if aggressive else min(tail_by_count, tail_by_tokens)
        if estimate_messages_tokens_rough(messages[tail_start:]) > tail_token_budget and tail_by_tokens > tail_start:
            tail_start = tail_by_tokens

        # Always try to preserve the latest real user prompt in the tail unless doing so breaks budget on aggressive
        latest_user = _find_latest_user_index(messages, start=head_end)
        if latest_user is not None and latest_user < tail_start:
            if not aggressive or estimate_messages_tokens_rough(messages[latest_user:]) <= self.target_tokens:
                tail_start = latest_user

        tail_start = _count_tool_result_group_start(messages, tail_start, head_end)
        if tail_start < head_end:
            head_end = sys_end
            tail_start = _count_tool_result_group_start(messages, tail_start, head_end)

        return sys_end, head_end, tail_start

    # ── Stage 3: Summary generation (AuxiliaryClient + deterministic fallback) ─

    def _summarize_middle(
        self,
        dropped: Sequence[dict[str, Any]],
        *,
        focus_topic: str | None = None,
        bypass_cooldown: bool = False,
    ) -> str:
        self._last_used_fallback = False

        in_cooldown = (
            not bypass_cooldown
            and self._summary_cooldown_until_turn > self._turn_counter
        )
        if self.auxiliary_client is None or in_cooldown:
            self._last_used_fallback = True
            return _build_static_fallback_summary(
                dropped,
                previous_summary=self._previous_summary,
                focus_topic=focus_topic,
                redact=self._redact_secrets,
                extra_secrets=self._extra_secrets,
            )

        transcript = _format_transcript_for_summary(
            dropped,
            redact=self._redact_secrets,
            extra_secrets=self._extra_secrets,
        )
        user_parts: list[str] = []
        if self._previous_summary:
            user_parts.append(
                "Update and consolidate the existing conversation summary below with the newly "
                "compacted turns. Preserve still-relevant details from the prior summary.\n\n"
                f"<previous_summary>\n{self._previous_summary}\n</previous_summary>"
            )
        else:
            user_parts.append("Summarize the compacted conversation turns below.")
        if focus_topic and focus_topic.strip():
            user_parts.append(f"Pay special attention to preserving details relevant to: {focus_topic.strip()}")
        user_parts.append(f"<transcript>\n{transcript}\n</transcript>")

        summary_messages = [
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        try:
            response = self.auxiliary_client.complete(
                "compression",
                summary_messages,
                max_tokens=self.summary_max_tokens,
                temperature=0.2,
                metadata={"dropped_messages": len(dropped)},
            )
            candidate = strip_think_blocks(response.content or "").strip()
            if _is_valid_llm_summary(candidate):
                self._summary_failure_count = 0
                self._summary_cooldown_until_turn = 0
                return candidate
            logger.warning("Auxiliary compression returned empty/invalid summary; using fallback")
        except Exception as exc:
            logger.warning("Auxiliary compression summary failed (%s); using deterministic fallback", exc)

        self._summary_failure_count += 1
        if self._summary_failure_count >= _MAX_SUMMARY_FAILURES_BEFORE_COOLDOWN:
            self._summary_cooldown_until_turn = self._turn_counter + _SUMMARY_COOLDOWN_TURNS
        self._last_used_fallback = True
        return _build_static_fallback_summary(
            dropped,
            previous_summary=self._previous_summary,
            focus_topic=focus_topic,
            redact=self._redact_secrets,
            extra_secrets=self._extra_secrets,
        )

    # ── Stage 4: Hard trim fallback for giant indivisible tail messages ──────

    @staticmethod
    def _trim_text_with_marker(text: str, max_chars: int, label: str) -> str:
        if len(text) <= max_chars:
            return text
        head = int(max_chars * 0.7)
        tail = max(0, max_chars - head - 80)
        return (
            text[:head]
            + f"\n... [{label} trimmed during emergency overflow recovery: {len(text)} chars -> {max_chars}] ...\n"
            + (text[-tail:] if tail > 0 else "")
        )

    def _trim_multimodal_content(self, blocks: list[Any], *, max_chars: int, label: str) -> list[Any]:
        """Trim oversized text/binary blocks inside a multimodal content list."""
        remaining = max_chars
        trimmed_blocks: list[Any] = []
        for blk in blocks:
            if not isinstance(blk, dict):
                s = str(blk)
                if len(s) > remaining:
                    s = self._trim_text_with_marker(s, max(256, remaining), label)
                remaining = max(0, remaining - len(s))
                trimmed_blocks.append(s)
                continue
            b = copy.deepcopy(blk)
            btype = b.get("type")
            if isinstance(b.get("text"), str):
                txt = b["text"]
                if len(txt) > remaining:
                    b["text"] = self._trim_text_with_marker(txt, max(256, remaining), label)
                remaining = max(0, remaining - len(b["text"]))
                trimmed_blocks.append(b)
                continue
            # Oversized inline media / binary / data-URI payloads during emergency overflow
            serialized_len = len(json.dumps(b, default=str))
            if serialized_len > max(remaining, 1024):
                trimmed_blocks.append(
                    {
                        "type": "text",
                        "text": f"[{label} {btype or 'media'} block omitted during emergency overflow recovery ({serialized_len} chars)]",
                    }
                )
            else:
                remaining = max(0, remaining - serialized_len)
                trimmed_blocks.append(b)
        return trimmed_blocks

    def _hard_trim_oversized_tool_outputs(
        self,
        messages: list[dict[str, Any]],
        *,
        max_chars: int = _HARD_TOOL_RESULT_CAP_CHARS,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                out.append(msg)
                continue
            cloned = dict(msg)
            role = cloned.get("role")
            content = cloned.get("content")
            if role in ("tool", "user"):
                label = "Tool output" if role == "tool" else "User message"
                # Allow slightly larger cap on user messages unless overflowing badly
                cap = max_chars if role == "tool" else max(max_chars, int(max_chars * 1.5))
                if isinstance(content, str) and len(content) > cap:
                    cloned["content"] = self._trim_text_with_marker(content, cap, label)
                elif isinstance(content, list):
                    raw_size = len(json.dumps(content, default=str))
                    if raw_size > cap:
                        cloned["content"] = self._trim_multimodal_content(content, max_chars=cap, label=label)
            out.append(cloned)
        return out

    # ── Main entry point ─────────────────────────────────────────────────────

    def compress(
        self,
        messages: list[dict[str, Any]],
        *,
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
        todo_injection: str | None = None,
    ) -> list[dict[str, Any]]:
        """Compact ``messages`` into a valid, tool-pair-safe conversation history."""
        if not messages:
            return []

        working = copy.deepcopy(messages)
        initial_tokens = current_tokens if (isinstance(current_tokens, int) and current_tokens > 0) else self.estimate_tokens(working)

        # Stage 1: Zero-LLM tool-result pruning first
        if self.prune_tool_results_first and not force:
            pruned, saved = self.prune_tool_results_only(working, current_tokens=initial_tokens)
            if saved > 0:
                working = pruned
                post_prune_tokens = self.estimate_tokens(working)
                if post_prune_tokens < self.threshold_tokens and post_prune_tokens <= max(self.target_tokens, int(self.threshold_tokens * 0.9)):
                    self.compression_count += 1
                    self.last_prompt_tokens = post_prune_tokens
                    return working

        # Stage 2: Select safe split boundaries
        sys_end, head_end, tail_start = self._select_split(working, aggressive=False)
        if tail_start <= head_end and force:
            sys_end, head_end, tail_start = self._select_split(working, aggressive=True)

        if tail_start <= head_end:
            # Nothing splittable in the middle — on forced overflow, trim huge tool outputs in place
            if force:
                trimmed = self._hard_trim_oversized_tool_outputs(working)
                trimmed = sanitize_tool_pairs(trimmed)
                self.compression_count += 1
                self.last_prompt_tokens = self.estimate_tokens(trimmed)
                return trimmed
            return working

        system_msgs = working[:sys_end]
        head_msgs = working[sys_end:head_end]
        middle_msgs = working[head_end:tail_start]
        tail_msgs = working[tail_start:]

        # Stage 3: Summarize dropped middle turns
        summary_body = self._summarize_middle(
            middle_msgs,
            focus_topic=focus_topic,
            bypass_cooldown=bypass_cooldown,
        )
        self._previous_summary = summary_body
        wrapped_summary = _wrap_summary_block(
            summary_body,
            memory_context=memory_context,
            todo_injection=todo_injection,
        )

        # Stage 4: Role-alternation-safe assembly
        assembled: list[dict[str, Any]] = list(system_msgs)
        assembled.extend(head_msgs)

        summary_row: dict[str, Any] = {
            "role": "user",
            "content": wrapped_summary,
            "metadata": {"is_context_summary": True},
        }
        # Merge into leading user message of tail if tail starts with a user row (prevents user/user clash),
        # or if head ends with a user row, insert a brief assistant ack before the summary.
        if tail_msgs and isinstance(tail_msgs[0], dict) and tail_msgs[0].get("role") == "user":
            first_tail = dict(tail_msgs[0])
            tail_content = first_tail.get("content")
            if isinstance(tail_content, str):
                first_tail["content"] = f"{wrapped_summary}\n\n{tail_content}" if tail_content.strip() else wrapped_summary
                tail_msgs = [first_tail, *tail_msgs[1:]]
            elif isinstance(tail_content, list):
                first_tail["content"] = [{"type": "text", "text": wrapped_summary}, *tail_content]
                tail_msgs = [first_tail, *tail_msgs[1:]]
            else:
                assembled.append(summary_row)
        else:
            if assembled and assembled[-1].get("role") == "user":
                assembled.append(
                    {
                        "role": "assistant",
                        "content": "Understood — continuing from compacted context.",
                    }
                )
            assembled.append(summary_row)
            if tail_msgs and isinstance(tail_msgs[0], dict) and tail_msgs[0].get("role") != "assistant":
                assembled.append(
                    {
                        "role": "assistant",
                        "content": "Context summary noted.",
                    }
                )

        assembled.extend(tail_msgs)

        # Enforce strict invariants: never return orphaned tool calls/results or broken alternation
        assembled = sanitize_tool_pairs(assembled)

        # If forced overflow and still above context length, trim huge tail tool outputs too
        if force and self.estimate_tokens(assembled) >= self.context_length:
            assembled = self._hard_trim_oversized_tool_outputs(assembled)
            assembled = sanitize_tool_pairs(assembled)

        self.compression_count += 1
        self.last_prompt_tokens = self.estimate_tokens(assembled)
        return assembled

    def clone_for_agent(self) -> ContextCompressor:
        return ContextCompressor(
            config=self.config,
            model=self.model,
            provider=self.provider,
            context_length=self.context_length,
            auxiliary_client=self.auxiliary_client,
            redact_secrets=self._redact_secrets,
            extra_secrets=self._extra_secrets,
        )


__all__ = [
    "ContextCompressor",
    "SUMMARY_END_MARKER",
    "SUMMARY_PREFIX",
]
