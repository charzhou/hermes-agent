"""Battle-tested synchronous agent turn loop for ``hermes-core``.

Implements the full Hermes turn lifecycle with zero process-global state:
1. Preflight: bind :class:`RunContext`, initialize byte-stable system prompt
   (built once at session start), repair caller history, fire ``pre_llm_call``
   hooks, persist user message, emit ``TURN_START``.
2. Iteration loop (bounded by shared :class:`IterationBudget` + 1 grace call):
   - Interrupt check + ``ITERATION_START``.
   - Proactive context compression (``ContextEngine.should_compress`` ->
     ``compress`` -> system-prompt refresh ONLY at compression boundary ->
     ``SessionStore.update_messages``).
   - Wire request assembly (``prepare_messages``, canonical tool calls,
     surrogate sanitization, Anthropic/OpenAI prompt caching).
   - Resilient API call with jittered backoff retries, ``fallback_providers``
     failover, provider-overflow auto-compaction & retry, output-cap clamping,
     and streaming ``TEXT_DELTA`` / ``THINKING_DELTA`` event emission.
   - Token usage accounting + ``USAGE`` event + ``ContextEngine.update_from_response``.
   - Truncation continuation (up to 4x on ``finish_reason="length"``) and
     empty-response recovery.
   - Tool execution round via :class:`ToolExecutor` (parallel batch for
     independent tools, serialized for interactive/barrier tools), emitting
     ``TOOL_CALL_START`` / ``TOOL_CALL_END``, appending ``SubdirectoryHintTracker``
     hints onto tool results (never mutating the system prompt!), and injecting
     any queued ``/steer`` messages right after tool results.
3. Finalizer: clean assistant text, persist transcript & session usage to
   :class:`SessionStore`, fire ``post_llm_call`` hooks, notify
   ``ContextEngine.on_turn_complete``, emit ``TURN_END``, return :class:`TurnResult`.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from hermes_core.agent._transcript import TranscriptIndex, commit_history, load_history, prior_call_ids, should_compress
from hermes_core.agent.compression import ContextCompressor
from hermes_core.agent.iteration_budget import allows_another_model_call
from hermes_core.agent.message_flow import (
    _snapshot_history,
    _wire_messages,
    build_tool_result_message,
    clone_message_for_send,
    close_interrupted_tool_sequence,
    inject_steer_after_tool_results,
    normalize_finish_reason,
    repair_message_sequence,
    strip_internal_markup,
    strip_think_blocks,
    uniquify_tool_call_ids,
)
from hermes_core.agent.prompt_caching import (
    effective_cache_ttl,
    is_one_shot_request,
)
from hermes_core.agent.retry_utils import (
    interruptible_sleep,
    jittered_backoff,
    provider_retry_after_seconds,
)
from hermes_core.config import ProviderConfig
from hermes_core.events import EventCallback, EventType, StreamEvent
from hermes_core.providers.base import LLMResponse, ToolCall
from hermes_core.providers.error_classifier import (
    CONTEXT_PRESSURE_REASONS,
    FailoverReason,
    classify_api_error,
)
from hermes_core.providers.metadata import (
    estimate_request_tokens_rough,
    get_context_length_from_provider_error,
    get_model_context_length,
    is_output_cap_error,
    parse_available_output_tokens_from_error,
)
from hermes_core.runtime.context import InterruptToken, RunContext, bind_run_context
from hermes_core.runtime.protocols import ContextEngine, SessionStore
from hermes_core.runtime.redaction import redact_text

if TYPE_CHECKING:
    from hermes_core.agent.core import AIAgent

logger = logging.getLogger(__name__)

_MAX_OVERFLOW_RECOVERIES_PER_ITER = 2
_MAX_TRUNCATION_CONTINUATIONS = 4
_MAX_EMPTY_RESPONSE_RETRIES = 2
_MAX_PARALLEL_TOOL_WORKERS = 8

# Tools that should execute sequentially (never in parallel with siblings)
_SEQUENTIAL_TOOLS: frozenset[str] = frozenset(
    {
        "clarify",
        "delegate_task",
        "todo_list",
        "memory",
        "skill_manage",
        "write_file",
        "patch",
        "terminal",
        "process_manage",
        "execute_code",
    }
)


@dataclass
class TurnResult:
    """Structured result returned by :meth:`AIAgent.run_conversation` / ``arun_conversation``."""

    final_response: str
    messages: list[dict[str, Any]]
    api_calls: int = 0
    completed: bool = True
    interrupted: bool = False
    failed: bool = False
    error: str | None = None
    failure_reason: str | None = None
    turn_id: str = ""
    session_id: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    compressed: bool = False
    pending_steer: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _empty_usage_totals() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_tokens": 0,
        "reasoning_tokens": 0,
    }


def _accumulate_usage(totals: dict[str, int], delta: Mapping[str, Any]) -> None:
    for key in totals:
        totals[key] += int(delta.get(key, 0) or 0)


def _safe_redact(agent: AIAgent, text: str) -> str:
    if not text or not agent.config.redact_secrets:
        return text
    return redact_text(text, extra_secrets=agent.config.extra_secrets_to_redact)


def _redact_value(agent: AIAgent, value: Any) -> Any:
    """Recursively redact secrets inside structured values (e.g. tool call arguments)."""
    if not agent.config.redact_secrets:
        return value
    if isinstance(value, str):
        return _safe_redact(agent, value)
    if isinstance(value, Mapping):
        return {k: _redact_value(agent, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(agent, v) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(agent, v) for v in value)
    return value


def _sync_provider_block_tool_ids(
    assistant_msg: dict[str, Any],
    unique_tcs: Sequence[Mapping[str, Any]],
) -> None:
    """Keep provider replay blocks aligned with uniquified ``tool_calls`` IDs."""
    ids = [str(tc.get("id") or "") for tc in unique_tcs if isinstance(tc, Mapping)]
    if not ids:
        return
    anth_blocks = assistant_msg.get("anthropic_content_blocks")
    if isinstance(anth_blocks, list):
        tu_idx = 0
        new_anth: list[Any] = []
        for blk in anth_blocks:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                cloned = dict(blk)
                if tu_idx < len(ids) and ids[tu_idx]:
                    cloned["id"] = ids[tu_idx]
                tu_idx += 1
                new_anth.append(cloned)
            else:
                new_anth.append(blk)
        assistant_msg["anthropic_content_blocks"] = new_anth

    google_parts = assistant_msg.get("google_content_parts")
    if isinstance(google_parts, list):
        fc_idx = 0
        new_google: list[Any] = []
        for part in google_parts:
            if isinstance(part, dict):
                fc_key = (
                    "function_call"
                    if isinstance(part.get("function_call"), dict)
                    else ("functionCall" if isinstance(part.get("functionCall"), dict) else None)
                )
                if fc_key is not None:
                    cloned = dict(part)
                    fc = dict(cloned[fc_key])
                    if fc_idx < len(ids) and ids[fc_idx]:
                        fc["id"] = ids[fc_idx]
                    cloned[fc_key] = fc
                    fc_idx += 1
                    new_google.append(cloned)
                    continue
            new_google.append(part)
        assistant_msg["google_content_parts"] = new_google


def _process_pre_llm_hooks(
    agent: AIAgent,
    *,
    turn_id: str,
    user_message: str,
    messages: list[dict[str, Any]],
) -> tuple[str, str | None]:
    """Run ``pre_llm_call`` hooks -> ``(effective_user_message, block_reason)``."""
    if not agent.hook_registry.has_hooks("pre_llm_call"):
        return user_message, None
    results = agent.hook_registry.fire(
        "pre_llm_call",
        session_id=agent.session_id,
        turn_id=turn_id,
        model=agent.config.provider.model,
        user_message=user_message,
        messages=_snapshot_history(messages),
    )
    effective = user_message
    for res in results:
        if not isinstance(res, Mapping):
            continue
        action = str(res.get("action") or "").strip().lower()
        if (
            action in ("block", "deny", "reject")
            or res.get("block") is True
            or res.get("blocked") is True
        ):
            reason = str(
                res.get("message")
                or res.get("reason")
                or res.get("error")
                or "Blocked by pre_llm_call hook."
            )
            return effective, reason
        for ctx_key in ("context", "inject_user_context", "append_context"):
            extra = res.get(ctx_key)
            if isinstance(extra, str) and extra.strip():
                effective = f"{effective}\n\n{extra.strip()}" if effective else extra.strip()
    return effective, None


def _persistence_metadata(agent: AIAgent) -> dict[str, Any]:
    if not agent._persistence_errors:
        return {}
    return {
        "persistence_errors": list(agent._persistence_errors),
        "persisted": False,
        "message_revision": agent._message_revision,
    }


def _persist_message(agent: AIAgent, message: Mapping[str, Any]) -> None:
    if message.get("role") == "system":
        return
    try:
        agent.session_store.append_message(agent.session_id, message)
        if agent._message_revision is not None:
            agent._message_revision += 1
    except Exception as exc:
        agent._record_persistence_error("append_message", exc)


def _sync_session_messages(agent: AIAgent, messages: Sequence[Mapping[str, Any]]) -> bool:
    """Compare-and-swap full transcripts. Appends and usage never replace a snapshot."""
    try:
        non_system = [m for m in messages if m.get("role") != "system"]
        revision = agent._message_revision
        if revision is None:
            agent.session_store.update_messages(agent.session_id, non_system)
        else:
            agent.session_store.update_messages(agent.session_id, non_system, expected_revision=revision)
            agent._message_revision = revision + 1
        return True
    except Exception as exc:
        agent._record_persistence_error("update_messages", exc)
        return False


def _sync_session_usage(agent: AIAgent, delta: Mapping[str, int]) -> None:
    """Settle each received response once, including responses preceding an error or interrupt."""
    if not any(delta.values()):
        return
    try:
        add_usage = getattr(agent.session_store, "add_usage", None)
        if callable(add_usage):
            add_usage(agent.session_id, delta)
        else:
            SessionStore.add_usage(agent.session_store, agent.session_id, delta)
    except Exception as exc:
        agent._record_persistence_error("add_usage", exc)


@dataclass
class _CompressionPlan:
    engine: ContextEngine
    kwargs: dict[str, Any]
    before_count: int
    before_tokens: int
    session_id: str
    revision: int | None
    turn_id: str
    iteration: int
    system_message: str | None
    emit: Callable[[StreamEvent], None]


def _plan_compression(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    *,
    turn_id: str,
    iteration: int,
    emit: Callable[[StreamEvent], None],
    force: bool = False,
    bypass_cooldown: bool = False,
    focus_topic: str | None = None,
    system_message: str | None = None,
) -> _CompressionPlan:
    """Capture all inputs on the owning turn before dispatching slow work."""
    before_count = agent.context_engine.compression_count
    before_msgs = len(messages)
    before_tokens = agent.context_engine.last_prompt_tokens or estimate_request_tokens_rough(messages)

    emit(
        StreamEvent(
            type=EventType.COMPRESSION_START,
            session_id=agent.session_id,
            turn_id=turn_id,
            iteration=iteration,
            data={
                "force": force,
                "message_count": before_msgs,
                "estimated_tokens": before_tokens,
            },
        )
    )

    memory_context = ""
    if agent.memory_store is not None and agent._spawn_depth == 0:
        try:
            memory_context = agent.memory_store.render_for_prompt() or ""
        except Exception:
            memory_context = ""

    todo_injection = None
    if agent._todo_store is not None:
        try:
            todo_injection = agent._todo_store.format_for_injection()
        except Exception:
            todo_injection = None

    compress_kwargs: dict[str, Any] = {
        "current_tokens": before_tokens,
        "focus_topic": focus_topic,
        "force": force,
        "memory_context": memory_context,
    }
    # Pass optional extended kwargs if supported by the engine (e.g. DefaultContextEngine / ContextCompressor)
    import inspect

    try:
        sig_params = inspect.signature(agent.context_engine.compress).parameters
        if "bypass_cooldown" in sig_params:
            compress_kwargs["bypass_cooldown"] = bypass_cooldown
        if "todo_injection" in sig_params:
            compress_kwargs["todo_injection"] = todo_injection
    except (TypeError, ValueError):
        pass

    return _CompressionPlan(
        agent.context_engine,
        compress_kwargs,
        before_count,
        before_tokens,
        agent.session_id,
        agent._message_revision,
        turn_id,
        iteration,
        system_message,
        emit,
    )


def _compression_change(
    agent: AIAgent,
    plan: _CompressionPlan,
    messages: list[dict[str, Any]],
    compressed: list[dict[str, Any]],
) -> bool | None:
    """Validate at the turn boundary before submitting a transcript replacement."""
    if (
        agent.session_id != plan.session_id
        or agent._message_revision != plan.revision
        or (agent._current_turn_id and agent._current_turn_id != plan.turn_id)
        or agent._closed
        or agent.interrupt_token.is_set()
    ):
        plan.emit(
            StreamEvent(
                type=EventType.COMPRESSION_END,
                session_id=plan.session_id,
                turn_id=plan.turn_id,
                iteration=plan.iteration,
                data={"compressed": False, "cancelled": True},
            )
        )
        return None
    return plan.engine.compression_count > plan.before_count or compressed != messages


def _publish_compression(
    agent: AIAgent,
    plan: _CompressionPlan,
    messages: list[dict[str, Any]],
    compressed: list[dict[str, Any]],
    changed: bool,
    saved: bool,
    refreshed_prompt: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    if changed:
        if not saved:
            plan.emit(
                StreamEvent(
                    type=EventType.COMPRESSION_END,
                    session_id=plan.session_id,
                    turn_id=plan.turn_id,
                    iteration=plan.iteration,
                    data={"compressed": False, **_persistence_metadata(agent)},
                )
            )
            return messages, False
        if refreshed_prompt:
            if compressed and compressed[0].get("role") == "system":
                compressed[0] = {"role": "system", "content": refreshed_prompt}
            else:
                compressed.insert(0, {"role": "system", "content": refreshed_prompt})
    plan.emit(
        StreamEvent(
            type=EventType.COMPRESSION_END,
            session_id=plan.session_id,
            turn_id=plan.turn_id,
            iteration=plan.iteration,
            data={
                "compressed": changed,
                "messages_before": len(messages),
                "messages_after": len(compressed),
                "tokens_before": plan.before_tokens,
                "tokens_after": plan.engine.last_prompt_tokens or estimate_request_tokens_rough(compressed),
                "compression_count": plan.engine.compression_count,
            },
        )
    )
    return compressed, changed


def _finish_compression(
    agent: AIAgent,
    plan: _CompressionPlan,
    messages: list[dict[str, Any]],
    compressed: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    changed = _compression_change(agent, plan, messages, compressed)
    if changed is None:
        return messages, False
    saved = not changed or _sync_session_messages(agent, compressed)
    prompt = agent._refresh_system_prompt_after_compression(system_message=plan.system_message) if changed and saved else None
    return _publish_compression(agent, plan, messages, compressed, changed, saved, prompt)


def _perform_compression(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], bool]:
    plan = _plan_compression(agent, messages, **kwargs)
    compressed = plan.engine.compress(messages, **plan.kwargs)
    return _finish_compression(agent, plan, messages, compressed)


def _prepare_wire_request(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    provider_cfg: ProviderConfig,
    prefix: TranscriptIndex | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any], bool, str]:
    """Build a clean, non-mutating wire payload with prompt-cache metadata."""
    ctx_len = agent.context_engine.context_length or get_model_context_length(
        provider_cfg.model,
        provider=provider_cfg.api_mode.value,
        config_context_length=provider_cfg.context_length,
    )
    # Single structural clone when using default pass-through prepare_messages
    if type(agent.context_engine).prepare_messages is ContextEngine.prepare_messages:
        wire_msgs = prefix.prepare(messages) if prefix else _wire_messages(messages)
    else:
        wire_msgs = [clone_message_for_send(m) for m in messages if isinstance(m, dict)]
        wire_msgs = agent.context_engine.prepare_messages(
            wire_msgs,
            conversation_messages=messages,
            budget_tokens=ctx_len,
        )
        wire_msgs = _wire_messages(wire_msgs)

    wire_tools = clone_message_for_send(tools) if tools else None
    extra_body = dict(provider_cfg.extra_body) if provider_cfg.extra_body else {}

    cache_enabled = bool(provider_cfg.prompt_caching) and not is_one_shot_request(wire_msgs, wire_tools)
    cache_ttl = effective_cache_ttl(
        "5m",
        model=provider_cfg.model,
        provider=provider_cfg.api_mode.value,
    )

    return wire_msgs, wire_tools, extra_body, cache_enabled, cache_ttl


def _execute_tool_batch(
    agent: AIAgent,
    tool_calls: Sequence[ToolCall],
    *,
    turn_id: str,
    iteration: int,
    task_id: str,
    emit: Callable[[StreamEvent], None],
    turn_token: InterruptToken,
) -> list[tuple[ToolCall, str, str]]:
    """Execute one round of tool calls (parallel for independent tools, sequential for barriers).

    Returns list of ``(tool_call, output_str, status)`` in the exact original order of ``tool_calls``.
    """
    if not tool_calls:
        return []

    context_engine_tool_names: set[str] = set()
    try:
        for td in agent.context_engine.get_tools() or ():
            if isinstance(td, dict):
                fn = td.get("function") if isinstance(td.get("function"), dict) else td
                tname = fn.get("name")
                if isinstance(tname, str) and tname:
                    context_engine_tool_names.add(tname)
    except Exception:
        pass

    def _run_one(tc: ToolCall) -> tuple[ToolCall, str, str]:
        parsed_args = tc.parse_arguments()
        emit(
            StreamEvent(
                type=EventType.TOOL_CALL_START,
                session_id=agent.session_id,
                turn_id=turn_id,
                iteration=iteration,
                tool_name=tc.name,
                tool_call_id=tc.id,
                data={"arguments": _redact_value(agent, parsed_args)},
            )
        )

        if turn_token.is_set():
            out = json.dumps({"error": "Tool execution interrupted.", "interrupted": True})
            emit(
                StreamEvent(
                    type=EventType.TOOL_CALL_END,
                    session_id=agent.session_id,
                    turn_id=turn_id,
                    iteration=iteration,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    data={"status": "interrupted", "duration_ms": 0.0},
                    error="Tool execution interrupted.",
                )
            )
            return tc, out, "interrupted"

        started = time.monotonic()
        if tc.name in context_engine_tool_names:
            call_ctx = agent._make_tool_context(
                turn_id=turn_id,
                tool_call_id=tc.id,
                task_id=task_id,
                interrupt_token=turn_token,
            )
            ce_args = dict(parsed_args)
            blocked_reason: str | None = None
            if agent.hook_registry.has_hooks("pre_tool_call"):
                for res in agent.hook_registry.fire(
                    "pre_tool_call",
                    tool_name=tc.name,
                    args=ce_args,
                    session_id=agent.session_id,
                    turn_id=turn_id,
                    tool_call_id=tc.id,
                    ctx=call_ctx,
                ):
                    if res is None:
                        continue
                    if not isinstance(res, Mapping):
                        blocked_reason = f"Blocked by pre_tool_call hook (invalid return type: {type(res).__name__})."
                        break
                    action = str(res.get("action") or "").strip().lower()
                    if (
                        action in ("block", "deny", "reject")
                        or res.get("block") is True
                        or res.get("blocked") is True
                    ):
                        blocked_reason = str(
                            res.get("reason")
                            or res.get("message")
                            or res.get("error")
                            or "Blocked by pre_tool_call hook."
                        )
                        break
                    if isinstance(res.get("args"), Mapping):
                        ce_args = dict(res["args"])

            if blocked_reason is not None:
                err_msg = _safe_redact(agent, blocked_reason)
                output = json.dumps({"error": err_msg, "blocked": True})
                status = "blocked"
            else:
                try:
                    raw_out = str(agent.context_engine.handle_tool_call(tc.name, ce_args))
                    output = _safe_redact(agent, raw_out)
                    status = "ok"
                    err_msg = None
                except Exception as exc:
                    err_msg = _safe_redact(agent, f"{type(exc).__name__}: {exc}")
                    output = json.dumps({"error": err_msg})
                    status = "error"
            duration_ms = round((time.monotonic() - started) * 1000.0, 2)
            if agent.hook_registry.has_hooks("post_tool_call"):
                try:
                    agent.hook_registry.fire(
                        "post_tool_call",
                        tool_name=tc.name,
                        args=ce_args,
                        result=output,
                        status=status,
                        error=err_msg,
                        duration_ms=duration_ms,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        tool_call_id=tc.id,
                        ctx=call_ctx,
                    )
                except Exception:
                    logger.debug("post_tool_call hook failed for context_engine tool %s", tc.name, exc_info=True)
        else:
            call_ctx = agent._make_tool_context(
                turn_id=turn_id,
                tool_call_id=tc.id,
                task_id=task_id,
                interrupt_token=turn_token,
            )
            res = agent._tool_executor.execute_detailed(
                tc.name,
                tc.arguments,
                call_ctx,
                catalog=agent._raw_tool_defs,
                search_ledger=agent._search_ledger,
            )
            output = res.output
            status = res.status
            err_msg = res.error
            duration_ms = res.duration_ms

        # Append newly discovered subdirectory hints onto tool result (NEVER mutate system prompt!)
        if agent._subdir_hints is not None and status == "ok":
            try:
                hint_block = agent._subdir_hints.check_tool_call(tc.name, parsed_args)
                if hint_block:
                    output = f"{output}{hint_block}"
            except Exception:
                logger.debug("SubdirectoryHintTracker failed for %s", tc.name, exc_info=True)

        emit(
            StreamEvent(
                type=EventType.TOOL_CALL_END,
                session_id=agent.session_id,
                turn_id=turn_id,
                iteration=iteration,
                tool_name=tc.name,
                tool_call_id=tc.id,
                data={"status": status, "duration_ms": duration_ms},
                error=err_msg,
            )
        )
        return tc, output, status

    if len(tool_calls) == 1:
        return [_run_one(tool_calls[0])]

    # Run sequential if any call is an interactive/barrier tool; otherwise parallelize safely
    has_sequential = any(tc.name in _SEQUENTIAL_TOOLS for tc in tool_calls)
    if has_sequential:
        results: list[tuple[ToolCall, str, str]] = []
        for tc in tool_calls:
            results.append(_run_one(tc))
        return results

    max_workers = min(len(tool_calls), _MAX_PARALLEL_TOOL_WORKERS)
    ordered: dict[int, tuple[ToolCall, str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="hermes-tool",
    ) as pool:
        future_map: dict[concurrent.futures.Future[tuple[ToolCall, str, str]], int] = {}
        for idx, tc in enumerate(tool_calls):
            cv_ctx = contextvars.copy_context()
            fut = pool.submit(cv_ctx.run, _run_one, tc)
            future_map[fut] = idx
        for fut in concurrent.futures.as_completed(future_map):
            idx = future_map[fut]
            try:
                ordered[idx] = fut.result()
            except Exception as exc:
                tc = tool_calls[idx]
                err_txt = _safe_redact(agent, f"Tool '{tc.name}' raised: {type(exc).__name__}: {exc}")
                ordered[idx] = (tc, json.dumps({"error": err_txt}), "error")
    return [ordered[i] for i in range(len(tool_calls))]


def _activate_route(agent: AIAgent, route: ProviderConfig, *, fallback: bool) -> None:
    """Keep model-dependent thresholds aligned with the request being prepared."""
    engine = agent.context_engine
    if isinstance(engine, ContextCompressor):
        engine.provider = route.api_mode.value
    engine.update_model(
        route.model,
        get_model_context_length(
            route.model,
            provider=route.api_mode.value,
            config_context_length=route.context_length,
        ),
    )
    agent._using_fallback = fallback


def _finish_text(response: LLMResponse, text: str, *, merged: bool) -> dict[str, Any]:
    row = response.to_assistant_message()
    row["content"] = text
    row.pop("tool_calls", None)
    if merged:
        # Native blocks belong to the last fragment only. Rebuild the text
        # fields without reusing a provider message ID for modified content.
        if row.get("anthropic_content_blocks"):
            row["anthropic_content_blocks"] = [
                b for b in row["anthropic_content_blocks"] if b.get("type") != "text"
            ] + [{"type": "text", "text": text}]
        if row.get("google_content_parts"):
            row["google_content_parts"] = [
                b for b in row["google_content_parts"] if b.get("thought") or "text" not in b
            ] + [{"text": text}]
        row.pop("codex_message_items", None)
    return row


def _account_response(agent: AIAgent, response: LLMResponse, total: dict[str, int]) -> dict[str, int]:
    delta = response.usage.to_dict()
    if not delta.get("total_tokens"):
        delta["total_tokens"] = delta.get("prompt_tokens", 0) + delta.get("completion_tokens", 0)
    _accumulate_usage(total, delta)
    agent._record_usage(delta)
    return delta


def _publish_usage(
    agent: AIAgent,
    delta: dict[str, int],
    state: dict[str, Any],
    turn_id: str,
    iteration: int,
    emit: Callable[[StreamEvent], None],
) -> None:
    try:
        agent.context_engine.update_from_response(delta)
    except Exception:
        logger.debug("context_engine.update_from_response failed", exc_info=True)
    emit(
        StreamEvent(
            type=EventType.USAGE,
            session_id=agent.session_id,
            turn_id=turn_id,
            iteration=iteration,
            usage=delta,
            data={"model": state["model"], "route_index": state["route_idx"]},
        )
    )


def _record_response(
    agent: AIAgent,
    response: LLMResponse,
    total: dict[str, int],
    state: dict[str, Any],
    turn_id: str,
    iteration: int,
    emit: Callable[[StreamEvent], None],
) -> None:
    delta = _account_response(agent, response, total)
    _sync_session_usage(agent, delta)
    _publish_usage(agent, delta, state, turn_id, iteration, emit)


_GRACE_INSTRUCTION = (
    "[Iteration budget reached. Do not call any more tools. "
    "Provide your concise final summary of progress, completed work, and any remaining next steps.]"
)


@dataclass
class _AttemptEvents:
    """One outgoing request. Late callbacks cannot attach to the next attempt."""

    agent: AIAgent
    turn_id: str
    iteration: int
    number: int
    model: str
    token: InterruptToken
    emit: Callable[[StreamEvent], None]
    sent_delta: bool = False
    active: bool = True
    _metadata: dict[str, Any] | None = field(default=None, init=False)

    def _send(self, kind: EventType, *, text: str | None = None, **data: Any) -> None:
        if not self.active or self.token.is_set() or self.agent._current_turn_id != self.turn_id:
            return
        if text:
            self.sent_delta = True
            if self.agent._unobserved_deltas():
                return
        # StreamEvent detaches data on creation. Build the immutable parts
        # only once per attempt, including when an observer edits its copy.
        if self._metadata is None:
            self._metadata = {"attempt_id": f"{self.turn_id}.{self.iteration}.{self.number}", "model": self.model}
        self.emit(
            StreamEvent(
                type=kind,
                session_id=self.agent.session_id,
                turn_id=self.turn_id,
                iteration=self.iteration,
                text=text,
                data={**self._metadata, **data} if data else self._metadata,
            )
        )

    def reset(self) -> None:
        self._send(EventType.STATUS, phase="stream_reset")

    def text(self, chunk: str) -> None:
        if chunk:
            self._send(EventType.TEXT_DELTA, text=chunk)

    def thinking(self, chunk: str) -> None:
        if chunk:
            self._send(EventType.THINKING_DELTA, text=chunk)

    def tool(self, name: str) -> None:
        if name:
            self._send(EventType.STATUS, phase="tool_call_streaming", tool_name=name)


def _incomplete_turn(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    *,
    final_text: str,
    reason: str,
    finish_reason: str,
    turn_id: str,
    iteration: int,
    api_calls: int,
    turn_usage: dict[str, int],
    did_compress: bool,
    emit: Callable[[StreamEvent], None],
) -> TurnResult:
    with agent._state_lock:
        agent._history = clone_message_for_send(messages)
    error = f"Model returned no complete answer ({reason})."
    emit(
        StreamEvent(
            type=EventType.ERROR,
            session_id=agent.session_id,
            turn_id=turn_id,
            iteration=iteration,
            error=error,
            data={"reason": reason},
        )
    )
    emit(
        StreamEvent(
            type=EventType.TURN_END,
            session_id=agent.session_id,
            turn_id=turn_id,
            iteration=iteration,
            text=final_text,
            usage=turn_usage,
            error=error,
            data={"completed": False, "failed": True, "api_calls": api_calls, "reason": reason},
        )
    )
    return TurnResult(
        final_response=final_text,
        messages=messages,
        api_calls=api_calls,
        completed=False,
        failed=True,
        error=error,
        failure_reason=reason,
        turn_id=turn_id,
        session_id=agent.session_id,
        usage=turn_usage,
        compressed=did_compress,
        pending_steer=agent._drain_pending_steers(),
        metadata={"finish_reason": finish_reason, **_persistence_metadata(agent)},
    )


def _call_model_with_resilience(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    turn_id: str,
    iteration: int,
    emit: Callable[[StreamEvent], None],
    turn_token: InterruptToken,
    system_message: str | None = None,
    state: dict[str, Any],
) -> tuple[LLMResponse | None, list[dict[str, Any]], bool, str | None, str | None]:
    """Execute one model call with retry, provider failover, and overflow compaction.

    Returns ``(response, possibly_updated_messages, did_compress, error_message, failure_reason)``.
    """
    routes: list[ProviderConfig] = [agent.config.provider, *agent.config.fallback_providers]
    route_idx: int = int(state.get("route_idx", 0))
    if route_idx >= len(routes):
        route_idx = 0

    did_compress = False
    role_repairs = 0
    previous: _AttemptEvents | None = None

    while route_idx < len(routes):
        provider_cfg = routes[route_idx]
        client = agent._get_route_client(route_idx, provider_cfg)
        max_attempts = max(1, int(provider_cfg.max_retries) + 1)
        attempt = 0
        # Reset per-route recovery budgets so fallback providers start clean
        clamped_max_tokens: int | None = None
        overflow_recoveries = 0

        while attempt < max_attempts:
            if turn_token.is_set():
                return None, messages, did_compress, turn_token.reason or "Interrupted", "interrupted"

            continuation = state.get("continuation")
            wire_msgs, wire_tools, extra_body, cache_enabled, cache_ttl = _prepare_wire_request(
                agent,
                messages + continuation if continuation else messages,
                tools=tools,
                provider_cfg=provider_cfg,
                prefix=state.get("prefix"),
            )

            if state.get("grace_turn"):
                wire_msgs.append({"role": "user", "content": _GRACE_INSTRUCTION})
                repair_message_sequence(wire_msgs)
            eff_max_tokens = clamped_max_tokens if clamped_max_tokens is not None else provider_cfg.max_output_tokens
            active_model = provider_cfg.model or getattr(client, "model", "")
            callbacks = _AttemptEvents(
                agent, turn_id, iteration, previous.number + 1 if previous else 1, active_model, turn_token, emit
            )
            if previous is not None and previous.sent_delta:
                callbacks.reset()
            previous = callbacks

            try:
                response = client.complete(
                    wire_msgs,
                    tools=wire_tools,
                    model=active_model or None,
                    max_tokens=eff_max_tokens,
                    temperature=provider_cfg.temperature,
                    reasoning_effort=provider_cfg.reasoning_effort,
                    stream=True,
                    on_text_delta=callbacks.text,
                    on_thinking_delta=callbacks.thinking,
                    on_tool_call_start=callbacks.tool,
                    is_interrupted=turn_token.is_set,
                    prompt_cache=cache_enabled,
                    cache_ttl=cache_ttl,
                    static_system_prefix=agent._static_system_prefix or None,
                    session_id=agent.session_id,
                    extra_headers=provider_cfg.default_headers or None,
                    extra_body=extra_body or None,
                    timeout=provider_cfg.request_timeout,
                    stream_stale_timeout=provider_cfg.stream_stale_timeout,
                )
                callbacks.active = False
                state["model"] = response.model or active_model
                state["route_idx"] = route_idx
                return response, messages, did_compress, None, None

            except Exception as exc:
                callbacks.active = False
                if turn_token.is_set():
                    return None, messages, did_compress, turn_token.reason or "Interrupted", "interrupted"

                approx_tokens = estimate_request_tokens_rough(wire_msgs, tools=wire_tools)
                ctx_len = agent.context_engine.context_length or get_model_context_length(
                    active_model,
                    provider=provider_cfg.api_mode.value,
                    config_context_length=provider_cfg.context_length,
                )
                classified = classify_api_error(
                    exc,
                    provider=getattr(client, "provider_name", provider_cfg.api_mode.value),
                    model=active_model,
                    approx_tokens=approx_tokens,
                    context_length=ctx_len,
                    num_messages=len(wire_msgs),
                    base_url=provider_cfg.base_url or "",
                )
                raw_err = str(exc)

                # 1. Output-cap clamp recovery (max_tokens too high for remaining window)
                force_compress_from_output_cap = False
                if is_output_cap_error(raw_err):
                    avail_out = parse_available_output_tokens_from_error(raw_err)
                    if avail_out is not None and avail_out >= 256:
                        if attempt + 1 < max_attempts and (clamped_max_tokens is None or avail_out < clamped_max_tokens):
                            clamped_max_tokens = avail_out
                            attempt += 1
                            continue
                    else:
                        # Remaining window is below minimum useful output (< 256) -> compact instead of spinning
                        force_compress_from_output_cap = True

                # 2. Context overflow / payload too large -> forced compression & retry
                if (
                    (
                        force_compress_from_output_cap
                        or classified.should_compress
                        or classified.reason in CONTEXT_PRESSURE_REASONS
                    )
                    and overflow_recoveries < _MAX_OVERFLOW_RECOVERIES_PER_ITER
                ):
                    overflow_recoveries += 1
                    state.pop("prefix", None)
                    tighter = get_context_length_from_provider_error(raw_err, ctx_len)
                    if tighter is not None:
                        agent.context_engine.update_model(active_model, tighter)
                    messages, compacted = _perform_compression(
                        agent,
                        messages,
                        turn_id=turn_id,
                        iteration=iteration,
                        emit=emit,
                        force=True,
                        bypass_cooldown=True,
                        system_message=system_message,
                    )
                    did_compress = did_compress or compacted
                    clamped_max_tokens = None
                    continue

                # 3. Role alternation / message format repair -> retry once
                if classified.reason is FailoverReason.role_alternation and role_repairs < 1:
                    role_repairs += 1
                    state.pop("prefix", None)
                    repair_message_sequence(messages)
                    continue

                # 4. Retryable transient/rate-limit error on current route
                attempt += 1
                if classified.retryable and attempt < max_attempts:
                    delay = classified.retry_after_seconds or provider_retry_after_seconds(exc)
                    if delay is None or delay <= 0:
                        delay = jittered_backoff(attempt, base_delay=1.0, max_delay=30.0)
                    else:
                        delay = min(float(delay), 60.0)
                    emit(
                        StreamEvent(
                            type=EventType.STATUS,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            data={
                                "phase": "retrying",
                                "attempt": attempt,
                                "delay_seconds": round(delay, 2),
                                "reason": classified.reason.value,
                            },
                        )
                    )
                    if interruptible_sleep(delay, is_interrupted=turn_token.is_set):
                        return None, messages, did_compress, turn_token.reason or "Interrupted", "interrupted"
                    continue

                # 5. Fallback to next configured provider if available
                if route_idx + 1 < len(routes) and (classified.should_fallback or classified.retryable):
                    next_cfg = routes[route_idx + 1]
                    emit(
                        StreamEvent(
                            type=EventType.STATUS,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            data={
                                "phase": "fallback_provider",
                                "from_model": active_model,
                                "to_model": next_cfg.model,
                                "reason": classified.reason.value,
                            },
                        )
                    )
                    state.pop("prefix", None)
                    _activate_route(agent, next_cfg, fallback=True)
                    break

                # Terminal failure on this route with no fallback left
                safe_msg = _safe_redact(agent, classified.message or f"{type(exc).__name__}: {exc}")
                return None, messages, did_compress, safe_msg, classified.reason.value

        route_idx += 1

    return None, messages, did_compress, "All configured providers failed.", "exhausted"


def run_turn_loop(
    agent: AIAgent,
    user_message: str,
    *,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
    system_message: str | None = None,
    task_id: str | None = None,
    event_callback: EventCallback | None = None,
) -> TurnResult:
    """Execute one complete conversational turn on ``agent`` synchronously."""
    turn_id = uuid.uuid4().hex[:12]
    effective_task_id = task_id or agent._task_id or agent.session_id
    agent._current_turn_id = turn_id
    turn_token = agent.interrupt_token.create_child()
    agent._active_turn_token = turn_token

    def _emit(event: StreamEvent) -> None:
        if event.type is EventType.TURN_END and agent._persistence_errors:
            event = replace(event, data={**event.data, **_persistence_metadata(agent)})
        agent._emit_event(event, extra_callback=event_callback)

    run_meta = dict(agent.config.metadata)
    run_meta["task_id"] = effective_task_id
    if agent.config.workspace_dir:
        run_meta["workspace_dir"] = agent.config.workspace_dir
    run_ctx = RunContext(
        session_id=agent.session_id,
        turn_id=turn_id,
        iteration=0,
        interrupt_token=turn_token,
        metadata=run_meta,
        execution_pools=agent.execution_pools,
    )

    turn_usage = _empty_usage_totals()
    api_calls = 0
    did_compress = False
    route_state: dict[str, Any] = {"route_idx": 0}

    with bind_run_context(run_ctx):
        try:
            # 1. Byte-stable system prompt (built once per session; never rebuilt mid-conversation)
            if agent._using_fallback:
                _activate_route(agent, agent.config.provider, fallback=False)
            system_prompt = agent._ensure_system_prompt(system_message=system_message)

            # 2. Load & normalize conversation history without mutating caller's input
            messages = load_history(agent, system_prompt, conversation_history, route_state, asynchronous=False)

            # 3. Pre-LLM hooks (veto or user-message context injection — never mutates system prompt)
            effective_user_msg, block_reason = _process_pre_llm_hooks(
                agent,
                turn_id=turn_id,
                user_message=user_message,
                messages=messages,
            )
            if block_reason is not None:
                _emit(
                    StreamEvent(
                        type=EventType.ERROR,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        error=block_reason,
                        data={"reason": "blocked_by_hook"},
                    )
                )
                _emit(
                    StreamEvent(
                        type=EventType.TURN_END,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        data={"completed": False, "failed": True, "api_calls": 0},
                        error=block_reason,
                    )
                )
                return TurnResult(
                    metadata=_persistence_metadata(agent),
                    final_response="",
                    messages=messages,
                    api_calls=0,
                    completed=False,
                    failed=True,
                    error=block_reason,
                    failure_reason="blocked_by_hook",
                    turn_id=turn_id,
                    session_id=agent.session_id,
                    usage=turn_usage,
                )

            # 4. Append user message & persist (full sync when repair merges rows or history was overridden)
            user_row: dict[str, Any] = {"role": "user", "content": effective_user_msg}
            messages.append(user_row)
            repairs_after_user = 0 if "prefix" in route_state else repair_message_sequence(messages)
            if repairs_after_user > 0 or conversation_history is not None:
                _sync_session_messages(agent, messages)
            else:
                _persist_message(agent, user_row)

            _emit(
                StreamEvent(
                    type=EventType.TURN_START,
                    session_id=agent.session_id,
                    turn_id=turn_id,
                    data={
                        "model": agent.config.provider.model,
                        "message_count": len(messages),
                    },
                )
            )

            # Check immediate pre-turn cancellation before entering API loop
            if turn_token.is_set():
                reason = turn_token.reason or "Interrupted before model call"
                with agent._state_lock:
                    agent._history = _snapshot_history(messages)
                _emit(
                    StreamEvent(
                        type=EventType.TURN_END,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        data={"completed": False, "interrupted": True, "api_calls": 0},
                        error=reason,
                    )
                )
                return TurnResult(
                    metadata=_persistence_metadata(agent),
                    final_response="",
                    messages=messages,
                    api_calls=0,
                    completed=False,
                    interrupted=True,
                    error=reason,
                    failure_reason="interrupted",
                    turn_id=turn_id,
                    session_id=agent.session_id,
                    usage=turn_usage,
                )

            budget = agent.iteration_budget
            max_iter = agent.config.max_iterations
            grace_ready = False
            iteration = 0
            empty_retries = 0
            truncation_continuations = 0
            accumulated_truncation_text = ""

            while allows_another_model_call(
                api_calls,
                max_iter,
                budget,
                grace_call=grace_ready,
            ):
                if turn_token.is_set():
                    close_interrupted_tool_sequence(messages, stopped=True)
                    with agent._state_lock:
                        agent._history = _snapshot_history(messages)
                    _sync_session_messages(agent, messages)
                    reason = turn_token.reason or "Interrupted"
                    _emit(
                        StreamEvent(
                            type=EventType.TURN_END,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            usage=turn_usage,
                            data={"completed": False, "interrupted": True, "api_calls": api_calls},
                            error=reason,
                        )
                    )
                    return TurnResult(
                        metadata=_persistence_metadata(agent),
                        final_response=accumulated_truncation_text,
                        messages=messages,
                        api_calls=api_calls,
                        completed=False,
                        interrupted=True,
                        error=reason,
                        failure_reason="interrupted",
                        turn_id=turn_id,
                        session_id=agent.session_id,
                        usage=turn_usage,
                        compressed=did_compress,
                        pending_steer=agent._drain_pending_steers(),
                    )

                is_grace_turn = api_calls >= max_iter or not budget.consume(1)
                if is_grace_turn and not grace_ready:
                    break
                route_state["grace_turn"] = is_grace_turn
                grace_ready = False

                iteration += 1
                run_ctx.iteration = iteration
                _emit(
                    StreamEvent(
                        type=EventType.ITERATION_START,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        iteration=iteration,
                        data={
                            "grace_turn": is_grace_turn,
                            "budget_used": budget.used,
                            "budget_remaining": budget.remaining,
                        },
                    )
                )

                # Proactive context compression check
                if not is_grace_turn and len(messages) > 2:
                    should_comp = False
                    try:
                        should_comp = should_compress(agent, messages, route_state)
                    except Exception:
                        logger.debug("context_engine.should_compress failed", exc_info=True)
                    if should_comp:
                        route_state.pop("prefix", None)
                        messages, compacted = _perform_compression(
                            agent,
                            messages,
                            turn_id=turn_id,
                            iteration=iteration,
                            emit=_emit,
                            force=False,
                            system_message=system_message,
                        )
                        did_compress = did_compress or compacted

                active_tools = None if is_grace_turn else (agent._active_tool_defs or None)

                response, messages, call_compressed, err_msg, failure_reason = _call_model_with_resilience(
                    agent,
                    messages,
                    tools=active_tools,
                    turn_id=turn_id,
                    iteration=iteration,
                    emit=_emit,
                    turn_token=turn_token,
                    system_message=system_message,
                    state=route_state,
                )
                did_compress = did_compress or call_compressed

                if response is not None:
                    api_calls += 1
                    _record_response(agent, response, turn_usage, route_state, turn_id, iteration, _emit)
                    finish_reason = normalize_finish_reason(response.finish_reason)
                    # Incomplete calls must never reach even custom handlers.
                    if response.has_tool_calls and (is_grace_turn or finish_reason not in {"stop", "tool_calls"}):
                        response = None
                        err_msg = "Tool call did not complete or was returned after the tool budget ended."
                        failure_reason = "incomplete_tool_call"

                if response is None or turn_token.is_set():
                    interrupted_now = failure_reason == "interrupted" or turn_token.is_set()
                    if interrupted_now and not err_msg:
                        err_msg = turn_token.reason or "Interrupted"
                        failure_reason = "interrupted"
                    if interrupted_now:
                        close_interrupted_tool_sequence(messages, stopped=True)
                    with agent._state_lock:
                        agent._history = _snapshot_history(messages)
                    _sync_session_messages(agent, messages)
                    if not interrupted_now:
                        _emit(
                            StreamEvent(
                                type=EventType.ERROR,
                                session_id=agent.session_id,
                                turn_id=turn_id,
                                iteration=iteration,
                                error=err_msg,
                                data={"reason": failure_reason},
                            )
                        )
                    _emit(
                        StreamEvent(
                            type=EventType.TURN_END,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            usage=turn_usage,
                            data={
                                "completed": False,
                                "interrupted": interrupted_now,
                                "failed": not interrupted_now,
                                "api_calls": api_calls,
                            },
                            error=err_msg,
                        )
                    )
                    return TurnResult(
                        metadata=_persistence_metadata(agent),
                        final_response=accumulated_truncation_text,
                        messages=messages,
                        api_calls=api_calls,
                        completed=False,
                        interrupted=interrupted_now,
                        failed=not interrupted_now,
                        error=err_msg,
                        failure_reason=failure_reason,
                        turn_id=turn_id,
                        session_id=agent.session_id,
                        usage=turn_usage,
                        compressed=did_compress,
                        pending_steer=agent._drain_pending_steers(),
                    )

                if response.has_tool_calls:
                    grace_ready = True
                    empty_retries = 0
                    truncation_continuations = 0
                    route_state.pop("continuation", None)
                    accumulated_truncation_text = ""

                    assistant_msg = response.to_assistant_message()
                    # Ensure globally unique, non-empty tool_call IDs across all prior turns & sync provider blocks
                    raw_tcs = assistant_msg.get("tool_calls") or []
                    prior_taken = prior_call_ids(messages, route_state)
                    unique_tcs = uniquify_tool_call_ids(raw_tcs, taken=prior_taken)
                    assistant_msg["tool_calls"] = unique_tcs
                    _sync_provider_block_tool_ids(assistant_msg, unique_tcs)

                    normalized_calls: list[ToolCall] = []
                    for idx, tc_obj in enumerate(response.tool_calls):
                        resolved_id = (
                            str(unique_tcs[idx].get("id") or tc_obj.id)
                            if idx < len(unique_tcs)
                            else tc_obj.id
                        )
                        normalized_calls.append(
                            ToolCall(
                                id=resolved_id,
                                name=tc_obj.name,
                                arguments=tc_obj.arguments,
                                provider_data=tc_obj.provider_data,
                                args_repaired=tc_obj.args_repaired,
                            )
                        )

                    messages.append(assistant_msg)
                    _persist_message(agent, assistant_msg)

                    batch_outcomes = _execute_tool_batch(
                        agent,
                        normalized_calls,
                        turn_id=turn_id,
                        iteration=iteration,
                        task_id=effective_task_id,
                        emit=_emit,
                        turn_token=turn_token,
                    )
                    for tc, out_str, _status in batch_outcomes:
                        tool_row = build_tool_result_message(
                            tool_name=tc.name,
                            content=out_str,
                            tool_call_id=tc.id,
                        )
                        messages.append(tool_row)
                        _persist_message(agent, tool_row)

                    # Inject queued /steer messages right after tool results (never mutating system prompt!)
                    queued_steers = agent._drain_pending_steers()
                    if queued_steers:
                        combined_steer = "\n\n".join(queued_steers)
                        if inject_steer_after_tool_results(messages, combined_steer):
                            if messages and messages[-1].get("role") == "user":
                                _persist_message(agent, messages[-1])
                            _emit(
                                StreamEvent(
                                    type=EventType.STATUS,
                                    session_id=agent.session_id,
                                    turn_id=turn_id,
                                    iteration=iteration,
                                    data={"phase": "steer_injected", "count": len(queued_steers)},
                                )
                            )

                    continue

                # Plain assistant text response
                raw_text = response.content or ""
                unstripped_text = strip_internal_markup(strip_think_blocks(raw_text))
                cleaned_text = unstripped_text.strip()

                # Empty-response recovery
                if not cleaned_text and finish_reason == "stop" and not is_grace_turn and empty_retries < _MAX_EMPTY_RESPONSE_RETRIES:
                    empty_retries += 1
                    api_calls = max(0, api_calls - 1)
                    budget.refund(1)
                    _emit(
                        StreamEvent(
                            type=EventType.STATUS,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            data={"phase": "empty_response_retry", "attempt": empty_retries},
                        )
                    )
                    continue

                # Truncation continuation (finish_reason == "length")
                if (
                    finish_reason == "length"
                    and cleaned_text
                    and not is_grace_turn
                    and truncation_continuations < _MAX_TRUNCATION_CONTINUATIONS
                    and allows_another_model_call(api_calls, max_iter, budget)
                ):
                    truncation_continuations += 1
                    accumulated_truncation_text = (
                        f"{accumulated_truncation_text}{unstripped_text}"
                        if accumulated_truncation_text
                        else unstripped_text
                    )
                    partial_msg = response.to_assistant_message()
                    partial_msg["content"] = cleaned_text
                    cont_msg = {
                        "role": "user",
                        "content": "Your previous response was cut off due to length. Continue directly from where you stopped.",
                    }
                    route_state.setdefault("continuation", []).extend((partial_msg, cont_msg))
                    _emit(
                        StreamEvent(
                            type=EventType.STATUS,
                            session_id=agent.session_id,
                            turn_id=turn_id,
                            iteration=iteration,
                            data={"phase": "truncation_continue", "attempt": truncation_continuations},
                        )
                    )
                    continue

                final_text = (
                    f"{accumulated_truncation_text}{unstripped_text}".strip()
                    if accumulated_truncation_text
                    else cleaned_text
                )
                assistant_final = _finish_text(response, final_text, merged=bool(accumulated_truncation_text))
                incomplete = finish_reason in {"length", "content_filter", "failed", "cancelled", "incomplete"}
                reason = finish_reason if incomplete else ("empty_response" if not cleaned_text else None)
                if reason:
                    if final_text:
                        messages.append(assistant_final)
                        _persist_message(agent, assistant_final)
                    return _incomplete_turn(
                        agent,
                        messages,
                        final_text=final_text,
                        reason=reason,
                        finish_reason=finish_reason,
                        turn_id=turn_id,
                        iteration=iteration,
                        api_calls=api_calls,
                        turn_usage=turn_usage,
                        did_compress=did_compress,
                        emit=_emit,
                    )
                route_state.pop("continuation", None)
                messages.append(assistant_final)
                _persist_message(agent, assistant_final)

                # If a /steer arrived while generating the final answer, honor it if budget allows;
                # otherwise preserve queued steers in TurnResult.pending_steer instead of discarding them.
                can_honor_late_steer = (
                    not is_grace_turn
                    and allows_another_model_call(api_calls, max_iter, budget, grace_call=False)
                )
                if can_honor_late_steer:
                    late_steers = agent._drain_pending_steers()
                    if late_steers:
                        combined = "\n\n".join(late_steers)
                        if inject_steer_after_tool_results(messages, combined):
                            if messages and messages[-1].get("role") == "user":
                                _persist_message(agent, messages[-1])
                            accumulated_truncation_text = ""
                            truncation_continuations = 0
                            continue
                    remaining_steers: list[str] = []
                else:
                    remaining_steers = agent._drain_pending_steers()

                # Finalize turn
                with agent._state_lock:
                    commit_history(agent, messages, route_state, _snapshot_history)

                try:
                    agent.context_engine.on_turn_complete(messages, usage=turn_usage)
                except Exception:
                    logger.debug("context_engine.on_turn_complete failed", exc_info=True)

                if agent.hook_registry.has_hooks("post_llm_call"):
                    agent.hook_registry.fire(
                        "post_llm_call",
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        model=route_state["model"],
                        final_response=final_text,
                        messages=_snapshot_history(messages),
                        usage=dict(turn_usage),
                        api_calls=api_calls,
                        completed=True,
                    )

                _emit(
                    StreamEvent(
                        type=EventType.TURN_END,
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        iteration=iteration,
                        text=final_text,
                        usage=turn_usage,
                        data={
                            "completed": True,
                            "api_calls": api_calls,
                            "compressed": did_compress,
                            "grace_turn": is_grace_turn,
                        },
                    )
                )
                return TurnResult(
                    final_response=final_text,
                    messages=messages,
                    api_calls=api_calls,
                    completed=True,
                    interrupted=False,
                    failed=False,
                    turn_id=turn_id,
                    session_id=agent.session_id,
                    usage=turn_usage,
                    compressed=did_compress,
                    pending_steer=remaining_steers,
                    metadata={
                        "grace_turn": is_grace_turn,
                        "finish_reason": finish_reason,
                        "model": route_state["model"],
                        "route_index": route_state["route_idx"],
                        **_persistence_metadata(agent),
                    },
                )

            # Budget exhausted even after grace turn
            with agent._state_lock:
                agent._history = _snapshot_history(messages)
            exhausted_msg = accumulated_truncation_text or "Iteration budget exhausted before completion."
            _emit(
                StreamEvent(
                    type=EventType.TURN_END,
                    session_id=agent.session_id,
                    turn_id=turn_id,
                    iteration=iteration,
                    text=exhausted_msg,
                    usage=turn_usage,
                    data={"completed": False, "budget_exhausted": True, "api_calls": api_calls},
                )
            )
            return TurnResult(
                metadata=_persistence_metadata(agent),
                final_response=exhausted_msg,
                messages=messages,
                api_calls=api_calls,
                completed=False,
                interrupted=False,
                failed=False,
                failure_reason="budget_exhausted",
                turn_id=turn_id,
                session_id=agent.session_id,
                usage=turn_usage,
                compressed=did_compress,
                pending_steer=agent._drain_pending_steers(),
            )
        finally:
            agent.interrupt_token.detach_child(turn_token)
            agent._active_turn_token = None
            agent._current_turn_id = ""
            # Reset root interrupt token while holding AIAgent._turn_lock so no sibling turn can race
            if agent._spawn_depth == 0:
                agent.interrupt_token.clear()


__all__ = [
    "TurnResult",
    "run_turn_loop",
]
