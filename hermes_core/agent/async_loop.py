"""Native ``async/await`` agent turn loop for high-concurrency ``hermes-core`` deployments.

Executes the exact same turn lifecycle and invariants as :mod:`hermes_core.agent.loop`
directly on the caller's ``asyncio`` event loop without holding an OS thread per
in-flight conversation:
- Awaits :meth:`LLMClient.acomplete` natively on the event loop.
- Awaits :meth:`HookRegistry.afire` and :meth:`ToolExecutor.aexecute_detailed`
  natively (parallel tool rounds via ``asyncio.gather``, barrier tools serialized).
- Emits :class:`StreamEvent` directly without cross-thread hop latency.
- Propagates ``asyncio.CancelledError`` cleanly into ``InterruptToken``.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from hermes_core.agent._transcript import commit_history, load_history, prior_call_ids, should_compress
from hermes_core.agent.compression import ContextCompressor
from hermes_core.agent.iteration_budget import allows_another_model_call
from hermes_core.agent.loop import (
    _GRACE_INSTRUCTION,
    _MAX_EMPTY_RESPONSE_RETRIES,
    _MAX_OVERFLOW_RECOVERIES_PER_ITER,
    _MAX_PARALLEL_TOOL_WORKERS,
    _MAX_TRUNCATION_CONTINUATIONS,
    _SEQUENTIAL_TOOLS,
    TurnResult,
    _account_response,
    _activate_route,
    _AttemptEvents,
    _compression_change,
    _CompressionPlan,
    _empty_usage_totals,
    _finish_text,
    _incomplete_turn,
    _persist_message,
    _persistence_metadata,
    _plan_compression,
    _prepare_wire_request,
    _publish_compression,
    _publish_usage,
    _redact_value,
    _safe_redact,
    _sync_provider_block_tool_ids,
    _sync_session_messages,
    _sync_session_usage,
)
from hermes_core.agent.message_flow import (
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
from hermes_core.agent.retry_utils import (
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
from hermes_core.runtime.execution import WorkInterrupted, drain_on_cancel, run_blocking, run_storage
from hermes_core.runtime.fast_json import fast_dumps

if TYPE_CHECKING:
    from hermes_core.agent.core import AIAgent

logger = logging.getLogger(__name__)


async def _aperform_compression(
    agent: AIAgent,
    messages: list[dict[str, Any]],
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], bool]:
    plan = _plan_compression(agent, messages, **kwargs)
    engine = agent.context_engine
    # Compression mutates the default engine's counters and summary even if
    # the awaiting task is cancelled. Isolate that state until the await returns.
    if isinstance(engine, ContextCompressor):
        plan.engine = copy.copy(engine)
    try:
        compressed = await run_blocking("model", plan.engine.compress, messages, **plan.kwargs)
    except (asyncio.CancelledError, WorkInterrupted) as exc:
        plan.emit(
            StreamEvent(
                type=EventType.COMPRESSION_END,
                session_id=plan.session_id,
                turn_id=plan.turn_id,
                iteration=plan.iteration,
                data={"compressed": False, "cancelled": True},
            )
        )
        if isinstance(exc, WorkInterrupted):
            return messages, False
        raise
    commit = _acommit_compression(agent, plan, messages, compressed, engine)
    if agent.execution_pools is not None and agent.execution_pools.storage is not None:
        # The replacement, prompt refresh, counters and event form one
        # publication boundary even if the waiting task is cancelled.
        return await drain_on_cancel(asyncio.create_task(commit))
    return await commit


async def _acommit_compression(
    agent: AIAgent,
    plan: _CompressionPlan,
    messages: list[dict[str, Any]],
    compressed: list[dict[str, Any]],
    engine: Any,
) -> tuple[list[dict[str, Any]], bool]:
    changed = _compression_change(agent, plan, messages, compressed)
    if changed is None:
        return messages, False
    pools = agent.execution_pools
    saved = not changed or await run_storage(pools, _sync_session_messages, agent, compressed)
    prompt = None
    if changed and saved:
        prompt = agent._refresh_system_prompt_after_compression(system_message=plan.system_message, persist=False)
        await run_storage(pools, agent._save_system_prompt, prompt)
    result, changed = _publish_compression(agent, plan, messages, compressed, changed, saved, prompt)
    if (
        plan.engine is not engine
        and (changed or (not agent.interrupt_token.is_set() and not agent._closed))
        and agent.context_engine is engine
        and agent.session_id == plan.session_id
        and (changed or plan.engine.compression_count == plan.before_count)
    ):
        for key in (
            "compression_count",
            "last_prompt_tokens",
            "_previous_summary",
            "_summary_failure_count",
            "_summary_cooldown_until_turn",
            "_last_used_fallback",
        ):
            setattr(engine, key, getattr(plan.engine, key))
    return result, changed


async def _async_interruptible_sleep(
    seconds: float,
    *,
    is_interrupted: Callable[[], bool],
    poll_interval: float = 0.05,
) -> bool:
    """Sleep up to *seconds* asynchronously, waking promptly if *is_interrupted* becomes True."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if is_interrupted():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return is_interrupted()
        await asyncio.sleep(min(poll_interval, remaining))


async def _aprocess_pre_llm_hooks(
    agent: AIAgent,
    *,
    turn_id: str,
    user_message: str,
    messages: list[dict[str, Any]],
) -> tuple[str, str | None]:
    """Run ``pre_llm_call`` hooks asynchronously -> ``(effective_user_message, block_reason)``."""
    if not agent.hook_registry.has_hooks("pre_llm_call"):
        return user_message, None
    results = await agent.hook_registry.afire(
        "pre_llm_call",
        session_id=agent.session_id,
        turn_id=turn_id,
        model=agent.config.provider.model,
        user_message=user_message,
        messages=clone_message_for_send(messages),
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


async def _aexecute_tool_batch(
    agent: AIAgent,
    tool_calls: Sequence[ToolCall],
    *,
    turn_id: str,
    iteration: int,
    task_id: str,
    emit: Callable[[StreamEvent], None],
    turn_token: InterruptToken,
) -> list[tuple[ToolCall, str, str]]:
    """Execute one round of tool calls natively on the event loop."""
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

    async def _run_one(tc: ToolCall) -> tuple[ToolCall, str, str]:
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
            out = fast_dumps({"error": "Tool execution interrupted.", "interrupted": True})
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
                for res in await agent.hook_registry.afire(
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
                output = fast_dumps({"error": err_msg, "blocked": True})
                status = "blocked"
            else:
                try:
                    raw_out = str(await run_blocking("context_tool", agent.context_engine.handle_tool_call, tc.name, ce_args))
                    output = _safe_redact(agent, raw_out)
                    status = "ok"
                    err_msg = None
                except WorkInterrupted:
                    err_msg = "Tool execution interrupted."
                    output = fast_dumps({"error": err_msg})
                    status = "interrupted"
                except Exception as exc:
                    err_msg = _safe_redact(agent, f"{type(exc).__name__}: {exc}")
                    output = fast_dumps({"error": err_msg})
                    status = "error"
            duration_ms = round((time.monotonic() - started) * 1000.0, 2)
            if agent.hook_registry.has_hooks("post_tool_call"):
                try:
                    await agent.hook_registry.afire(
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
            res = await agent._tool_executor.aexecute_detailed(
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
        return [await _run_one(tool_calls[0])]

    has_sequential = any(tc.name in _SEQUENTIAL_TOOLS for tc in tool_calls)
    if has_sequential:
        results: list[tuple[ToolCall, str, str]] = []
        for tc in tool_calls:
            results.append(await _run_one(tc))
        return results

    capacity = asyncio.Semaphore(_MAX_PARALLEL_TOOL_WORKERS)

    async def _bounded(tc: ToolCall) -> tuple[ToolCall, str, str]:
        async with capacity:
            return await _run_one(tc)

    raw_results = await asyncio.gather(
        *(_bounded(tc) for tc in tool_calls),
        return_exceptions=True,
    )
    ordered: list[tuple[ToolCall, str, str]] = []
    for idx, item in enumerate(raw_results):
        if isinstance(item, BaseException):
            if isinstance(item, asyncio.CancelledError):
                raise item
            tc = tool_calls[idx]
            err_txt = _safe_redact(agent, f"Tool '{tc.name}' raised: {type(item).__name__}: {item}")
            ordered.append((tc, fast_dumps({"error": err_txt}), "error"))
        else:
            ordered.append(item)
    return ordered


async def _acall_model_with_resilience(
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
    """Async counterpart to :func:`_call_model_with_resilience` awaiting ``client.acomplete``."""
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
                response = await client.acomplete(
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

            except asyncio.CancelledError:
                raise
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

                force_compress_from_output_cap = False
                if is_output_cap_error(raw_err):
                    avail_out = parse_available_output_tokens_from_error(raw_err)
                    if avail_out is not None and avail_out >= 256:
                        if attempt + 1 < max_attempts and (clamped_max_tokens is None or avail_out < clamped_max_tokens):
                            clamped_max_tokens = avail_out
                            attempt += 1
                            continue
                    else:
                        force_compress_from_output_cap = True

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
                    messages, compacted = await _aperform_compression(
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

                if classified.reason is FailoverReason.role_alternation and role_repairs < 1:
                    role_repairs += 1
                    state.pop("prefix", None)
                    repair_message_sequence(messages)
                    continue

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
                    if await _async_interruptible_sleep(delay, is_interrupted=turn_token.is_set):
                        return None, messages, did_compress, turn_token.reason or "Interrupted", "interrupted"
                    continue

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

                safe_msg = _safe_redact(agent, classified.message or f"{type(exc).__name__}: {exc}")
                return None, messages, did_compress, safe_msg, classified.reason.value

        route_idx += 1

    return None, messages, did_compress, "All configured providers failed.", "exhausted"


def _persist_tool_results(agent: AIAgent, rows: list[dict[str, Any]]) -> None:
    # All effects have already happened. Do not leave the rest of a completed
    # batch unrecorded when cancellation arrives during the first append.
    for row in rows:
        _persist_message(agent, row)


def _restore_after_cancel(agent: AIAgent) -> None:
    """Reconcile a committed write if cancellation bypassed the normal turn exit."""
    try:
        saved = agent.session_store.get_session(agent.session_id)
        if saved is None or getattr(saved, "message_revision", None) != agent._message_revision:
            # Never adopt another writer's revision during local cancellation.
            return
        history = clone_message_for_send(saved.messages)
        with agent._state_lock:
            agent._history = history
            agent._transcript_index = None
    except Exception as exc:
        agent._record_persistence_error("get_session", exc)


async def arun_turn_loop(
    agent: AIAgent,
    user_message: str,
    *,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
    system_message: str | None = None,
    task_id: str | None = None,
    event_callback: EventCallback | None = None,
) -> TurnResult:
    """Execute one complete conversational turn on ``agent`` natively in ``asyncio``."""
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
    initial_revision = agent._message_revision
    pools = agent.execution_pools
    route_state: dict[str, Any] = {"route_idx": 0}

    with bind_run_context(run_ctx):
        try:
            if agent._using_fallback:
                _activate_route(agent, agent.config.provider, fallback=False)
            fresh_prompt = agent._cached_system_prompt is None
            system_prompt = agent._ensure_system_prompt(system_message=system_message, persist=False)
            if fresh_prompt:
                await run_storage(pools, agent._save_system_prompt, system_prompt)

            messages = load_history(agent, system_prompt, conversation_history, route_state, asynchronous=True)

            effective_user_msg, block_reason = await _aprocess_pre_llm_hooks(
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

            user_row: dict[str, Any] = {"role": "user", "content": effective_user_msg}
            messages.append(user_row)
            repairs_after_user = 0 if "prefix" in route_state else repair_message_sequence(messages)
            if repairs_after_user > 0 or conversation_history is not None:
                await run_storage(pools, _sync_session_messages, agent, messages)
            else:
                await run_storage(pools, _persist_message, agent, user_row)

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

            if turn_token.is_set():
                reason = turn_token.reason or "Interrupted before model call"
                with agent._state_lock:
                    agent._history = clone_message_for_send(messages)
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
                        agent._history = clone_message_for_send(messages)
                    await run_storage(pools, _sync_session_messages, agent, messages)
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

                if not is_grace_turn and len(messages) > 2:
                    should_comp = False
                    try:
                        should_comp = should_compress(agent, messages, route_state)
                    except Exception:
                        logger.debug("context_engine.should_compress failed", exc_info=True)
                    if should_comp:
                        route_state.pop("prefix", None)
                        messages, compacted = await _aperform_compression(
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

                response, messages, call_compressed, err_msg, failure_reason = await _acall_model_with_resilience(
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
                    delta = _account_response(agent, response, turn_usage)
                    try:
                        if any(delta.values()):
                            await run_storage(pools, _sync_session_usage, agent, delta)
                    finally:
                        _publish_usage(agent, delta, route_state, turn_id, iteration, _emit)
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
                        agent._history = clone_message_for_send(messages)
                    await run_storage(pools, _sync_session_messages, agent, messages)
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
                    await run_storage(pools, _persist_message, agent, assistant_msg)

                    batch_outcomes = await _aexecute_tool_batch(
                        agent,
                        normalized_calls,
                        turn_id=turn_id,
                        iteration=iteration,
                        task_id=effective_task_id,
                        emit=_emit,
                        turn_token=turn_token,
                    )
                    tool_rows = [
                        build_tool_result_message(tool_name=tc.name, content=out_str, tool_call_id=tc.id)
                        for tc, out_str, _status in batch_outcomes
                    ]
                    messages.extend(tool_rows)
                    await run_storage(pools, _persist_tool_results, agent, tool_rows)

                    queued_steers = agent._drain_pending_steers()
                    if queued_steers:
                        combined_steer = "\n\n".join(queued_steers)
                        if inject_steer_after_tool_results(messages, combined_steer):
                            if messages and messages[-1].get("role") == "user":
                                await run_storage(pools, _persist_message, agent, messages[-1])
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

                raw_text = response.content or ""
                unstripped_text = strip_internal_markup(strip_think_blocks(raw_text))
                cleaned_text = unstripped_text.strip()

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
                        await run_storage(pools, _persist_message, agent, assistant_final)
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
                await run_storage(pools, _persist_message, agent, assistant_final)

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
                                await run_storage(pools, _persist_message, agent, messages[-1])
                            accumulated_truncation_text = ""
                            truncation_continuations = 0
                            continue
                    remaining_steers: list[str] = []
                else:
                    remaining_steers = agent._drain_pending_steers()

                with agent._state_lock:
                    commit_history(agent, messages, route_state, clone_message_for_send)

                try:
                    agent.context_engine.on_turn_complete(messages, usage=turn_usage)
                except Exception:
                    logger.debug("context_engine.on_turn_complete failed", exc_info=True)

                if agent.hook_registry.has_hooks("post_llm_call"):
                    await agent.hook_registry.afire(
                        "post_llm_call",
                        session_id=agent.session_id,
                        turn_id=turn_id,
                        model=route_state["model"],
                        final_response=final_text,
                        messages=clone_message_for_send(messages),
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

            with agent._state_lock:
                agent._history = clone_message_for_send(messages)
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
        except asyncio.CancelledError:
            turn_token.trigger("asyncio task cancelled", hard_cancel=True)
            if (pools is not None and pools.storage is not None
                    and (initial_revision is None or initial_revision != agent._message_revision)):
                # run_storage drains pending writes first. A forced cancellation
                # can land between any such commit and in-memory publication.
                await run_storage(pools, _restore_after_cancel, agent)
            raise
        finally:
            agent.interrupt_token.detach_child(turn_token)
            agent._active_turn_token = None
            agent._current_turn_id = ""
            if agent._spawn_depth == 0:
                agent.interrupt_token.clear()


__all__ = ["arun_turn_loop"]
