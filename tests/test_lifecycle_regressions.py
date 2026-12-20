"""Regression coverage for turn ownership, stream delivery, resumption, and delegation."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ApprovalDecision,
    DefaultContextEngine,
    DelegationConfig,
    EventType,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    SQLiteSessionStore,
    ToolCall,
    ToolRegistry,
    UsageInfo,
)
from hermes_core.agent.subagents import DelegationRunner


class Script(LLMClient):
    model = "offline"
    provider_name = "fixture"
    api_mode = "chat_completions"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []
        self.closes = 0

    def complete(self, messages, **options):
        self.calls.append((messages, options))
        reply = next(self.responses, LLMResponse(content="ok"))
        if callable(reply):
            return reply(options)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        self.closes += 1


def config(**kwargs):
    return AgentConfig(provider=ProviderConfig(model="offline", max_retries=0, context_length=32000), **kwargs)


def test_close_cancels_inflight_turn_before_dispatch_and_defers_disposal():
    started, release = threading.Event(), threading.Event()
    side_effects = []
    registry = ToolRegistry()
    registry.register("record", "custom", {"name": "record"}, lambda args: side_effects.append(args))

    def delayed_response(options):
        started.set()
        assert release.wait(3)
        assert options["is_interrupted"]()
        return LLMResponse(tool_calls=[ToolCall("t", "record")])

    client = Script(delayed_response)
    agent = AIAgent(config(), client_factory=lambda cfg: client, tool_registry=registry)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(agent.run_conversation, "start")
        try:
            assert started.wait(2)
            agent.close()
            assert client.closes == 0
        finally:
            release.set()
        assert first.result(timeout=2).interrupted
    agent.close()
    assert client.closes == 1
    assert not side_effects and len(client.calls) == 1
    with pytest.raises(RuntimeError, match="closed"):
        agent.run_conversation("again")


def test_close_from_callback_does_not_join_itself():
    client = Script()
    agent = AIAgent(config(), llm_client=client, tool_registry=ToolRegistry())

    def close_on_start(event):
        if event.type == EventType.TURN_START:
            agent.close()

    turn = agent.run_conversation("close now", event_callback=close_on_start)
    assert turn.interrupted and not client.calls
    assert client.closes == 0  # borrowed client


@pytest.mark.parametrize("already_started", [True, False])
def test_closing_at_turn_end_only_affects_own_turn(already_started):
    async def scenario():
        started, release = threading.Event(), threading.Event()

        def delayed(options):
            started.set()
            assert release.wait(3)
            return LLMResponse(content="second")

        client = Script(LLMResponse(content="first"), delayed)
        async with AIAgent(config(), llm_client=client, tool_registry=ToolRegistry()) as agent:
            stream = agent.astream("first")
            async for event in stream:
                if event.type == EventType.TURN_END:
                    break
            if already_started:
                task = asyncio.create_task(agent.arun_conversation("second"))
                assert await asyncio.to_thread(started.wait, 2)
            try:
                await stream.aclose()
            finally:
                release.set()
            turn = await task if already_started else await agent.arun_conversation("second")
            assert turn.completed and turn.final_response == "second"
            assert len(client.calls) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("threaded", [True, False])
def test_stream_preserves_burst_order_even_before_first_consumer_tick(threaded):
    def burst(options):
        for i in range(1500):
            options["on_text_delta"](str(i))
        return LLMResponse(content="done")

    class Burst(Script):
        async def acomplete(self, messages, **options):
            if threaded:
                return await super().acomplete(messages, **options)
            return self.complete(messages, **options)

    async def scenario():
        observed = []
        async with AIAgent(config(), llm_client=Burst(burst), tool_registry=ToolRegistry()) as agent:
            events = [event async for event in agent.astream("burst", event_callback=observed.append)]
        assert observed == events
        assert events[0].type == EventType.TURN_START and events[-1].type == EventType.TURN_END
        assert [e.text for e in events if e.type == EventType.TEXT_DELTA] == [str(i) for i in range(1500)]

    asyncio.run(scenario())


def test_stream_receives_gate_and_delegation_events_once_with_turn_id(tmp_path):
    async def scenario():
        instance, single = [], []
        client = Script(
            LLMResponse(
                tool_calls=[
                    ToolCall("ask", "clarify", '{"question":"color?"}'),
                    ToolCall("review", "execute_code", '{"code":"print(1)"}'),
                    ToolCall("task", "delegate_task", '{"goal":"reply"}'),
                ]
            ),
            LLMResponse(content="child reply"),
            LLMResponse(content="parent reply"),
        )
        async with AIAgent(
            config(workspace_dir=str(tmp_path)),
            llm_client=client,
            event_callback=instance.append,
            approval_handler=lambda req: ApprovalDecision.deny("fixture"),
            clarify_handler=lambda req: "blue",
        ) as agent:
            received = [e async for e in agent.astream("run", event_callback=single.append)]
            assert agent._active_turn_callback is None
            for event_type in (
                EventType.APPROVAL_REQUIRED,
                EventType.CLARIFY_REQUIRED,
                EventType.SUBAGENT_START,
                EventType.SUBAGENT_END,
            ):
                for stream in (received, single, instance):
                    hits = [e for e in stream if e.type == event_type]
                    assert len(hits) == 1
                    assert hits[0].turn_id == received[0].turn_id != ""
                    assert hits[0].session_id == agent.session_id

    asyncio.run(scenario())


def test_invalid_reconfigure_never_replaces_config_or_owned_client():
    client = Script()
    with AIAgent(config(), client_factory=lambda cfg: client, tool_registry=ToolRegistry()) as agent:
        agent.chat("init")
        before = agent.config
        with pytest.raises((TypeError, ValueError)):
            agent.reconfigure(max_iterations=2.5, system_prompt="changed", provider=ProviderConfig(model="other"))
        assert agent.config is before
        assert client.closes == 0
        assert agent.chat("next") == "ok"
        assert len(client.calls) == 2


def test_cancel_queued_reconfiguration():
    async def scenario():
        entered, done = threading.Event(), threading.Event()

        class Watched(AIAgent):
            def reconfigure(self, **kwargs):
                entered.set()
                try:
                    return super().reconfigure(**kwargs)
                finally:
                    done.set()

        async with Watched(config(), llm_client=Script(), tool_registry=ToolRegistry()) as agent:
            before = agent.config
            with agent._turn_lock:
                update = asyncio.create_task(agent.areconfigure(max_iterations=4))
                assert await asyncio.to_thread(entered.wait, 2)
                update.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await update
            assert await asyncio.to_thread(done.wait, 2)
            assert agent.config is before

    asyncio.run(scenario())


@pytest.mark.parametrize("boundary", ["reset", "compression", "explicit"])
def test_tool_catalog_refreshes_at_each_prompt_boundary(boundary):
    with AIAgent(config(), llm_client=Script()) as agent:
        agent.chat("first")
        assert "todo_list" in agent.enabled_tool_names
        agent.reconfigure(disabled_toolsets=("todo",), refresh_prompt=boundary == "explicit")
        if boundary == "reset":
            agent.reset_session()
        elif boundary == "compression":
            agent.compress_now()
        assert "todo_list" not in agent.enabled_tool_names


@pytest.mark.parametrize("sqlite", [True, False])
def test_resume_reconstructs_cumulative_usage_and_session_instructions(sqlite):
    cfg = config(session_id="stored", metadata={"project": "A"})
    usage = UsageInfo(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=107,
        cached_tokens=12,
        cache_creation_tokens=8,
        reasoning_tokens=2,
    )
    client = Script(LLMResponse(content="reply", usage=usage))
    store = SQLiteSessionStore(":memory:") if sqlite else InMemorySessionStore()
    try:
        with AIAgent(cfg, llm_client=client, session_store=store, tool_registry=ToolRegistry()) as first:
            first.chat("first", system_message="Reply in Spanish.")
            first.compress_now()
            old_prompt = first.system_prompt
            assert "Reply in Spanish." in old_prompt
        with AIAgent(cfg, llm_client=Script(), session_store=store, tool_registry=ToolRegistry()) as next_agent:
            assert next_agent.session_usage == usage.to_dict()
            next_agent.compress_now()
            assert next_agent.system_prompt == old_prompt
            assert store.get_session("stored").metadata["project"] == "A"
            next_agent.reset_session("empty")
            assert not any(next_agent.session_usage.values())
            next_agent.reset_session("stored")
            assert next_agent.session_usage == usage.to_dict()
    finally:
        store.close()


def test_detached_compression_preserves_overrides_and_never_mutates_current_session():
    class Custom(DefaultContextEngine):
        def compress(self, messages, **kwargs):
            self.compression_count += 1
            return [{"role": "user", "content": "separate result"}]

    store = InMemorySessionStore()
    with AIAgent(config(), llm_client=Script(), session_store=store, context_engine=Custom()) as agent:
        agent.chat("original", system_message="keep")
        previous = store.get_session(agent.session_id)
        detached = agent.compress_now([{"role": "user", "content": "external"}])
        assert detached == [{"role": "user", "content": "separate result"}]
        assert agent.context_engine.compression_count == 0
        assert store.get_session(agent.session_id) == previous
        assert agent.system_prompt == previous.system_prompt
        assert agent.history[1]["content"] == "original"


@pytest.mark.parametrize("last", [13200, 25000])
def test_context_estimate_uses_latest_response_not_billed_total(last):
    client = Script(
        LLMResponse(tool_calls=[ToolCall("t", "todo_list")], usage=UsageInfo(prompt_tokens=13000, total_tokens=13000)),
        LLMResponse(content="ok", usage=UsageInfo(prompt_tokens=last, total_tokens=last)),
    )
    with AIAgent(config(), llm_client=client) as agent:
        turn = agent.run_conversation("count")
        assert turn.usage["prompt_tokens"] == 13000 + last
        assert agent.context_engine.last_prompt_tokens == last
        assert agent.context_engine.should_compress(messages=agent.history) is (last >= 24000)


@pytest.mark.parametrize("parent_window,child_window", [(128000, 8192), (8192, 128000)])
def test_child_uses_own_context_engine_route_and_closes_owned_auxiliary_once(parent_window, child_window):
    created = []
    primary = Script()
    parent_cfg = ProviderConfig(model="parent", context_length=parent_window)
    child_cfg = ProviderConfig(model="child", context_length=child_window, api_mode=ApiMode.ANTHROPIC)
    cfg = AgentConfig(
        provider=parent_cfg,
        delegation=DelegationConfig(child_provider=child_cfg),
        auxiliary_providers={"compression": ProviderConfig(model="summary")},
    )

    class Observe(AIAgent):
        def _register_active_child(self, child):
            super()._register_active_child(child)
            engine = child.context_engine
            assert engine.model == "child"
            assert engine.provider == ApiMode.ANTHROPIC.value
            assert engine.context_length == child_window
            assert engine.auxiliary_client is child.auxiliary_client
            assert engine.auxiliary_client._session_id == child.session_id
            assert engine.auxiliary_client._interrupt_token is child.interrupt_token
            engine.auxiliary_client.get_client("compression")

    def factory(provider):
        created.append((provider.model, Script()))
        return created[-1][1]

    with Observe(cfg, llm_client=primary, client_factory=factory, tool_registry=ToolRegistry()) as agent:
        result = DelegationRunner(agent)([{"goal": "reply"}])
        assert result["success"]
        assert agent.context_engine.context_length == parent_window
        assert agent.context_engine.model == "parent"
    assert sorted((model, client.closes) for model, client in created) == [("child", 1), ("summary", 1)]
    assert primary.closes == 0


@pytest.mark.parametrize("mode", ["shared_exhausted", "local_exhausted", "error", "invalid", "corrected"])
def test_schema_correction_respects_budgets_and_reports_failure_separately(mode):
    cfg = config(
        max_iterations=1 if mode == "shared_exhausted" else 3,
        delegation=DelegationConfig(child_max_iterations=1 if mode == "local_exhausted" else 3),
    )
    correction = {"corrected": LLMResponse(content='{"ok":true}'), "invalid": LLMResponse(content="invalid again")}.get(
        mode, ValueError("mock correction failure")
    )
    client = Script(LLMResponse(content="initial candidate"), correction)
    with AIAgent(cfg, llm_client=client, tool_registry=ToolRegistry()) as agent:
        result = DelegationRunner(agent)([{"goal": "reply", "output_schema": {"type": "object"}}])
        item = result["results"][0]
        if mode.endswith("exhausted"):
            assert len(client.calls) == 1
            assert agent.iteration_budget.used == 1
            assert not result["success"] and not item["schema_valid"]
            assert item["correction_status"] == "budget_exhausted"
            assert item["summary"] == "initial candidate"
        elif mode == "error":
            assert len(client.calls) == 2
            assert not result["success"] and item["status"] == "failed"
            assert item["summary"] == "initial candidate" and not item["schema_valid"]
            assert "correction failed" in item["error"]
        else:
            assert result["success"] and item["correction_status"] == mode
            assert item["schema_valid"] is (mode == "corrected")
