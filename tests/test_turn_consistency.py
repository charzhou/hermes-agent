"""End-to-end regression checks shared by both turn loops. All providers are offline."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest
from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    DefaultContextEngine,
    EventType,
    HookRegistry,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    SQLiteSessionStore,
    ToolCall,
    ToolRegistry,
    UsageInfo,
)
from hermes_core.providers.anthropic_adapter import convert_messages_to_anthropic
from hermes_core.providers.google_genai_adapter import convert_messages_to_google_genai
from hermes_core.providers.openai_client import convert_messages_to_responses_input


class Script(LLMClient):
    provider_name = "mock"
    api_mode = ApiMode.CHAT_COMPLETIONS
    model = "primary"

    def __init__(self, *responses):
        self.replies = iter(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        if callable(result):
            return result(kwargs)
        return result


USAGE = UsageInfo(prompt_tokens=10, completion_tokens=3, total_tokens=13)
CFG = AgentConfig(provider=ProviderConfig(model="primary", max_retries=0, context_length=32000), session_id="s")
TOOL = LLMResponse(tool_calls=[ToolCall("t", "observe", "{}")], finish_reason="tool_calls", usage=USAGE)
OK = LLMResponse(content="done", usage=USAGE)


def registry():
    reg = ToolRegistry()
    reg.register("observe", "demo", {"name": "observe"}, lambda: "ok")
    return reg


@pytest.fixture(params=["sync", "async"])
def run(request):
    if request.param == "sync":
        return lambda agent: agent.run_conversation("hello")
    return lambda agent: asyncio.run(agent.arun_conversation("hello"))


def test_failed_and_interrupted_usage_settles_once(run):
    store = InMemorySessionStore()
    client = Script(TOOL, ValueError("mock failure"), TOOL, OK)
    with AIAgent(CFG, session_store=store, llm_client=client, tool_registry=registry()) as agent:
        assert run(agent).failed
        assert store.get_session("s").total_tokens == 13

        def on_event(e):
            if e.type == EventType.TOOL_CALL_END:
                agent.interrupt("fixture")

        agent.event_callback = on_event
        assert run(agent).interrupted
        assert store.get_session("s").total_tokens == 26
        agent.event_callback = None
        assert run(agent).completed
        assert store.get_session("s").total_tokens == 39
    with AIAgent(CFG, session_store=store, llm_client=client, tool_registry=registry()) as resumed:
        assert resumed.session_usage["total_tokens"] == 39


def test_store_failure_visible_in_result_and_stream(run):
    class Failing(InMemorySessionStore):
        def append_message(self, *args, **kw):
            raise OSError("fixture")

    events = []
    with AIAgent(
        CFG, llm_client=Script(OK), tool_registry=registry(), session_store=Failing(), event_callback=events.append
    ) as agent:
        result = run(agent)
        assert result.final_response == "done"
        for data in (result.metadata, events[-1].data):
            assert data["persisted"] is False
            assert data["persistence_errors"] == ["append_message: OSError"]


def test_parallel_instances_keep_sqlite_rows_and_counters(tmp_path):
    barrier = threading.Barrier(2)

    def reply(kwargs):
        barrier.wait(4)
        return OK

    db = tmp_path / "sessions.db"
    with SQLiteSessionStore(db) as a, SQLiteSessionStore(db) as b:
        with (
            AIAgent(CFG, llm_client=Script(reply), session_store=a, tool_registry=registry()) as first,
            AIAgent(CFG, llm_client=Script(reply), session_store=b, tool_registry=registry()) as second,
        ):

            async def both():
                return await asyncio.gather(first.arun_conversation("first"), second.arun_conversation("second"))

            assert all(r.completed for r in asyncio.run(both()))
            row = b.get_session("s")
            assert len(row.messages) == 4 and row.total_tokens == 26
            assert {r["content"] for r in row.messages if r["role"] == "user"} == {"first", "second"}
            first.compress_now()
            assert len(a.get_session("s").messages) == 4


async def test_cancelled_compression_cannot_commit_to_later_session():
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    class Slow(DefaultContextEngine):
        def should_compress(self, **kwargs):
            return True

        def compress(self, messages, **kwargs):
            started.set()
            assert release.wait(5)
            self.compression_count += 1
            finished.set()
            return [{"role": "user", "content": "stale"}]

    store = InMemorySessionStore()
    async with AIAgent(
        CFG,
        context_engine=Slow(context_length=32000),
        session_store=store,
        llm_client=Script(OK, OK),
        tool_registry=registry(),
    ) as agent:
        await agent.arun_conversation("old")
        stream = agent.astream("compress")
        try:
            async for event in stream:
                if event.type == EventType.COMPRESSION_START:
                    break
            assert await asyncio.to_thread(started.wait, 2)
            await stream.aclose()
            agent.reset_session("fresh")
            await agent.arun_conversation("new")
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 2)
        assert [m["content"] for m in store.get_session("fresh").messages] == ["new", "done"]
        assert agent.context_engine.compression_count == 0


def test_grace_instruction_does_not_survive_turn(run):
    client = Script(TOOL, OK, OK)
    with AIAgent(replace(CFG, max_iterations=1), llm_client=client, tool_registry=registry()) as agent:
        assert run(agent).completed
        assert run(agent).completed
        assert "Iteration budget reached" in str(client.calls[1][0])
        assert "Iteration budget reached" not in str(client.calls[2][0])
        assert "Iteration budget reached" not in str(agent.history)


@pytest.mark.parametrize("reason,count", [("stop", 3), ("content_filter", 1), ("length", 1)])
def test_empty_or_truncated_reply_never_reports_success(run, reason, count):
    reply = LLMResponse(content="partial" if reason == "length" else "", finish_reason=reason)
    client = Script(*([reply] * 3))
    with AIAgent(replace(CFG, max_iterations=1), llm_client=client, tool_registry=registry()) as agent:
        turn = run(agent)
        assert not turn.completed and turn.failed
        assert turn.failure_reason == ("empty_response" if reason == "stop" else reason)
        assert len(client.calls) == count


def test_truncated_tool_from_custom_client_does_not_run(run):
    seen = []
    reg = registry()
    reg.register("observe", "demo", {"name": "observe"}, lambda: seen.append(True))
    with AIAgent(CFG, llm_client=Script(replace(TOOL, finish_reason="length")), tool_registry=reg) as agent:
        assert run(agent).failure_reason == "incomplete_tool_call"
        assert not seen


def test_replayed_continuation_keeps_entire_answer(run):
    def reply(text, reason):
        return LLMResponse(
            content=text,
            finish_reason=reason,
            provider_data={
                "anthropic_content_blocks": [{"type": "text", "text": text}],
                "google_content_parts": [{"text": text}],
                "codex_message_items": [
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
                ],
            },
        )

    client = Script(reply("one-", "length"), reply("two", "stop"), OK)
    with AIAgent(CFG, llm_client=client, tool_registry=registry()) as agent:
        assert run(agent).final_response == "one-two"
        run(agent)
    for convert in (
        convert_messages_to_anthropic,
        convert_messages_to_google_genai,
        convert_messages_to_responses_input,
    ):
        assert "one-two" in str(convert(client.calls[-1][0])[1])


def test_stream_reset_actual_model_and_recovery_window(run):
    events = []
    models = []
    hooks = HookRegistry()
    hooks.register("post_llm_call", lambda model: models.append(model))

    def fail(kwargs):
        kwargs["on_text_delta"]("partial")
        err = RuntimeError("service unavailable")
        err.status_code = 503
        raise err

    def success(kwargs):
        kwargs["on_text_delta"]("final")
        return LLMResponse(content="final")

    primary = Script(fail, OK)
    backup = Script(success)
    cfg = replace(CFG, fallback_providers=(ProviderConfig(model="backup", max_retries=0, context_length=8192),))
    with AIAgent(
        cfg,
        llm_client=primary,
        client_factory=lambda p: backup,
        hook_registry=hooks,
        event_callback=events.append,
        tool_registry=registry(),
    ) as agent:
        first = run(agent)
        assert first.completed and first.metadata["model"] == "backup"
        assert agent.context_engine.context_length == 8192
        assert run(agent).completed
        assert agent.context_engine.context_length == 32000
    assert models == ["backup", "primary"]
    chunks = [e for e in events if e.type == EventType.TEXT_DELTA or e.data.get("phase") == "stream_reset"]
    assert [e.text for e in chunks] == ["partial", None, "final"]
    assert chunks[0].data["attempt_id"] != chunks[1].data["attempt_id"] == chunks[2].data["attempt_id"]


def test_failed_continuation_keeps_synthetic_instructions_out_of_storage(run):
    partial = LLMResponse(content="prefix", finish_reason="length")
    store = InMemorySessionStore()
    client = Script(partial, ValueError("fixture error"))
    with AIAgent(CFG, llm_client=client, tool_registry=registry(), session_store=store) as agent:
        result = run(agent)
        assert result.failed and result.final_response == "prefix"
        assert "Continue directly" in str(client.calls[1][0])
        assert "Continue directly" not in str(agent.history)
        assert "Continue directly" not in str(store.get_session("s").messages)


def test_failed_append_can_be_repaired_without_replaying_tools(run):
    class Once(InMemorySessionStore):
        fail = True

        def append_message(self, session_id, message):
            if self.fail:
                self.fail = False
                raise OSError("fixture")
            return super().append_message(session_id, message)

    store = Once()
    client = Script(TOOL, OK)
    with AIAgent(CFG, session_store=store, llm_client=client, tool_registry=registry()) as agent:
        result = run(agent)
        assert result.completed and not result.metadata["persisted"]
        revision = result.metadata["message_revision"]
        rows = [m for m in result.messages if m["role"] != "system"]
        store.update_messages("s", rows, expected_revision=revision)
        with pytest.raises(RuntimeError, match="revision"):
            store.update_messages("s", rows, expected_revision=revision)
        assert len(client.calls) == 2
        assert len(store.get_session("s").messages) == 4
        assert store.get_session("s").total_tokens == 26
