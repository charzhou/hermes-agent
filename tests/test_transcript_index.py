"""Detached incremental history must match a full rebuild across all turn boundaries."""

from __future__ import annotations

import copy
import json
import random

import pytest
from hermes_core import (
    AgentConfig,
    AIAgent,
    DefaultContextEngine,
    HookRegistry,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ScopedSessionStore,
    SQLiteSessionStore,
    ToolCall,
    ToolRegistry,
    UsageInfo,
)
from hermes_core._accel import HAS_NATIVE, NATIVE
from hermes_core.agent import _transcript, message_flow
from hermes_core.providers import base, metadata
from hermes_core.providers.openai_client import sanitize_chat_messages

_CONFIG = AgentConfig(provider=ProviderConfig(model="test", context_length=128000), session_id="s")


def rows(n=40):
    return [
        {"role": role, "content": f"消息 {i} 😃"}
        for i in range(n // 2) for role in ("user", "assistant")
    ]


class Client(LLMClient):
    provider_name = "mock"
    api_mode = "chat_completions"
    model = "test"

    def __init__(self):
        self.requests = []
        self.answers = []

    def complete(self, messages, **options):
        self.requests.append(copy.deepcopy((messages, options.get("tools"))))
        # Even an adapter which changes its input must not affect future calls.
        messages[0]["content"] = "provider mutation"
        if len(messages) > 2:
            messages[1]["content"] = "provider mutation"
        for row in messages:
            for tc in row.get("tool_calls", ()):
                tc["function"]["arguments"] = "provider mutation"
        if options.get("tools"):
            options["tools"][0].clear()
        if self.answers:
            return self.answers.pop(0)
        return LLMResponse(content="response", usage=UsageInfo(prompt_tokens=13, completion_tokens=4, total_tokens=17))


def _tools():
    registry = ToolRegistry()
    registry.register("read", "test", {"description": "read fixture"}, lambda args: {"ok": True})
    return registry


@pytest.mark.parametrize("use_sqlite", [False, True])
async def test_incremental_matches_uncached_sync_async_across_replay_and_steer(tmp_path, use_sqlite):
    records = []
    for indexed in (True, False):
        db = SQLiteSessionStore(tmp_path / f"{indexed}.db") if use_sqlite else InMemorySessionStore()
        scoped = ScopedSessionStore(db, "tenant")
        history = rows()
        history[0].update(content="local", api_content="visible", _omit="internal")
        history[1]["extra_content"] = {"deep": [{"a": 2**90}]}
        history[2]["content"] = [{"type": "text", "text": "image description"}]
        for row in history:
            row["timestamp"] = 10.0
        scoped.update_messages("s", history)
        client = Client()
        hooks = HookRegistry()

        def hook(messages):
            messages[1]["content"] = "hook mutation"

        hooks.register("pre_llm_call", hook)
        hooks.register("post_llm_call", hook)
        replies = []
        with AIAgent(_CONFIG, session_store=scoped, llm_client=client, tool_registry=_tools(), hook_registry=hooks) as a:
            for i in range(6):
                if not indexed:
                    a._transcript_index = None
                if i in (0, 2, 4):
                    count = 2 if i == 2 else 1
                    client.answers.append(LLMResponse(
                        tool_calls=[ToolCall("same", "read", "{}") for _ in range(count)],
                        finish_reason="tool_calls",
                    ))
                if i == 2:
                    a.steer("follow up")
                result = await a.arun_conversation(f"query {i}") if i % 2 else a.run_conversation(f"query {i}")
                assert result.completed and not result.metadata.get("persistence_errors")
                if indexed and i:
                    assert a._transcript_index is not None and a._transcript_index.wire
                assert result.messages[1]["content"] == "local"
                replies.append(copy.deepcopy((result.messages, result.usage)))
                result.messages[1]["content"] = "caller mutation"
                result.messages[2]["extra_content"]["deep"][0]["a"] = -1
                assert a.history[2]["extra_content"]["deep"][0]["a"] == 2**90
                assert "mutation" not in str(a.history)
            assert all(payload[1]["content"] == "visible" for payload, _ in client.requests)
            ids = [r["tool_call_id"] for r in a.history if r["role"] == "tool"]
            assert len(ids) == len(set(ids)) == 4
            records.append((client.requests, replies, a.history, a.session_usage))
        db.close()
    assert records[0] == records[1]


def test_index_visits_only_completed_suffix_after_initial_scan(monkeypatch):
    client = Client()
    inspected = []
    original = _transcript._already_paired

    def record(batch):
        inspected.append(len(batch))
        return original(batch)

    monkeypatch.setattr(_transcript, "_already_paired", record)
    with AIAgent(_CONFIG, llm_client=client, tool_registry=ToolRegistry()) as agent:
        agent.run_conversation("one", conversation_history=rows(512))
        agent.chat("two")
        agent.chat("three")
        agent.chat("four")
        assert inspected == [515, 2, 2]
        index = agent._transcript_index
        assert index.tokens == metadata.estimate_messages_tokens_rough(agent.history[:-2])
        assert len(index.wire) == len(agent.history) - 2
        assert index.history is agent._history
        assert len(client.requests[-1][0]) == 520
    assert agent._transcript_index is None


@pytest.mark.parametrize("boundary", ["history", "refresh", "model", "reset", "tools", "failure"])
def test_index_invalidates_on_boundaries(boundary):
    client = Client()
    with AIAgent(_CONFIG, llm_client=client, tool_registry=ToolRegistry()) as agent:
        agent.run_conversation("warm", conversation_history=rows())
        agent.chat("warmer")
        old = agent._transcript_index
        assert old and old.wire
        if boundary == "history":
            agent.run_conversation("new", conversation_history=[])
            assert len(client.requests[-1][0]) == 2
        elif boundary == "refresh":
            agent.reconfigure(system_prompt="updated", refresh_prompt=True)
            agent.chat("new")
            assert "updated" in client.requests[-1][0][0]["content"]
        elif boundary == "model":
            agent.reconfigure(provider=ProviderConfig(model="other"))
        elif boundary == "reset":
            agent.reset_session("second")
            agent.chat("hello")
            assert len(client.requests[-1][0]) == 2
        elif boundary == "tools":
            agent.refresh_tools()
        elif boundary == "failure":
            client.answers.append(LLMResponse(content="filtered", finish_reason="content_filter"))
            assert not agent.run_conversation("test").completed
        assert agent._transcript_index is None or agent._transcript_index is not old


def test_incremental_threshold_matches_full_estimate_including_last_actual_usage():
    with AIAgent(_CONFIG, llm_client=Client(), tool_registry=ToolRegistry()) as a:
        a.run_conversation("warm", conversation_history=rows(128))
        state = {}
        working = _transcript.load_history(a, a.system_prompt, None, state, asynchronous=False)
        assert "prefix" in state
        working.append({"role": "user", "content": "工单" * 32})
        estimate = metadata.estimate_messages_tokens_rough(working)
        for last in (0, 11, estimate + 30):
            a.context_engine.last_prompt_tokens = last
            for threshold in (estimate - 1, estimate, estimate + 1, estimate + 29, estimate + 31):
                a.context_engine.threshold_tokens = threshold
                assert _transcript.should_compress(a, working, state) == a.context_engine.should_compress(messages=working)


def test_custom_context_engine_always_receives_full_fresh_history():
    class Custom(DefaultContextEngine):
        def prepare_messages(self, request_messages, **kwargs):
            request_messages[-1]["content"] += " custom"
            return request_messages

    client = Client()
    with AIAgent(_CONFIG, context_engine=Custom(), llm_client=client, tool_registry=ToolRegistry()) as a:
        a.run_conversation("warm", conversation_history=rows())
        a.chat("hi")
        assert a._transcript_index is None
        assert client.requests[-1][0][-1]["content"] == "hi custom"
        assert a.history[-2]["content"] == "hi"


def test_shared_containers_and_custom_values_skip_index():
    row = {"role": "user", "content": "x"}
    assert not _transcript._independent_rows([row, row])
    assert not _transcript._independent_rows([{"nested": object()}])
    cycle = []
    cycle.append(cycle)
    assert not _transcript._independent_rows([{"nested": cycle}])


@pytest.mark.skipif(not HAS_NATIVE, reason="requires native batch functions")
def test_native_batches_match_python_and_preserve_nested_values(monkeypatch):
    rng = random.Random(317)
    text = rows(128)
    for row in text:
        row["content"] = "".join(rng.choices("中🙂한字abcdef\t\n", k=rng.randrange(100)))
    expected = sum(metadata._estimate_message_tokens(m, 0) for m in text)
    assert NATIVE.estimate_text_batch(text) == expected
    assert metadata.estimate_messages_tokens_rough(text, charge_stale_thinking=False) == expected
    rich = rows()
    rich[5]["metadata"] = {"n": 2**90, "sidecar": [{"a": b"abc", "x": "\ud800"}]}
    rich[3]["content"] = [{"type": "image", "data": "abc"}]
    rich[6]["timestamp"] = 0.0
    rich[7]["content"] = None
    rich.append(rich[5])
    assert NATIVE.estimate_text_batch(rich) is None and NATIVE.clean_chat_batch(rich) is None
    actual = NATIVE.clone_message_batch(rich)
    assert actual == rich
    actual[5]["metadata"]["sidecar"][0]["a"] = "changed"
    assert actual[-1] == rich[5] and actual[5] != rich[5]
    assert NATIVE.clone_message_batch([{"v": object()}]) is None
    assert NATIVE.estimate_text_batch([{"role": "user", "content": "x\udcff"}]) is None
    assert NATIVE.clean_chat_batch([{"role": "user", "content": "x\udcff"}]) is None
    assert NATIVE.clean_chat_batch([{"role": "tool", "content": "x"}]) is None
    original = [text, rich, [*text, {"role": "user", "content": "x\ud800"}]]
    fast = [(message_flow._wire_messages(ms), sanitize_chat_messages(ms)) for ms in original]
    for mod in (metadata, message_flow, base):
        monkeypatch.setattr(mod, "_NATIVE", None)
    slow = [(message_flow._wire_messages(ms), sanitize_chat_messages(ms)) for ms in original]
    assert json.dumps(fast, default=str) == json.dumps(slow, default=str)
    assert metadata.estimate_messages_tokens_rough(text) == expected


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_compression_replaces_index_and_rebuilds_wire(asynchronous):
    client = Client()
    with AIAgent(_CONFIG, llm_client=client, tool_registry=ToolRegistry()) as a:
        a.run_conversation("first", conversation_history=rows(128))
        a.chat("index")
        original = a._transcript_index
        assert original and original.tokens
        a.context_engine.threshold_tokens = 1
        a.context_engine.target_tokens = 200

        def compact(messages, **options):
            a.context_engine.compression_count += 1
            return [{"role": "user", "content": "summary"}]

        a.context_engine.compress = compact
        result = await a.arun_conversation("compact") if asynchronous else a.run_conversation("compact")
        assert result.completed and result.compressed
        assert a._transcript_index is None
        a.context_engine.threshold_tokens = 100000
        assert a.chat("next") == "response"
        for payload, _ in client.requests[-2:]:
            assert payload[1]["content"] == "summary"
            assert "消息" not in str(payload)
        assert [row["content"] for row in a.history[1:]] == ["summary", "response", "next", "response"]


async def test_fallback_discards_index_and_binds_current_model_only():
    class Busy(Client):
        fail = False

        def complete(self, messages, **opts):
            if self.fail:
                self.fail = False
                err = RuntimeError("overloaded")
                err.status_code = 503
                raise err
            return super().complete(messages, **opts)

    primary = Busy()
    fallback = Client()
    cfg = AgentConfig(
        provider=ProviderConfig(model="one", max_retries=0),
        fallback_providers=(ProviderConfig(model="two", max_retries=0),),
    )
    async with AIAgent(cfg, llm_client=primary, client_factory=lambda cfg: fallback, tool_registry=ToolRegistry()) as a:
        await a.arun_conversation("warm", conversation_history=rows())
        await a.arun_conversation("hot")
        assert a._transcript_index and a._transcript_index.wire
        primary.fail = True
        assert (await a.arun_conversation("failover")).completed
        assert a._transcript_index is None
        assert len(fallback.requests) == 1 and fallback.requests[0][0][-1]["content"] == "failover"
        assert (await a.arun_conversation("back")).completed
        assert primary.requests[-1][0][-1]["content"] == "back"
        assert primary.requests[-1][0][-3]["content"] == "failover"


def test_prompt_markers_and_api_content_survive_malformed_unicode():
    original = rows()
    original[0]["role"] = "custom\ud800"
    original[3]["content"] = "history"
    original[3]["api_content"] = "wire\ud800"
    original[2]["display_kind"] = "view-only"
    original[4]["content"] = [{"type": "text", "text": "a\ud800", "cache_control": {"type": "ephemeral"}}]
    client = Client()
    with AIAgent(_CONFIG, llm_client=client, tool_registry=ToolRegistry()) as agent:
        agent.run_conversation("hello", conversation_history=original)
        agent.chat("again")
        agent.chat("last")
        assert agent._transcript_index and agent._transcript_index.wire
        assert agent.history[4]["content"] == "history"
        for payload, _ in client.requests:
            assert payload[1]["role"] == "custom\ufffd"
            assert payload[4]["content"] == "wire\ufffd" and "api_content" not in payload[4]
            assert payload[5]["content"][0]["text"] == "a\ufffd"
            assert "display_kind" not in payload[3]


@pytest.mark.skipif(not HAS_NATIVE, reason="requires native schema copy")
def test_native_tool_schemas_match_all_wire_projections(monkeypatch):
    from hermes_core.providers import (
        convert_tools_to_anthropic,
        convert_tools_to_google_genai,
        convert_tools_to_responses,
        sanitize_chat_tools,
    )

    rng = random.Random(51102)
    shared = {"enum": ["x", "y"], "type": "string"}
    for obj in (
        {"anyOf": []}, {"default": {"oneOf": [{"type": "integer"}]}},
        {"default": "x\udfff"}, {"enum": ["\ud800"]}, {"a": shared, "b": shared},
        {"custom": (1, 2)}, {4: "non string"}, {"\ud800": 1},
    ):
        assert NATIVE.copy_clean_schema(obj) is None

    class Custom(dict):
        pass

    assert NATIVE.copy_clean_schema({"a": Custom()}) is None
    assert NATIVE.copy_clean_schema({"plain": "text", "enum": [2**80, None, True, 0.2, "한语"]}) is not None
    tools = []
    for i in range(200):
        item = rng.choice([
            {"type": "string", "description": "描述 😃", "enum": ["a", "b", "c"]},
            {"type": ["integer", "null"], "default": 2**80},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"type": "array", "items": {"type": "number"}, "default": [1, 2, 3]},
            {"type": "string", "description": "lone \udfff"},
            {"type": "object", "properties": {"opt": shared, "other": shared}},
        ])
        params = {"type": "object", "properties": {"item": item}, "required": ["item"]}
        tools.append({"type": "function", "function": {"name": f"read.{i}", "parameters": params}})
    before = copy.deepcopy(tools)
    for convert in (sanitize_chat_tools, convert_tools_to_responses, convert_tools_to_anthropic, convert_tools_to_google_genai):
        fast = convert(tools)
        with monkeypatch.context() as patch:
            patch.setattr(base, "_NATIVE", None)
            assert json.dumps(fast) == json.dumps(convert(tools))
        assert before == tools
        target = fast[0].get("function", fast[0])
        target.get("parameters", target.get("input_schema")).clear()
        assert before == tools


def test_history_snapshot_detaches_nested_rows_and_preserves_graph_aliases():
    batch = rows()
    batch[2]["sidecar"] = [{"bytes": b"raw", "large": 2**128, "text": "\ud800"}]
    if HAS_NATIVE:
        assert NATIVE.snapshot_message_batch(batch) == batch
    detached = message_flow._snapshot_history(batch)
    detached[2]["sidecar"][0].clear()
    assert batch[2]["sidecar"][0]["large"] == 2**128
    batch[1]["nested"] = batch[2]["sidecar"]
    batch[-1] = batch[-3]
    batch[0]["cycle"] = batch
    if HAS_NATIVE:
        assert NATIVE.snapshot_message_batch(batch) is None
    copy_rows = message_flow._snapshot_history(batch)
    assert copy_rows[1]["nested"] is copy_rows[2]["sidecar"] and copy_rows[1]["nested"] is not batch[1]["nested"]
    assert copy_rows[0]["cycle"] is copy_rows
    assert copy_rows[-1] is copy_rows[-3] and copy_rows[-1] is not batch[-1]
