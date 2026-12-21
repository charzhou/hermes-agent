"""Behavioral equivalence checks for the common transcript paths."""

import copy
import itertools

import pytest
from hermes_core import AgentConfig, AIAgent, HookRegistry, LLMClient, LLMResponse, ProviderConfig, ToolRegistry
from hermes_core.agent import message_flow as flow
from hermes_core.agent.prompt_caching import is_one_shot_request
from hermes_core.providers.base import sanitize_surrogates
from hermes_core.providers.metadata import estimate_messages_tokens_rough, estimate_tokens_rough


def test_history_copy_preserves_nested_aliases_and_isolation():
    row = {"role": "user", "content": "hello"}
    sidecar = {"role": "assistant", "content": [{"type": "text", "text": "ok"}], "extra": [row]}
    original = [row, sidecar, row, sidecar]
    snapshot = flow._snapshot_history(original)
    assert snapshot == copy.deepcopy(original)
    assert snapshot[0] is snapshot[2] is snapshot[1]["extra"][0]
    assert snapshot[1] is snapshot[3]
    snapshot[0]["content"] = "changed"
    snapshot[1]["content"][0]["text"] = "changed"
    assert row["content"] == "hello"
    assert sidecar["content"][0]["text"] == "ok"
    reverse = flow._snapshot_history([sidecar, row])
    assert reverse[0]["extra"][0] is reverse[1]


def test_history_copy_detaches_string_subclass_attributes():
    class Key(str):
        pass

    key = Key("role")
    key.metadata = []
    row = {key: "user", "content": "text"}
    cloned = flow._snapshot_history([row])
    next(iter(cloned[0])).metadata.append(1)
    assert key.metadata == []


def test_common_pairs_match_every_ordered_repair_pass(monkeypatch):
    candidates = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
        {"role": "assistant", "tool_calls": [{"id": "abc"}]},
        {"role": "tool", "tool_call_id": "abc", "content": "result"},
        {"role": "system", "content": "prefix"},
    ]
    fast = flow._already_paired
    monkeypatch.setattr(flow, "_already_paired", lambda _: False)
    hits = 0
    for seq in itertools.product(candidates, repeat=5):
        messages = [copy.deepcopy(m) for m in seq]
        if fast(messages):
            hits += 1
            before = copy.deepcopy(messages)
            assert flow.repair_message_sequence(messages) == 0
            assert before == messages
    assert hits > 0


def test_tool_aliases_batch_pruning_and_consecutive_users_keep_original_order():
    messages = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "tool_calls": [{"id": "a|item"}, {"id": "b"}, {"id": "missing"}]},
        {"role": "tool", "tool_call_id": "item", "content": "a"},
        {"role": "tool", "tool_call_id": "b", "content": "b"},
        {"role": "tool", "tool_call_id": "b", "content": "duplicate"},
    ]
    assert flow.repair_message_sequence(messages) == 3
    assert messages[0]["content"] == "first\n\nnext"
    assert messages[1]["tool_calls"] == [{"id": "a|item"}, {"id": "b"}]
    assert [row["content"] for row in messages[2:]] == ["a", "b"]


def test_mixed_wire_rows_match_full_pipeline_and_keep_input_detached():
    rows = [
        {"role": "system", "content": "中文" * 256},
        {"content": "abc\ud800", "role": "user"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "lookup", "function": {"name": "get.data", "arguments": '{"z":2,"a":1}'}},
        ]},
        {"role": "tool", "content": "hidden", "api_content": [{"text": "\udfff"}], "timestamp": 1},
        {"role": "assistant", "content": "ok", "_internal": "private", "tool_calls": []},
    ]
    before = copy.deepcopy(rows)
    expected = [flow.strip_internal_fields(msg) for msg in rows]
    flow.canonicalize_api_tool_calls(expected)
    flow.sanitize_messages_surrogates(expected)
    sent = flow._wire_messages(rows)
    assert sent == expected
    assert [list(m) for m in sent] == [list(m) for m in expected]
    sent[1]["content"] = "changed"
    sent[2]["tool_calls"][0]["function"]["name"] = "other"
    sent[3]["content"][0]["text"] = "other"
    assert rows == before


@pytest.mark.parametrize("size", [0, 63, 64, 65, 8192])
def test_surrogate_replacement_and_token_boundaries(size):
    valid = "中" * size + "🙂e\u0301"
    assert sanitize_surrogates(valid) == valid
    assert sanitize_surrogates(valid + "\ud800\udfff") == valid + "\ufffd\ufffd"
    messages = [{"role": "user", "content": valid}, {"role": "assistant", "content": "ok"}]
    assert estimate_messages_tokens_rough(messages) == sum(
        6 + estimate_tokens_rough(m["role"]) + estimate_tokens_rough(m["content"]) for m in messages
    )


def test_cache_policy_sees_late_markers_and_conversation_roles():
    first = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    assert is_one_shot_request(first)
    assert not is_one_shot_request(first, [{"name": "lookup"}])
    for extra in (
        {"role": "system", "content": [{"type": "text", "cache_control": {}}]},
        {"role": "user"}, {"role": "assistant"}, {"role": "tool"},
    ):
        assert not is_one_shot_request([*first, extra])


class MutatingClient(LLMClient):
    model = "demo"
    provider_name = "offline"
    api_mode = "chat_completions"

    def complete(self, messages, **kwargs):
        assert messages[1]["content"] == "original"
        messages[1]["content"] = "edited by provider"
        return LLMResponse(content="ok")


@pytest.mark.parametrize("use_async", [False, True])
async def test_hooks_client_result_and_history_keep_separate_rows(use_async):
    hooks = HookRegistry()

    def edit(messages):
        if len(messages) > 1:
            messages[1]["content"] = "edited by hook"

    hooks.register("pre_llm_call", edit)
    hooks.register("post_llm_call", edit)
    config = AgentConfig(provider=ProviderConfig(model="demo"))
    with AIAgent(config, tool_registry=ToolRegistry(), llm_client=MutatingClient(), hook_registry=hooks) as agent:
        for prompt in ("original", "follow-up"):
            result = await agent.arun_conversation(prompt) if use_async else agent.run_conversation(prompt)
            assert result.completed and result.messages[1]["content"] == "original"
            result.messages[1]["content"] = "edited by caller"
            assert agent.history[1]["content"] == "original"
