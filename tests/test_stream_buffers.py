"""Replay assembly must preserve live callbacks, signatures and stream boundaries."""

from types import SimpleNamespace

import pytest
from hermes_core.providers.anthropic_adapter import stream_anthropic_with_callbacks
from hermes_core.providers.base import EmptyStreamError, StreamCallbacks
from hermes_core.providers.google_genai_adapter import stream_google_genai_with_callbacks


def _anthropic(events, callbacks):
    sdk = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: iter(events)))
    return stream_anthropic_with_callbacks(sdk, {}, callbacks=callbacks, route_key="route")


def _gemini(events, callbacks):
    sdk = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **kwargs: iter(events)))
    return stream_google_genai_with_callbacks(sdk, model="gemini", contents=[], config=None, callbacks=callbacks)


def _start(index, **block):
    return {"type": "content_block_start", "index": index, "content_block": block}


def _delta(index, key, value):
    return {"type": "content_block_delta", "index": index, "delta": {"type": f"{key}_delta", key: value}}


def _chunk(*parts, finish=None):
    return {"candidates": [{"content": {"parts": list(parts)}, "finish_reason": finish}]}


def test_anthropic_replay_tracks_block_indices_and_initial_values():
    events = [
        _start(0, type="thinking", thinking="a", signature="s"),
        _delta(0, "thinking", "b"),
        _delta(0, "signature", "1"),
        _delta(0, "signature", "2"),
        _start(1, type="text", text="答"),
        _delta(1, "text", "案"),
        _start(2, type="text", text=""),
        _start(3, type="text", text="!"),
        {"type": "message_stop"},
    ]
    seen = []
    result = _anthropic(
        events,
        StreamCallbacks(
            on_first_delta=lambda: seen.append("first"),
            on_text_delta=seen.append,
            on_thinking_delta=seen.append,
        ),
    )
    assert seen == ["first", "a", "b", "答", "案", "!"]
    assert result.content == "答案!" and result.reasoning == "ab"
    assert result.anthropic_content_blocks == [
        {"type": "thinking", "thinking": "ab", "signature": "s12", "_route_key": "route"},
        {"type": "text", "text": "答案"},
        {"type": "text", "text": "!"},
    ]


def test_gemini_merges_only_adjacent_unsigned_runs_of_the_same_kind():
    function = {"name": "read", "id": "call-1", "args": {"n": 1}}
    events = [
        _chunk({"text": "a", "thought": True}, {"text": "b", "thought": True}),
        _chunk({"text": "1"}, {"text": "2"}),
        _chunk({"text": "3"}, {"text": "", "thought_signature": "opaque"}, {"text": "4"}),
        _chunk({"function_call": function}, {"text": "5"}, {"text": "6"}, finish="STOP"),
    ]
    seen = []
    result = _gemini(
        events,
        StreamCallbacks(
            on_text_delta=seen.append,
            on_thinking_delta=seen.append,
            on_tool_call_start=seen.append,
        ),
    )
    assert seen == ["a", "b", "1", "2", "3", "4", "read", "5", "6"]
    assert result.content == "123456" and result.reasoning == "ab"
    assert result.google_content_parts == [
        {"text": "ab", "thought": True},
        {"text": "123"},
        {"text": "", "thought_signature": "opaque"},
        {"text": "4"},
        {"function_call": function},
        {"text": "56"},
    ]


@pytest.mark.parametrize("provider", [_anthropic, _gemini])
def test_partial_stream_closes_and_only_returns_on_interrupt(provider):
    closed, seen = [], []

    def events():
        try:
            if provider is _anthropic:
                yield _start(0, type="text", text="")
            for value in "abc":
                yield _delta(0, "text", value) if provider is _anthropic else _chunk({"text": value})
        finally:
            closed.append(True)

    with pytest.raises(EmptyStreamError):
        provider(events(), StreamCallbacks())
    response = provider(events(), StreamCallbacks(on_text_delta=seen.append, is_interrupted=lambda: len(seen) == 2))
    assert seen == ["a", "b"]
    assert response.content == "ab"
    parts = response.anthropic_content_blocks if provider is _anthropic else response.google_content_parts
    assert len(parts) == 1 and parts[0]["text"] == "ab"
    assert len(closed) == 2
