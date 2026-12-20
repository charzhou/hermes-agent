"""Offline protocol regressions. SDK tests always use in-process mock transports."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace as NS

import httpx
import pytest
from hermes_core import (
    AgentConfig,
    AIAgent,
    AnthropicClient,
    GoogleGenAIClient,
    OpenAIClient,
    ProviderConfig,
    ToolRegistry,
)
from hermes_core.agent.auxiliary import AuxiliaryClient
from hermes_core.agent.message_flow import build_tool_result_message
from hermes_core.providers import (
    EmptyStreamError,
    FailoverReason,
    InvalidProviderResponseError,
    ProviderStreamError,
    classify_api_error,
    convert_tools_to_google_genai,
    normalize_responses_response,
)

_USER = {"role": "user", "content": "test"}


def _tool(name="record", parameters=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": parameters or {"type": "object", "properties": {"n": {"type": "integer"}}},
        },
    }


def _agent(client, *, registry=None, retries=0):
    provider = ProviderConfig(model=client.model, api_mode=client.api_mode, max_retries=retries)
    return AIAgent(
        AgentConfig(provider=provider),
        llm_client=client,
        tool_registry=registry if registry is not None else ToolRegistry(),
    )


def _chunk(delta, finish=None):
    return {
        "id": "chatcmpl_demo",
        "created": 1700000000,
        "model": "gpt-4o",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _stream(*events):
    body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def _terminal(status="completed", **kwargs):
    return {
        "type": "response." + status,
        "sequence_number": 3,
        "response": {
            "id": "resp_test",
            "model": "gpt-5",
            "object": "response",
            "status": status,
            **kwargs,
        },
    }


def _call(arguments='{"n":1}', **kwargs):
    return {
        "type": "function_call",
        "id": "fc_test",
        "call_id": "c_1",
        "name": "record",
        "arguments": arguments,
        **kwargs,
    }


@pytest.mark.parametrize(
    "mode,event,expected",
    [
        (
            "chat_completions",
            _chunk({"tool_calls": [{"index": 0, "function": {"name": "record", "arguments": '{"n":1'}}]}),
            [],
        ),
        (
            "chat_completions",
            _chunk({"tool_calls": [{"index": 0, "function": {"name": "record", "arguments": '{"n":1}'}}]}, "length"),
            [],
        ),
        (
            "chat_completions",
            _chunk(
                {"tool_calls": [{"index": 0, "function": {"name": "record", "arguments": '{"n":1}'}}]}, "tool_calls"
            ),
            [{"n": 1}],
        ),
        (
            "responses",
            _terminal(
                "incomplete",
                incomplete_details={"reason": "max_output_tokens"},
                output=[_call('{"n":1', status="incomplete")],
            ),
            [],
        ),
        ("responses", _terminal(output=[_call(status="incomplete")]), []),
        ("responses", _terminal(output=[_call(status="completed")]), [{"n": 1}]),
    ],
)
def test_dispatch_requires_complete_call_and_stream(mode, event, expected):
    seen = []
    registry = ToolRegistry()
    registry.register("record", "custom", _tool()["function"], lambda args, ctx: seen.append(args) or {"ok": True})
    final = (
        _chunk({"content": "ok"}, "stop")
        if mode == "chat_completions"
        else _terminal(
            output=[
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
            ]
        )
    )
    events = iter([event, final])
    with httpx.Client(transport=httpx.MockTransport(lambda req: _stream(next(events)))) as http:
        with OpenAIClient(model="gpt-5", api_mode=mode, api_key="offline", http_client=http) as client:
            with _agent(client, registry=registry) as agent:
                result = agent.run_conversation("test")
    assert seen == expected
    assert result.completed is bool(expected)
    if not expected:
        assert result.failure_reason == "incomplete_response"


def test_chat_eof_does_not_finalize_partial_text():
    sdk = NS(chat=NS(completions=NS(create=lambda **kw: iter([_chunk({"content": "unfinished"})]))))
    with pytest.raises(EmptyStreamError):
        OpenAIClient(model="gpt-4o", sdk_client=sdk).complete([_USER])


def test_responses_length_and_refusal():
    response = _terminal("incomplete", incomplete_details={"reason": "max_output_tokens"}, output_text="first")
    result = normalize_responses_response(response["response"])
    assert (result.content, result.finish_reason) == ("first", "length")
    refusal = _terminal(output=[{"type": "message", "content": [{"type": "refusal", "refusal": "denied"}]}])
    result = normalize_responses_response(refusal["response"])
    assert (result.content, result.finish_reason) == ("denied", "content_filter")


@pytest.mark.parametrize("status,code,retry", [("failed", "server_error", True), ("cancelled", None, False)])
def test_responses_failed_terminal_preserves_error(status, code, retry):
    body = _terminal(status, output=[], error={"code": code, "message": "unavailable"} if code else None)["response"]
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body))) as http:
        with OpenAIClient(api_mode="responses", model="gpt-5", api_key="offline", http_client=http) as client:
            with pytest.raises(ProviderStreamError) as caught:
                client.complete([_USER], stream=False)
    assert caught.value.body["error"]["code"] == (code or "cancelled")
    assert classify_api_error(caught.value).retryable is retry


def test_responses_commentary_is_not_final_text_on_real_sdk():
    message = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "phase": "commentary",
        "status": "completed",
        "content": [{"type": "output_text", "text": "progress", "annotations": []}],
    }
    with httpx.Client(transport=httpx.MockTransport(lambda req: _stream(_terminal(output=[message])))) as http:
        with OpenAIClient(api_mode="responses", model="gpt-5", api_key="offline", http_client=http) as client:
            result = client.complete([_USER])
    assert result.content is None
    assert result.reasoning == "progress"


@pytest.mark.parametrize("done", [True, False])
def test_responses_missing_output_uses_only_completed_stream_items(done):
    events = [
        {
            "type": "response.output_item.added",
            "item": _call("", status="in_progress"),
            "output_index": 0,
            "sequence_number": 1,
        }
    ]
    if done:
        events.append(
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_test",
                "output_index": 0,
                "arguments": '{"n":42}',
                "sequence_number": 2,
            }
        )
    events.append(_terminal())
    with httpx.Client(transport=httpx.MockTransport(lambda req: _stream(*events))) as http:
        with OpenAIClient(api_mode="responses", model="gpt-5", api_key="offline", http_client=http) as client:
            if not done:
                with pytest.raises(InvalidProviderResponseError):
                    client.complete([_USER])
                return
            result = client.complete([_USER])
    assert result.tool_calls[0].parse_arguments() == {"n": 42}


@pytest.mark.parametrize("stream", [True, False])
def test_replay_binds_route_and_removes_rejected_items_on_copy(stream):
    first = _terminal(
        output=[
            {"type": "reasoning", "id": "rs_demo", "encrypted_content": "opaque", "summary": []},
            {
                "type": "message",
                "role": "assistant",
                "id": "msg_demo",
                "content": [{"type": "output_text", "text": "answer"}],
            },
            _call(),
        ]
    )
    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) == 2:
            err = RuntimeError("invalid_encrypted_content")
            err.status_code = 400
            raise err
        event = first if len(calls) == 1 else _terminal(output_text="done")
        return iter([event]) if stream else event["response"]

    sdk = NS(responses=NS(create=create))
    route = "https://example.invalid/route-a"
    client = OpenAIClient(model="gpt-5", api_mode="responses", sdk_client=sdk, base_url=route)
    first_reply = client.complete([_USER], stream=stream)
    history = [_USER, first_reply.to_assistant_message(), build_tool_result_message("record", "ok", "c_1")]
    original = copy.deepcopy(history)
    other = OpenAIClient(model="gpt-5", api_mode="responses", base_url="https://example.invalid/route-b")
    other_input = other.build_responses_request_kwargs(history, tools=[_tool()])["input"]
    assert not any(item.get("encrypted_content") for item in other_input)
    assert client.complete(history, tools=[_tool()], stream=stream).content == "done"
    assert calls[1]["input"][1]["encrypted_content"] == "opaque"
    assert calls[2]["input"] == other_input
    assert [item["type"] for item in other_input] == ["message", "message", "function_call", "function_call_output"]
    assert not any("id" in item for item in other_input)
    assert history == original


def test_repeated_invalid_encrypted_content_is_not_retried_by_agent():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        err = RuntimeError("invalid_encrypted_content")
        err.status_code = 400
        raise err

    sdk = NS(responses=NS(create=create))
    history = [
        _USER,
        normalize_responses_response(
            _terminal(
                output=[
                    {"type": "reasoning", "encrypted_content": "opaque"},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
                ]
            )["response"]
        ).to_assistant_message(),
    ]
    with _agent(OpenAIClient(model="gpt-5", api_mode="responses", sdk_client=sdk), retries=2) as agent:
        result = agent.run_conversation("test", conversation_history=history)
    assert result.failure_reason == "invalid_encrypted_content"
    assert len(calls) == 2


@pytest.mark.parametrize("order", [("compression", "curator"), ("curator", "compression")])
def test_auxiliary_route_cache_is_independent_of_task_order(order):
    configs = {
        task: ProviderConfig(
            model="gpt-5", extra_body={"route": {"ids": [task]}}, reasoning_effort=effort, max_output_tokens=cap
        )
        for task, effort, cap in (("compression", "high", 1024), ("curator", "low", 64))
    }
    cfg = AgentConfig(provider=ProviderConfig(model="other"), auxiliary_providers=configs)
    requests = []

    def create(**kw):
        requests.append(kw)
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    def factory(p):
        return OpenAIClient(
            model=p.model,
            sdk_client=NS(chat=NS(completions=NS(create=create))),
            extra_body=p.extra_body,
            reasoning_effort=p.reasoning_effort,
            max_output_tokens=p.max_output_tokens,
        )

    with AuxiliaryClient(cfg, client_factory=factory) as aux:
        for task in order:
            aux.complete_text(task, [_USER])
            sent = requests[-1]
            assert sent["extra_body"] == configs[task].extra_body
            assert sent["reasoning_effort"] == configs[task].reasoning_effort
            assert sent["max_completion_tokens"] == configs[task].max_output_tokens


def test_gemini_resolves_nested_refs_before_validation():
    location = {"type": "object", "properties": {"city": {"type": "string"}}}
    parameters = {
        "type": "object",
        "properties": {"where": {"type": "array", "items": {"$ref": "#/$defs/Location"}}},
        "$defs": {"Location": location},
    }
    tools = [_tool(parameters=parameters)]
    original = copy.deepcopy(tools)
    sent = []

    def send(**kwargs):
        sent.append(kwargs)
        return {"candidates": [{"finish_reason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}

    client = GoogleGenAIClient(model="gemini-2.5-flash", sdk_client=NS(models=NS(generate_content=send)))
    assert client.complete([_USER], tools=tools, stream=False).content == "ok"
    declaration = sent[0]["config"].tools[0].function_declarations[0]
    assert declaration.parameters.properties["where"].items.properties["city"].type.value == "STRING"
    assert tools == original


@pytest.mark.parametrize("ref", ["#/$defs/Missing", "#/$defs/Recursive", "https://example.invalid/schema"])
def test_gemini_reports_unusable_schema_path(ref):
    params = {
        "type": "object",
        "properties": {"where": {"$ref": ref}},
        "$defs": {"Recursive": {"type": "object", "properties": {"next": {"$ref": ref}}}},
    }
    with pytest.raises(ValueError, match=r"record.*properties.where") as caught:
        convert_tools_to_google_genai([_tool(parameters=params)])
    assert classify_api_error(caught.value).reason == FailoverReason.grammar_schema_error


def test_gemini_safety_is_not_an_empty_stream():
    def send(**kw):
        return iter([{"candidates": [{"finish_reason": "SAFETY", "content": {"parts": []}}]}])

    client = GoogleGenAIClient(model="gemini-2.5-flash", sdk_client=NS(models=NS(generate_content_stream=send)))
    result = client.complete([_USER])
    assert result.finish_reason == "content_filter"
    assert result.provider_data["google_finish_reason"] == "SAFETY"


def test_chat_wire_aliases_are_unique_and_reversible():
    seen = []
    registry = ToolRegistry()
    for name in ("docs.search", "docs_search"):
        registry.register(
            name, "custom", _tool(name)["function"], lambda args, ctx, name=name: seen.append(name) or {"ok": True}
        )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1:
            return iter([_chunk({"content": "ok"}, "stop")])
        names = [t["function"]["name"] for t in kwargs["tools"]]
        return iter(
            [
                _chunk(
                    {
                        "tool_calls": [
                            {"index": i, "id": str(i), "function": {"name": n, "arguments": "{}"}}
                            for i, n in enumerate(names)
                        ]
                    },
                    "tool_calls",
                )
            ]
        )

    client = OpenAIClient(model="gpt-4o", sdk_client=NS(chat=NS(completions=NS(create=create))))
    with _agent(client, registry=registry) as agent:
        result = agent.run_conversation("test")
    assert result.completed
    assert sorted(seen) == ["docs.search", "docs_search"]
    names = [t["function"]["name"] for t in calls[0]["tools"]]
    assert len(set(names)) == 2 and "docs_search" in names
    assert [tc["function"]["name"] for tc in calls[1]["messages"][-3]["tool_calls"]] == names


@pytest.mark.parametrize("marker", ["_multimodal", "__hermes_multimodal__"])
def test_multimodal_results_reach_native_providers(marker):
    uri = "data:image/png;base64,iVBORw0KGgo="
    parts = [{"type": "text", "text": "caption"}, {"type": "image_url", "image_url": {"url": uri}}]
    row = build_tool_result_message("record", json.dumps({marker: True, "content": parts}), "c_1")
    assert row["content"] == parts
    tools = [_tool()]
    history = [
        _USER,
        {
            "role": "assistant",
            "tool_calls": [{"id": "c_1", "type": "function", "function": {"name": "record", "arguments": "{}"}}],
        },
        row,
    ]
    responses = OpenAIClient(model="gpt-5", api_mode="responses").build_responses_request_kwargs(history, tools=tools)
    assert responses["input"][-1]["output"] == [
        {"type": "input_text", "text": "caption"},
        {"type": "input_image", "image_url": uri},
    ]
    chat = OpenAIClient(model="gpt-4o").build_chat_request_kwargs(history, tools=tools)
    assert "caption" in str(chat["messages"][-1]["content"])
    assert uri not in str(chat["messages"][-1]["content"])
    assert (
        AnthropicClient(model="claude-sonnet-4-6").build_request_kwargs(history, tools=tools)["messages"][-1][
            "content"
        ][0]["content"][1]["type"]
        == "image"
    )
    assert (
        GoogleGenAIClient(model="gemini-2.5-flash").build_request_payload(history, tools=tools)[1][-1]["parts"][1][
            "inline_data"
        ]["mime_type"]
        == "image/png"
    )
    plain = json.dumps({"content": parts})
    assert build_tool_result_message("record", plain, "c_1")["content"] == plain


@pytest.mark.parametrize(
    "model,mode",
    [
        ("claude-sonnet-4-20250514", "enabled"),
        ("vendor/claude-sonnet-4-5-20250929", "enabled"),
        ("vendor/claude-opus-4-6-20260101", "adaptive"),
    ],
)
def test_anthropic_date_is_not_minor_version(model, mode):
    request = AnthropicClient(model=model).build_request_kwargs([_USER], reasoning_effort="low")
    assert request["thinking"]["type"] == mode


@pytest.mark.parametrize(
    "choice", [{"type": "function", "function": {"name": "docs.search"}}, {"type": "function", "name": "docs.search"}]
)
def test_responses_named_choice_matches_declaration(choice):
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json=_terminal(output=[])["response"])

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        with OpenAIClient(api_mode="responses", model="gpt-5", api_key="offline", http_client=http) as client:
            client.complete([_USER], tools=[_tool("docs.search")], tool_choice=choice, stream=False)
    assert sent[0]["tool_choice"] == {"type": "function", "name": sent[0]["tools"][0]["name"]}


def test_tool_alias_collision_is_rejected_before_sending():
    from hermes_core.providers.base import coerce_tool_name

    name = "docs.search"
    alias = coerce_tool_name(name)
    with pytest.raises(ValueError, match="conflicting tool names"):
        OpenAIClient(model="gpt-4o", sdk_client=NS()).complete([_USER], tools=[_tool(name), _tool(alias)])


@pytest.mark.parametrize("mode", ["chat_completions", "responses"])
def test_declared_complete_call_with_truncated_arguments_cannot_execute(mode):
    if mode == "chat_completions":
        chunk = _chunk(
            {"tool_calls": [{"index": 0, "function": {"name": "record", "arguments": '{"n":1'}}]}, "tool_calls"
        )
    else:
        chunk = _terminal(output=[_call('{"n":1', status="completed")])
    with httpx.Client(transport=httpx.MockTransport(lambda req: _stream(chunk))) as http:
        with OpenAIClient(model="gpt-5", api_mode=mode, api_key="offline", http_client=http) as client:
            with pytest.raises(InvalidProviderResponseError):
                client.complete([_USER], tools=[_tool()])


@pytest.mark.parametrize(
    "chunk",
    [
        {"candidates": [{"finish_reason": "SAFETY", "content": {"parts": []}}]},
        {"prompt_feedback": {"block_reason": "SAFETY"}},
    ],
)
async def test_gemini_safety_closes_turn_without_retry(chunk):
    calls = []

    def send(**kw):
        calls.append(kw)
        return iter([chunk])

    client = GoogleGenAIClient(model="gemini-2.5-flash", sdk_client=NS(models=NS(generate_content_stream=send)))
    with _agent(client, retries=2) as agent:
        result = await agent.arun_conversation("test")
    assert result.failed
    assert result.failure_reason == "content_filter"
    assert len(calls) == 1


def test_recovered_tool_executes_once_after_retry(monkeypatch):
    from hermes_core.agent import loop

    monkeypatch.setattr(loop, "interruptible_sleep", lambda *a, **kw: False)
    seen = []
    registry = ToolRegistry()
    registry.register("record", "custom", _tool()["function"], lambda args, ctx: seen.append(args) or {"ok": True})
    chunks = iter(
        [
            _terminal(output=[_call(status="incomplete")]),
            _terminal(output=[_call(status="completed")]),
            _terminal(output_text="ok"),
        ]
    )
    sdk = NS(responses=NS(create=lambda **kw: iter([next(chunks)])))
    with _agent(
        OpenAIClient(model="gpt-5", api_mode="responses", sdk_client=sdk), registry=registry, retries=1
    ) as agent:
        result = agent.run_conversation("test")
    assert result.completed
    assert seen == [{"n": 1}]


def test_registry_multimodal_result_sent_as_input_image():
    seen = []
    uri = "data:image/png;base64,iVBORw0KGgo="

    def create(**kwargs):
        seen.append(kwargs)
        return iter([_terminal(output=[_call()]) if len(seen) == 1 else _terminal(output_text="done")])

    sdk = NS(responses=NS(create=create))
    registry = ToolRegistry()
    registry.register(
        "record",
        "custom",
        _tool()["function"],
        lambda args, ctx: {"_multimodal": True, "content": [{"type": "image_url", "image_url": {"url": uri}}]},
    )
    with _agent(OpenAIClient(model="gpt-5", api_mode="responses", sdk_client=sdk), registry=registry) as agent:
        assert agent.chat("test") == "done"
    assert seen[1]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "c_1",
        "output": [{"type": "input_image", "image_url": uri}],
    }


def test_metadata_is_local_and_finish_reason_is_shared():
    from hermes_core.agent import message_flow
    from hermes_core.providers import normalize_finish_reason

    assert normalize_finish_reason is message_flow.normalize_finish_reason
    message = {
        **_USER,
        "token_count": 10,
        "metadata": {"tenant": "test"},
        "display_kind": "steer",
        "api_content": "wire",
    }
    assert message_flow.strip_internal_fields(message) == {"role": "user", "content": "wire"}
    assert message["metadata"] == {"tenant": "test"}


def test_auxiliary_reconfigure_with_non_json_provider_fields():
    marker = object()
    calls = []

    def factory(provider):
        calls.append(provider)
        return OpenAIClient(model=provider.model, sdk_client=NS())

    primary = ProviderConfig(model="primary", extra_body={"custom": marker})

    def cfg(effort):
        return AgentConfig(
            provider=primary,
            auxiliary_providers={
                "compression": ProviderConfig(model="primary", extra_body={"custom": marker}, reasoning_effort=effort)
            },
        )

    with AuxiliaryClient(cfg("low"), client_factory=factory) as aux:
        first, _ = aux.get_client("compression")
        aux.reconfigure(cfg("high"))
        next_client, _ = aux.get_client("compression")
        assert first is not next_client
        assert [c.reasoning_effort for c in calls] == ["low", "high"]
