"""Compare the real sync and async SDKs over hermetic HTTP transports."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from hermes_core import (
    AgentConfig,
    AIAgent,
    AnthropicClient,
    ApiMode,
    GoogleGenAIClient,
    OpenAIClient,
    ProviderConfig,
    ToolRegistry,
    create_llm_client,
)
from hermes_core.providers.base import EmptyStreamError

_MODELS = {
    ApiMode.CHAT_COMPLETIONS: "gpt-4o",
    ApiMode.RESPONSES: "gpt-5",
    ApiMode.ANTHROPIC: "claude-sonnet-4-6",
    ApiMode.GOOGLE_GENAI: "gemini-2.5-flash",
}
_MESSAGES = [{"role": "user", "content": "ping"}]


def _sse(*events, named=False):
    body = ""
    for event in events:
        if named:
            body += f"event: {event['type']}\n"
        body += "data: " + json.dumps(event) + "\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def _response(mode, stream):
    model = _MODELS[mode]
    usage = {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
    if mode == ApiMode.CHAT_COMPLETIONS:
        choice = {"index": 0, "finish_reason": "stop", "delta" if stream else "message": {"role": "assistant", "content": "ok"}}
        payload = {
            "id": "chatcmpl_demo", "model": model, "created": 1, "choices": [choice], "usage": usage,
            "object": "chat.completion.chunk" if stream else "chat.completion",
        }
        return _sse(payload) if stream else httpx.Response(200, json=payload)
    if mode == ApiMode.RESPONSES:
        payload = {
            "object": "response", "id": "resp_1", "model": model, "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "id": "msg_a", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
            "usage": {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9},
        }
        if stream:
            return _sse(
                {"type": "response.output_text.delta", "item_id": "msg_a", "output_index": 0,
                 "content_index": 0, "delta": "ok", "sequence_number": 0},
                {"type": "response.completed", "response": payload, "sequence_number": 1},
            )
        return httpx.Response(200, json=payload)
    if mode == ApiMode.ANTHROPIC:
        payload = {
            "id": "msg_a", "type": "message", "role": "assistant", "model": model, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 7, "output_tokens": 2},
        }
        if stream:
            return _sse(
                {"type": "message_start", "message": {**payload, "content": [], "stop_reason": None}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
                {"type": "message_stop"},
                named=True,
            )
        return httpx.Response(200, json=payload)
    payload = {
        "modelVersion": model, "responseId": "g1",
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2, "totalTokenCount": 9},
    }
    return _sse(payload) if stream else httpx.Response(200, json=payload)


@pytest.mark.parametrize("mode", list(_MODELS))
@pytest.mark.parametrize("stream", [False, True])
async def test_native_sdk_matches_wire_and_callbacks(mode, stream, monkeypatch):
    owner = threading.get_ident()
    sent, threads = [], []
    for name in ("OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "GOOGLE_API_KEY",
                 "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.setenv(name, "ambient-should-not-leak")
    for name in ("OPENAI_CUSTOM_HEADERS", "ANTHROPIC_CUSTOM_HEADERS"):
        monkeypatch.setenv(name, "x-ambient: ambient-should-not-leak")

    def capture(request):
        threads.append(threading.get_ident())
        assert request.url.host == "gateway.invalid"
        assert request.headers["x-gateway"] == "demo"
        assert "x-ambient" not in request.headers
        assert not any(key in request.headers for key in ("authorization", "x-api-key", "x-goog-api-key"))
        assert "ambient-should-not-leak" not in str(request.headers)
        sent.append((request.method, request.url, json.loads(request.content)))
        return _response(mode, stream)

    async def acapture(request):
        await asyncio.sleep(0)
        return capture(request)

    route = ProviderConfig(
        api_mode=mode, model=_MODELS[mode], base_url="https://gateway.invalid/v1",
        default_headers={"x-gateway": "demo"},
    )
    opts = dict(stream=stream, max_tokens=320, timeout=4.0, extra_headers={"x-request": "r1"})
    sync_text, async_text = [], []
    with httpx.Client(transport=httpx.MockTransport(capture)) as http:
        with create_llm_client(route, http_client=http) as client:
            sync_result = client.complete(_MESSAGES, on_text_delta=sync_text.append, **opts)
    async with httpx.AsyncClient(transport=httpx.MockTransport(acapture)) as http:
        async with create_llm_client(route, async_http_client=http) as client:
            await client.awarmup()
            assert len(sent) == 1
            first = await client._get_async_sdk_client()
            result = await client.acomplete(_MESSAGES, on_text_delta=async_text.append, **opts)
            assert first is await client._get_async_sdk_client()
        assert not http.is_closed
    assert threads == [owner, owner]
    assert sent[0] == sent[1]
    assert result.content == sync_result.content == "ok"
    assert result.usage == sync_result.usage and result.usage.total_tokens == 9
    assert result.finish_reason == sync_result.finish_reason == "stop"
    assert result.provider_data == sync_result.provider_data
    assert result.response_id == sync_result.response_id
    assert sync_text == async_text == (["ok"] if stream else [])


async def test_async_chat_options_retry_and_anthropic_open_only_fallback():
    class Rejected(Exception):
        status_code = 400

    async def chunks():
        yield {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}

    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            raise Rejected("unsupported stream_options")
        return chunks()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    async with OpenAIClient(model="test", async_sdk_client=sdk) as client:
        assert (await client.acomplete(_MESSAGES)).content == "done"
    assert len(calls) == 2 and calls[1] == {k: v for k, v in calls[0].items() if k != "stream_options"}

    calls.clear()

    async def messages(**kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            raise Rejected("streaming not supported")
        return {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}

    async with AnthropicClient(model="test", async_sdk_client=SimpleNamespace(messages=SimpleNamespace(create=messages))) as client:
        assert (await client.acomplete(_MESSAGES)).content == "done"
    assert len(calls) == 2 and "stream" not in calls[1]


async def test_injected_sync_transport_remains_in_worker():
    owner = threading.get_ident()
    calls = []

    def send(**kwargs):
        calls.append(threading.get_ident())
        return iter([{"model": "gemini", "candidates": [{"finish_reason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}])

    sdk = SimpleNamespace(models=SimpleNamespace(generate_content_stream=send))
    async with GoogleGenAIClient(model="demo", sdk_client=sdk) as client:
        assert (await client.acomplete(_MESSAGES)).content == "ok"
        assert not client._async_handles
    assert len(calls) == 1 and calls[0] != owner


async def test_interrupt_closes_blocked_read_and_cannot_leak_to_next_turn():
    started, closed = asyncio.Event(), asyncio.Event()
    calls = 0

    async def chunks():
        nonlocal calls
        calls += 1
        try:
            if calls == 1:
                started.set()
                await asyncio.Event().wait()
            yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        finally:
            closed.set()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: chunks())))
    client = OpenAIClient(model="test", async_sdk_client=sdk)
    async with AIAgent(AgentConfig(provider=ProviderConfig(model="test")), llm_client=client, tool_registry=ToolRegistry()) as agent:
        task = asyncio.create_task(agent.arun_conversation("first"))
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.to_thread(agent.interrupt, "stop", hard_cancel=True)
        result = await asyncio.wait_for(task, 2)
        assert result.interrupted and closed.is_set()
        assert (await agent.arun_conversation("next")).completed and calls == 2
    await client.aclose()


async def test_partial_stream_not_replayed_as_non_stream():
    calls = []

    async def chunks(**kwargs):
        calls.append(kwargs)
        yield {"choices": [{"delta": {"content": "partial"}}]}

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chunks)))
    async with OpenAIClient(model="demo", async_sdk_client=sdk) as client:
        with pytest.raises(EmptyStreamError):
            await client.acomplete(_MESSAGES)
    assert len(calls) == 1


@pytest.mark.parametrize("mode", list(_MODELS))
async def test_agent_closes_owned_async_http_on_its_loop(mode):
    clients = []

    def build(route):
        client = create_llm_client(route)
        clients.append(client)
        return client

    config = AgentConfig(provider=ProviderConfig(api_mode=mode, model=_MODELS[mode], api_key="test"))
    async with AIAgent(config, client_factory=build, tool_registry=ToolRegistry()) as agent:
        client = agent._get_route_client(0, config.provider)
        await client.awarmup()
        resource = client._async_handles[asyncio.get_running_loop()]
        assert not resource.http.is_closed
    assert client is clients[0]
    assert resource.http.is_closed and not client._async_handles


async def test_stop_while_stream_silent_preserves_usage_without_dispatching_tool():
    waiting = asyncio.Event()
    invocations = []

    async def chunks(**kwargs):
        yield {
            "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
            "choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "call-1", "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            }]}}],
        }
        waiting.set()
        await asyncio.Event().wait()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chunks)))
    registry = ToolRegistry()
    registry.register("read", "sample", {}, lambda args: invocations.append(args))
    async with OpenAIClient(model="test", async_sdk_client=sdk) as client:
        async with AIAgent(AgentConfig(provider=ProviderConfig(model="test")), llm_client=client, tool_registry=registry) as agent:
            pending = asyncio.create_task(agent.arun_conversation("go"))
            await asyncio.wait_for(waiting.wait(), 2)
            agent.interrupt(hard_cancel=True)
            result = await asyncio.wait_for(pending, 2)
            assert not invocations and result.interrupted and not result.completed
            assert agent.session_usage["total_tokens"] == result.usage["total_tokens"] == 9


async def test_silent_stream_external_cancellation_propagates_and_closes():
    started, closed = asyncio.Event(), asyncio.Event()

    async def chunks(**kwargs):
        try:
            started.set()
            await asyncio.Event().wait()
            yield {}
        finally:
            closed.set()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chunks)))
    async with OpenAIClient(model="test", async_sdk_client=sdk) as client:
        pending = asyncio.create_task(client.acomplete(_MESSAGES))
        await asyncio.wait_for(started.wait(), 2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert closed.is_set()


async def test_own_http_clients_block_foreign_redirects_and_strip_gateway_placeholder():
    from hermes_core.providers.base import RedirectRefusedError

    for mode, model in _MODELS.items():
        route = ProviderConfig(api_mode=mode, model=model, base_url="https://trusted.invalid/gateway/v1")
        async with create_llm_client(route) as client:
            await client.awarmup()
            http = client._async_handles[asyncio.get_running_loop()].http
            assert not http.trust_env
            headers = {"authorization": "Bearer hermes-gateway-injected-auth", "x-custom": "explicit"}
            assert http.event_hooks["request"]
            request = httpx.Request("POST", "https://trusted.invalid/gateway/v1", headers=headers)
            for hook in http.event_hooks["request"]:
                await hook(request)
            assert request.headers["x-custom"] == "explicit"
            if mode in (ApiMode.CHAT_COMPLETIONS, ApiMode.RESPONSES):
                assert "authorization" not in request.headers
            request = httpx.Request("POST", "https://other.invalid/route", headers=headers)
            with pytest.raises(RedirectRefusedError):
                for hook in http.event_hooks["request"]:
                    await hook(request)


def test_a_client_may_be_reused_on_new_loops_without_reusing_old_connections():
    client = OpenAIClient(model="test", api_key="test")

    async def initialize():
        await client.awarmup()
        assert len(client._async_handles) == 1
        return client._async_handles[asyncio.get_running_loop()].http

    original = asyncio.run(initialize())
    second = asyncio.run(initialize())
    assert original.is_closed and second is not original
    client.close()
    assert second.is_closed


async def test_responses_retry_drops_only_opaque_items_and_preserves_original():
    calls = []

    async def send(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {
                "output": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
                    {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "one"}]},
                ]
            }
        if len(calls) == 2:
            err = RuntimeError("invalid_encrypted_content")
            err.status_code = 400
            raise err
        return {"output_text": "done"}

    sdk = SimpleNamespace(responses=SimpleNamespace(create=send))
    async with OpenAIClient(model="gpt-5", api_mode="responses", async_sdk_client=sdk) as client:
        first = await client.acomplete(_MESSAGES, stream=False)
        history = [*_MESSAGES, first.to_assistant_message(), *_MESSAGES]
        before = json.dumps(history)
        second = await client.acomplete(history, stream=False)
        assert second.content == "done"
        assert json.dumps(history) == before
    assert len(calls) == 3 and calls[1]["input"][1]["encrypted_content"] == "opaque"
    assert [m["role"] for m in calls[2]["input"]] == ["user", "assistant", "user"]
    assert not any("id" in m for m in calls[2]["input"])


async def test_anthropic_thinking_rejected_once_without_mutating_history():
    calls = []

    async def send(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            err = RuntimeError("invalid signature in thinking")
            err.status_code = 400
            raise err
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}

    blocks = [{"type": "thinking", "thinking": "prior", "signature": "mock"}, {"type": "text", "text": "ok"}]
    history = [*_MESSAGES, {"role": "assistant", "content": "ok", "anthropic_content_blocks": blocks}, *_MESSAGES]
    sdk = SimpleNamespace(messages=SimpleNamespace(create=send))
    async with AnthropicClient(model="claude-sonnet-4-6", async_sdk_client=sdk) as client:
        before = json.dumps(history)
        assert (await client.acomplete(history, stream=False)).content == "done"
        assert json.dumps(history) == before
    assert len(calls) == 2
    assert "signature" in str(calls[0]["messages"])
    assert "signature" not in str(calls[1]["messages"])


async def test_hot_swap_closes_owned_http_and_leaves_borrowed_adapter_to_host():
    config = AgentConfig(provider=ProviderConfig(model="gpt-4o", api_key="offline"))
    loop = asyncio.get_running_loop()
    async with OpenAIClient(model="test", api_key="offline") as borrowed:
        await borrowed.awarmup()
        borrowed_http = borrowed._async_handles[loop].http
        async with AIAgent(config, tool_registry=ToolRegistry()) as agent:
            owned = agent._get_route_client(0, config.provider)
            await owned.awarmup()
            owned_http = owned._async_handles[loop].http
            await agent.areconfigure(llm_client=borrowed)
            assert owned_http.is_closed and not owned._async_handles
        assert not borrowed_http.is_closed
    assert borrowed_http.is_closed


def _tool_response(mode, name, key):
    model = _MODELS[mode]
    arguments = json.dumps({"value": key})
    if mode == ApiMode.CHAT_COMPLETIONS:
        chunk = {"id": key, "model": model, "created": 1, "object": "chat.completion.chunk"}
        start = {"index": 0, "type": "function", "id": "call_" + key, "function": {"name": name, "arguments": "{"}}
        end = {"index": 0, "function": {"arguments": arguments[1:]}}
        return _sse(
            {**chunk, "choices": [{"index": 0, "delta": {"tool_calls": [start]}, "finish_reason": None}]},
            {**chunk, "choices": [{"index": 0, "delta": {"tool_calls": [end]}, "finish_reason": "tool_calls"}]},
        )
    if mode == ApiMode.RESPONSES:
        call = {
            "type": "function_call", "id": "fc_" + key, "call_id": "call_" + key,
            "name": name, "arguments": "", "status": "in_progress",
        }
        final = {
            "object": "response", "id": key, "model": model, "status": "completed",
            "output": [{**call, "arguments": arguments, "status": "completed"}],
        }
        return _sse(
            {"type": "response.output_item.added", "output_index": 0, "sequence_number": 0, "item": call},
            {"type": "response.function_call_arguments.delta", "delta": arguments, "item_id": call["id"],
             "output_index": 0, "sequence_number": 1},
            {"type": "response.completed", "response": final, "sequence_number": 2},
        )
    if mode == ApiMode.ANTHROPIC:
        msg = {
            "id": key, "type": "message", "role": "assistant", "model": model, "content": [],
            "usage": {"input_tokens": 7, "output_tokens": 0},
        }
        return _sse(
            {"type": "message_start", "message": msg},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "tool_use", "id": "call_" + key, "name": name, "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": arguments}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
            named=True,
        )
    part = {"functionCall": {"id": "call_" + key, "name": name, "args": {"value": key}}}
    return _sse({
        "modelVersion": model, "responseId": key,
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
    })


@pytest.mark.parametrize("mode", list(_MODELS))
async def test_concurrent_sdk_streams_isolate_headers_aliases_and_tool_arguments(mode):
    from hermes_core.providers.base import coerce_tool_name

    seen = set()

    async def reply(request):
        key = request.headers["x-session"]
        name = coerce_tool_name(f"files.read.{key}")
        assert name in request.content.decode()
        assert key not in seen
        seen.add(key)
        await asyncio.sleep(0)
        return _tool_response(mode, name, key)

    async def turn(client, key):
        name = f"files.read.{key}"
        schema = {"type": "object", "properties": {"value": {"type": "string"}}}
        tools = [{"type": "function", "function": {"name": name, "parameters": schema}}]
        starts = []
        response = await client.acomplete(
            _MESSAGES, tools=tools, extra_headers={"X-Session": key}, on_tool_call_start=starts.append,
        )
        assert response.finish_reason == "tool_calls"
        call, = response.tool_calls
        assert starts == [name] and call.name == name
        assert call.parse_arguments() == {"value": key}
        assert tools[0]["function"]["name"] == name

    route = ProviderConfig(api_mode=mode, model=_MODELS[mode], base_url="https://gateway.invalid/v1", api_key="demo")
    keys = [f"test{i}" for i in range(16)]
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        async with create_llm_client(route, async_http_client=http) as client:
            await asyncio.gather(*(turn(client, key) for key in keys))
    assert seen == set(keys)


@pytest.mark.parametrize("base_url", [None, "   "])
async def test_google_default_endpoint_is_explicit_even_with_host_http(monkeypatch, base_url):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://ambient.invalid")
    seen = []

    def reply(request):
        seen.append(request.url.host)
        return _response(ApiMode.GOOGLE_GENAI, False)

    with httpx.Client(transport=httpx.MockTransport(reply)) as sync_http:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as async_http:
            async with GoogleGenAIClient(
                model=_MODELS[ApiMode.GOOGLE_GENAI], base_url=base_url, api_key="demo",
                http_client=sync_http, async_http_client=async_http,
            ) as client:
                assert client.complete(_MESSAGES, stream=False).content == "ok"
                assert (await client.acomplete(_MESSAGES, stream=False)).content == "ok"
    assert seen == ["generativelanguage.googleapis.com"] * 2


@pytest.mark.parametrize("mode", list(_MODELS))
async def test_only_host_gateway_headers_reach_the_wire(mode, monkeypatch):
    for key in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET",
                "ANTHROPIC_WEBHOOK_SIGNING_KEY"):
        monkeypatch.setenv(key, "not-from-host")
    header = {
        ApiMode.CHAT_COMPLETIONS: "authorization", ApiMode.RESPONSES: "authorization",
        ApiMode.ANTHROPIC: "x-api-key", ApiMode.GOOGLE_GENAI: "X-Goog-Api-Key",
    }[mode]
    defaults = {header: "custom"}
    if mode in {ApiMode.CHAT_COMPLETIONS, ApiMode.RESPONSES}:
        defaults.update({"openai-organization": "org-test", "openai-project": "project-test"})
    routed = ProviderConfig(
        api_mode=mode, model=_MODELS[mode], base_url="https://gateway.invalid", default_headers=defaults,
    )
    sent = []

    def handle(request):
        sent.append(request.headers)
        return _response(mode, False)

    with httpx.Client(transport=httpx.MockTransport(handle)) as sync_http:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as async_http:
            async with create_llm_client(routed, http_client=sync_http, async_http_client=async_http) as client:
                client.complete(_MESSAGES, stream=False)
                await client.acomplete(_MESSAGES, stream=False, extra_headers={header.swapcase(): "per-request"})
                for sdk in [client._get_sdk_client(), await client._get_async_sdk_client()]:
                    for attr in ("admin_api_key", "webhook_secret", "webhook_key", "project", "organization"):
                        assert getattr(sdk, attr, None) != "not-from-host"
    assert [headers.get_list(header) for headers in sent] == [["custom"], ["per-request"]]
    for headers in sent:
        for key, value in defaults.items():
            if key != header:
                assert headers.get_list(key) == [value]


async def test_interrupted_async_text_stream_is_not_reported_as_a_finished_answer():
    from hermes_core import InterruptToken

    token = InterruptToken()

    async def chunks(**kwargs):
        yield {"choices": [{"delta": {"content": "partial"}}], "usage": {"total_tokens": 11}}
        await asyncio.Event().wait()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chunks)))
    async with OpenAIClient(model="demo", async_sdk_client=sdk) as client:
        result = await asyncio.wait_for(client.acomplete(
            _MESSAGES, on_text_delta=lambda _: token.cancel(), is_interrupted=token.is_set,
        ), 2)
    assert result.finish_reason == "interrupted" and result.content == "partial"
    assert result.usage.total_tokens == 11 and not result.tool_calls
