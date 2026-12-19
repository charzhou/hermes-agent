"""Provider protocol, adapter request-building, lazy import, and error classifier tests.

Covers all 4 canonical wire protocols in ``hermes_core.providers``:
1. OpenAI Chat Completions (``ApiMode.CHAT_COMPLETIONS``)
2. OpenAI Responses API (``ApiMode.RESPONSES``)
3. Native Anthropic Messages API (``ApiMode.ANTHROPIC``)
4. Google GenAI SDK (``ApiMode.GOOGLE_GENAI``)
"""

from __future__ import annotations

import base64
import builtins
import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from hermes_core.config import ApiMode, ProviderConfig
from hermes_core.providers import (
    AnthropicClient,
    ClientFactory,
    ErrorClassifier,
    FailoverReason,
    GoogleGenAIClient,
    LLMClient,
    LLMResponse,
    ModelMetadataRegistry,
    OpenAIClient,
    RejectedThinkingTracker,
    StreamCallbacks,
    StreamStallError,
    UsageInfo,
    apply_anthropic_prompt_caching,
    build_google_genai_client,
    build_google_tool_config,
    convert_messages_to_anthropic,
    convert_messages_to_google_genai,
    convert_messages_to_responses_input,
    convert_tools_to_anthropic,
    convert_tools_to_google_genai,
    convert_tools_to_responses,
    create_llm_client,
    estimate_tokens_rough,
    normalize_anthropic_response,
    normalize_chat_completion_response,
    normalize_google_genai_response,
    normalize_responses_response,
    parse_context_limit_from_error,
    repair_tool_call_arguments,
    require_anthropic_sdk,
    require_google_genai_sdk,
    resolve_anthropic_thinking,
    resolve_google_thinking_config,
    tool_history_for_request,
)


def _sample_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]


class TestOpenAIChatAndResponses:
    def test_chat_completions_payload_and_response_normalization(self) -> None:
        client = OpenAIClient(
            model="gpt-4o",
            api_key="sk-test-openai-key",
            api_mode="chat_completions",
            reasoning_effort="medium",
            prompt_caching=True,
        )
        msgs = [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "Read app.py"},
        ]
        kwargs = client.build_chat_request_kwargs(msgs, tools=_sample_tools())
        assert kwargs["model"] == "gpt-4o"
        assert kwargs["tools"][0]["function"]["name"] == "read_file"
        assert len(kwargs["messages"]) == 2

        raw_resp = SimpleNamespace(
            id="chatcmpl-123",
            model="gpt-4o",
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="Reading app.py now.",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_abc",
                                function=SimpleNamespace(name="read_file", arguments='{"path":"app.py"}'),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=150,
                completion_tokens=25,
                total_tokens=175,
                prompt_tokens_details=SimpleNamespace(cached_tokens=100),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
            ),
        )
        norm = normalize_chat_completion_response(raw_resp)
        assert norm.content == "Reading app.py now."
        assert norm.finish_reason == "tool_calls"
        assert norm.has_tool_calls
        assert norm.tool_calls[0].id == "call_abc"
        assert norm.tool_calls[0].parse_arguments() == {"path": "app.py"}
        assert norm.usage.prompt_tokens == 150
        assert norm.usage.cached_tokens == 100
        assert norm.usage.reasoning_tokens == 5

    def test_responses_api_conversion_and_normalization(self) -> None:
        msgs = [
            {"role": "system", "content": "System instructions."},
            {"role": "user", "content": "Inspect file"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "print('ok')"},
        ]
        instructions, input_items = convert_messages_to_responses_input(msgs, tools=_sample_tools())
        assert "System instructions." in instructions
        types = [item.get("type") for item in input_items if isinstance(item, dict)]
        assert "function_call" in types
        assert "function_call_output" in types

        resp_tools = convert_tools_to_responses(_sample_tools())
        assert resp_tools[0]["type"] == "function"
        assert resp_tools[0]["name"] == "read_file"

        raw_responses = SimpleNamespace(
            id="resp_001",
            model="gpt-5.4",
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    id="msg_1",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text="All clear.")],
                )
            ],
            usage=SimpleNamespace(
                input_tokens=200,
                output_tokens=15,
                total_tokens=215,
                input_tokens_details=SimpleNamespace(cached_tokens=120),
                output_tokens_details=SimpleNamespace(reasoning_tokens=10),
            ),
        )
        norm = normalize_responses_response(raw_responses)
        assert norm.content == "All clear."
        assert norm.usage.prompt_tokens == 200
        assert norm.usage.cached_tokens == 120
        assert norm.usage.reasoning_tokens == 10

    def test_openai_client_complete_with_mocked_sdk(self) -> None:
        fake_sdk = MagicMock()
        fake_sdk.chat.completions.create.return_value = SimpleNamespace(
            id="cmpl-mock",
            model="gpt-4o",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Mocked reply", tool_calls=[]),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        client = OpenAIClient(model="gpt-4o", api_key="sk-fake", sdk_client=fake_sdk)
        res = client.complete([{"role": "user", "content": "hi"}], stream=False)
        assert res.content == "Mocked reply"
        assert res.usage.total_tokens == 15
        fake_sdk.chat.completions.create.assert_called_once()

    def test_malformed_tool_args_repair(self) -> None:
        repaired = repair_tool_call_arguments('{"path": "foo.py",}', "read_file")
        assert json.loads(repaired) == {"path": "foo.py"}
        assert repair_tool_call_arguments("not json at all", "read_file") == "{}"


class TestAnthropicAdapter:
    def test_message_conversion_prompt_caching_and_thinking_replay(self) -> None:
        tracker = RejectedThinkingTracker()
        route_key = "anthropic:https://api.anthropic.com:claude-sonnet-4-6"
        msgs = [
            {"role": "system", "content": "You are a careful engineer."},
            {"role": "user", "content": "Explain caching"},
            {
                "role": "assistant",
                "content": "Let me check",
                "anthropic_content_blocks": [
                    {"type": "thinking", "thinking": "internal thought", "signature": "sig_valid_123"},
                    {"type": "text", "text": "Let me check"},
                ],
                "provider_data": {"thinking_route_key": route_key},
            },
            {"role": "user", "content": "Continue"},
        ]
        system_blocks, wire_msgs = convert_messages_to_anthropic(
            msgs,
            tools=_sample_tools(),
            route_key=route_key,
            tracker=tracker,
        )
        assert system_blocks and system_blocks[0]["text"] == "You are a careful engineer."
        wire_tools = convert_tools_to_anthropic(_sample_tools())
        assert wire_tools[0]["name"] == "read_file"
        assert "input_schema" in wire_tools[0]

        apply_anthropic_prompt_caching(
            system_blocks,
            wire_msgs,
            wire_tools,
            cache_ttl="5m",
            provider="anthropic",
        )
        assert system_blocks[-1].get("cache_control", {}).get("type") == "ephemeral"
        assert wire_tools[-1].get("cache_control", {}).get("type") == "ephemeral"
        has_msg_bp = any(
            isinstance(blk, dict) and "cache_control" in blk
            for m in wire_msgs
            for blk in (m.get("content") if isinstance(m.get("content"), list) else [])
        )
        assert has_msg_bp

        raw_ant = SimpleNamespace(
            id="msg_ant_1",
            model="claude-sonnet-4-6",
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking="deep reasoning", signature="sig_xyz"),
                SimpleNamespace(type="text", text="Final answer."),
            ],
            usage=SimpleNamespace(
                input_tokens=100,
                cache_read_input_tokens=800,
                cache_creation_input_tokens=200,
                output_tokens=50,
            ),
        )
        norm = normalize_anthropic_response(raw_ant, model="claude-sonnet-4-6", route_key=route_key)
        assert norm.content == "Final answer."
        assert norm.reasoning == "deep reasoning"
        assert norm.anthropic_content_blocks is not None
        assert norm.usage.prompt_tokens == 1100
        assert norm.usage.cached_tokens == 800
        assert norm.usage.cache_creation_tokens == 200
        assert norm.usage.completion_tokens == 50

        thinking_cfg = resolve_anthropic_thinking("claude-sonnet-4-6", {"effort": "high"}, max_tokens=16000)
        assert thinking_cfg

        blocks = [{"type": "thinking", "thinking": "internal thought", "signature": "sig_valid_123"}]
        tracker.mark_rejected(route_key, blocks)
        assert tracker.is_rejected(route_key, blocks) is True
        _, wire_after_reject = convert_messages_to_anthropic(
            msgs,
            tools=_sample_tools(),
            route_key=route_key,
            tracker=tracker,
        )
        assert not any(
            isinstance(blk, dict) and blk.get("type") == "thinking"
            for m in wire_after_reject
            for blk in (m.get("content") if isinstance(m.get("content"), list) else [])
        )


class TestGoogleGenAIAdapter:
    """Comprehensive tests for ``ApiMode.GOOGLE_GENAI`` (``GoogleGenAIClient``)."""

    def test_lazy_import_error_messages_for_bundled_sdks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def _block(blocked_top: str):
            def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == blocked_top or name.startswith(f"{blocked_top}."):
                    raise ImportError(f"Simulated missing package {blocked_top}")
                return real_import(name, *args, **kwargs)

            return _fake_import

        for pkg, fn, expected_pattern in (
            ("anthropic", require_anthropic_sdk, r"included with hermes-core"),
            ("google", require_google_genai_sdk, r"included with hermes-core"),
        ):
            saved = {k: v for k, v in sys.modules.items() if k == pkg or k.startswith(f"{pkg}.")}
            for k in saved:
                monkeypatch.delitem(sys.modules, k, raising=False)
            monkeypatch.setattr(builtins, "__import__", _block(pkg))
            try:
                with pytest.raises(ImportError, match=expected_pattern) as exc_info:
                    fn()
                assert "[" not in str(exc_info.value)
            finally:
                monkeypatch.setattr(builtins, "__import__", real_import)
                for k, v in saved.items():
                    sys.modules[k] = v

    def test_enterprise_gateway_http_options_and_zero_ambient_env_guard(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Even if GOOGLE_API_KEY / GEMINI_API_KEY exist in host env, build_google_genai_client
        # MUST pass vertexai=False + explicit non-empty api_key and strip sentinel header for
        # gateway-header-only auth!
        from hermes_core.providers import google_genai_adapter as gga

        monkeypatch.setenv("GOOGLE_API_KEY", "should-never-be-read-from-env")
        monkeypatch.setenv("GEMINI_API_KEY", "also-never-read")

        captured_client_kwargs: list[dict[str, Any]] = []
        captured_http_opts: list[dict[str, Any]] = []

        class _FakeHttpOptions:
            def __init__(self, **kwargs: Any) -> None:
                captured_http_opts.append(dict(kwargs))
                self.kwargs = kwargs

        class _FakeGenAIClient:
            def __init__(self, **kwargs: Any) -> None:
                captured_client_kwargs.append(dict(kwargs))
                self.kwargs = kwargs

            def close(self) -> None:
                return None

        fake_genai = SimpleNamespace(Client=_FakeGenAIClient)
        fake_types = SimpleNamespace(HttpOptions=_FakeHttpOptions)
        monkeypatch.setattr(gga, "require_google_genai_sdk", lambda: (fake_genai, fake_types))

        # 1. Explicit API key + enterprise gateway base_url / api_version / custom headers
        _c1, h1 = build_google_genai_client(
            api_key="AIza-explicit-key",
            base_url="https://llm-gateway.corp.internal/gemini",
            api_version="v1beta",
            default_headers={"X-Corp-Tenant": "finops"},
            timeout=45.0,
        )
        try:
            assert captured_client_kwargs[0]["vertexai"] is False
            assert captured_client_kwargs[0]["api_key"] == "AIza-explicit-key"
            opts1 = captured_http_opts[0]
            assert opts1["base_url"] == "https://llm-gateway.corp.internal/gemini"
            assert opts1["api_version"] == "v1beta"
            assert opts1["headers"] == {"X-Corp-Tenant": "finops"}
            assert opts1["timeout"] == 45000
            assert isinstance(opts1["httpx_client"], httpx.Client)
        finally:
            h1.close()

        # 2. Header-only enterprise gateway (api_key=None): passes sentinel (NOT None!)
        #    and strips sentinel x-goog-api-key in httpx request hook!
        _c2, h2 = build_google_genai_client(
            api_key=None,
            base_url="https://llm-gateway.corp.internal/gemini",
            default_headers={"Authorization": "Bearer corp-jwt"},
        )
        try:
            assert captured_client_kwargs[1]["vertexai"] is False
            sentinel = captured_client_kwargs[1]["api_key"]
            assert isinstance(sentinel, str) and sentinel and sentinel != "should-never-be-read-from-env"
            req_hooks = h2.event_hooks.get("request") or []
            assert req_hooks
            fake_req = httpx.Request(
                "POST",
                "https://llm-gateway.corp.internal/gemini/v1beta/models/gemini-2.5-pro:generateContent",
                headers={"x-goog-api-key": sentinel, "Authorization": "Bearer corp-jwt"},
            )
            for hook in req_hooks:
                hook(fake_req)
            assert "x-goog-api-key" not in fake_req.headers
            assert fake_req.headers["Authorization"] == "Bearer corp-jwt"
        finally:
            h2.close()

    def test_message_multimodal_tool_schema_choice_thinking_and_thought_signature_roundtrip(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\nfakeimg"
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        raw_sig = b"\xde\xad\xbe\xefsigbytes"
        sig_b64 = base64.b64encode(raw_sig).decode("ascii")

        # 1. Normalize response containing thought + thought_signature + function_call + usage
        raw_resp = SimpleNamespace(
            response_id="g_resp_1",
            model_version="gemini-2.5-pro",
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(text="Plan step 1", thought=True, thought_signature=raw_sig),
                            SimpleNamespace(
                                function_call=SimpleNamespace(
                                    id="fc_1",
                                    name="read_file",
                                    args={"path": "app.py"},
                                ),
                                thought=False,
                                thought_signature=raw_sig,
                            ),
                        ]
                    ),
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=300,
                candidates_token_count=45,
                total_token_count=345,
                cached_content_token_count=200,
                thoughts_token_count=20,
            ),
        )
        norm = normalize_google_genai_response(raw_resp, model="gemini-2.5-pro")
        assert norm.reasoning == "Plan step 1"
        assert norm.finish_reason == "tool_calls"
        assert len(norm.tool_calls) == 1
        assert norm.tool_calls[0].id == "fc_1"
        assert norm.tool_calls[0].name == "read_file"
        assert norm.usage.prompt_tokens == 300
        assert norm.usage.completion_tokens == 45
        assert norm.usage.cached_tokens == 200
        assert norm.usage.reasoning_tokens == 20
        assert norm.google_content_parts is not None
        # Must be JSON-serializable (thought_signature stored as base64 str)
        json.dumps(norm.google_content_parts)
        assert norm.google_content_parts[0]["thought_signature"] == sig_b64

        assistant_msg = norm.to_assistant_message()
        assert assistant_msg["google_content_parts"] == norm.google_content_parts

        # 2. Multi-turn conversion replays thought_signature bytes intact & merges consecutive user turns!
        history = [
            {"role": "system", "content": "Be exact."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this image and file."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                ],
            },
            {"role": "user", "content": "Also check tests."},
            assistant_msg,
            {"role": "tool", "tool_call_id": "fc_1", "content": '{"content": "print(1)"}'},
        ]
        sys_inst, contents = convert_messages_to_google_genai(history, tools=_sample_tools())
        assert sys_inst == "Be exact."
        assert [c["role"] for c in contents] == ["user", "model", "user"]
        # First user turn merged text + inline image + second user text
        assert any(p.get("inline_data", {}).get("data") == png_bytes for p in contents[0]["parts"])
        assert any("Also check tests." in p.get("text", "") for p in contents[0]["parts"])
        # Model turn replayed thought + decoded raw bytes thought_signature + function_call!
        model_parts = contents[1]["parts"]
        assert model_parts[0]["thought"] is True
        assert model_parts[0]["thought_signature"] == raw_sig
        assert model_parts[1]["function_call"]["name"] == "read_file"
        assert model_parts[1]["thought_signature"] == raw_sig
        # Tool result turned into user function_response matched by tool_call_id -> name
        fr = contents[2]["parts"][0]["function_response"]
        assert fr["name"] == "read_file"
        assert fr["id"] == "fc_1"
        assert fr["response"] == {"content": "print(1)"}

        # 3. Tool schema sanitization & tool_choice -> FunctionCallingConfig & tool_choice="none"
        rich_tools = [
            {
                "type": "function",
                "function": {
                    "name": "query_db",
                    "description": "Query database",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "sql": {"type": ["string", "null"]},
                            "limit": {"type": "integer", "enum": [10, 50]},
                        },
                        "required": ["sql"],
                    },
                },
            }
        ]
        decls = convert_tools_to_google_genai(rich_tools)
        assert len(decls) == 1
        params = decls[0]["parameters"]
        assert "$schema" not in params
        assert "additionalProperties" not in params
        assert params["properties"]["sql"]["type"] == "string"
        assert params["properties"]["sql"]["nullable"] is True
        assert params["properties"]["limit"]["enum"] == ["10", "50"]

        assert build_google_tool_config("auto", has_tools=True) == {"function_calling_config": {"mode": "AUTO"}}
        assert build_google_tool_config("required", has_tools=True) == {"function_calling_config": {"mode": "ANY"}}
        assert build_google_tool_config("none", has_tools=True) == {"function_calling_config": {"mode": "NONE"}}
        assert build_google_tool_config(
            {"type": "function", "function": {"name": "read_file"}}, has_tools=True
        ) == {"function_calling_config": {"mode": "ANY", "allowed_function_names": ["read_file"]}}

        # ThinkingConfig maps Gemini 2.5 -> thinking_budget, Gemini 3+ -> thinking_level, off -> 0
        assert resolve_google_thinking_config("gemini-2.5-pro", {"effort": "high"}) == {
            "include_thoughts": True,
            "thinking_budget": 16384,
        }
        assert resolve_google_thinking_config("gemini-3.0-pro", {"effort": "high"}) == {
            "include_thoughts": True,
            "thinking_level": "HIGH",
        }
        assert resolve_google_thinking_config("gemini-2.5-pro", {"effort": "none"}) == {
            "include_thoughts": False,
            "thinking_budget": 0,
        }

        # tool_choice="none" degrades tool history and omits function_declarations
        g_client = GoogleGenAIClient(model="gemini-2.5-pro", api_key="AIza-test", reasoning_effort="medium")
        _, degraded_contents, cfg_none = g_client.build_request_payload(
            history, tools=_sample_tools(), tool_choice="none"
        )
        assert "function_declarations" not in cfg_none
        assert not any(
            "function_call" in p or "function_response" in p
            for turn in degraded_contents
            for p in turn["parts"]
        )

    def test_streaming_callbacks_mid_stream_interrupt_and_factory_dispatch(self) -> None:
        # Streaming with thought deltas, text deltas, tool call start, usage, and mid-stream interrupt
        chunks = [
            SimpleNamespace(
                response_id="g_str_1",
                model_version="gemini-2.5-pro",
                candidates=[
                    SimpleNamespace(
                        finish_reason=None,
                        content=SimpleNamespace(parts=[SimpleNamespace(text="Thinking...", thought=True)]),
                    )
                ],
                usage_metadata=None,
            ),
            SimpleNamespace(
                response_id="g_str_1",
                model_version="gemini-2.5-pro",
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(text="Hello "),
                                SimpleNamespace(text="Gemini!"),
                                SimpleNamespace(
                                    function_call=SimpleNamespace(id="call_g1", name="read_file", args={"path": "x.py"})
                                ),
                            ]
                        ),
                    )
                ],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=50,
                    candidates_token_count=12,
                    total_token_count=62,
                    cached_content_token_count=30,
                    thoughts_token_count=8,
                ),
            ),
        ]

        class _FakeModels:
            def generate_content_stream(self, **kwargs: Any):
                return iter(chunks)

            def generate_content(self, **kwargs: Any):
                return chunks[-1]

        fake_sdk = SimpleNamespace(models=_FakeModels())
        client = GoogleGenAIClient(model="gemini-2.5-pro", sdk_client=fake_sdk)

        deltas: list[str] = []
        thoughts: list[str] = []
        tools_started: list[str] = []
        first_seen = {"n": 0}
        res = client.complete(
            [{"role": "user", "content": "Go"}],
            tools=_sample_tools(),
            stream=True,
            on_text_delta=deltas.append,
            on_thinking_delta=thoughts.append,
            on_tool_call_start=tools_started.append,
            on_first_delta=lambda: first_seen.__setitem__("n", first_seen["n"] + 1),
        )
        assert first_seen["n"] == 1
        assert thoughts == ["Thinking..."]
        assert deltas == ["Hello ", "Gemini!"]
        assert tools_started == ["read_file"]
        assert res.content == "Hello Gemini!"
        assert res.reasoning == "Thinking..."
        assert res.finish_reason == "tool_calls"
        assert res.tool_calls[0].name == "read_file"
        assert res.usage == UsageInfo(
            prompt_tokens=50,
            completion_tokens=12,
            total_tokens=62,
            cached_tokens=30,
            reasoning_tokens=8,
        )

        # Mid-stream interruption stops early cleanly
        interrupted_flag = {"stop": False}
        partial_deltas: list[str] = []

        def _on_think(_t: str) -> None:
            interrupted_flag["stop"] = True

        res_int = client.complete(
            [{"role": "user", "content": "Go"}],
            stream=True,
            on_thinking_delta=_on_think,
            on_text_delta=partial_deltas.append,
            is_interrupted=lambda: interrupted_flag["stop"],
        )
        assert partial_deltas == []
        assert res_int.reasoning == "Thinking..."

        # ClientFactory dispatches ApiMode.GOOGLE_GENAI -> GoogleGenAIClient
        cfg = ProviderConfig(
            api_mode=ApiMode.GOOGLE_GENAI,
            model="gemini-2.5-pro",
            api_key="AIza-factory-test",
            base_url="https://gateway.corp/gemini",
            api_version="v1beta",
        )
        built = create_llm_client(cfg)
        assert isinstance(built, GoogleGenAIClient)
        assert built.api_mode == "google_genai"


class TestFactoryClassifierAndMetadata:
    def test_client_factory_custom_registration(self) -> None:
        cfg = ProviderConfig(
            api_mode=ApiMode.CHAT_COMPLETIONS,
            model="gpt-4o",
            api_key="sk-custom-1",
        )

        class _StubClient(LLMClient):
            def __init__(self, key: str | None) -> None:
                self._key = key

            @property
            def provider_name(self) -> str:
                return "openai"

            @property
            def model(self) -> str:
                return "gpt-4o"

            @property
            def api_mode(self) -> str:
                return "chat_completions"

            def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
                return LLMResponse(content=f"ok:{self._key}", model="gpt-4o")

        factory = ClientFactory()
        factory.register(ApiMode.CHAT_COMPLETIONS, lambda _c, key, _kw: _StubClient(key))
        client = factory.create(cfg)
        assert isinstance(client, _StubClient)
        assert client.complete([{"role": "user", "content": "hi"}]).content == "ok:sk-custom-1"

    def test_error_classifier_categories_including_google_genai(self) -> None:
        classifier = ErrorClassifier()

        def _http_err(code: int, msg: str, *, status: str | None = None) -> Exception:
            exc = RuntimeError(msg)
            exc.status_code = code  # type: ignore[attr-defined]
            if status is not None:
                exc.code = code  # type: ignore[attr-defined]
                exc.status = status  # type: ignore[attr-defined]
            return exc

        rl = classifier.classify(_http_err(429, "Rate limit exceeded, retry after 12 seconds"))
        assert rl.reason is FailoverReason.rate_limit
        assert rl.retryable is True

        ovf = classifier.classify(_http_err(400, "maximum context length is 128000 tokens; your prompt is too long"))
        assert ovf.reason is FailoverReason.context_overflow
        assert ovf.should_compress is True

        auth = classifier.classify(_http_err(401, "Invalid API key provided"))
        assert auth.is_auth is True

        srv = classifier.classify(_http_err(503, "Service temporarily overloaded"))
        assert srv.is_transient is True
        assert srv.retryable is True

        stall = classifier.classify(StreamStallError("Stream stalled after 180s"))
        assert stall.reason is FailoverReason.stream_stall
        assert stall.is_transient is True

        billing = classifier.classify(_http_err(402, "Insufficient credits on account"))
        assert billing.reason is FailoverReason.billing

        alt = classifier.classify(_http_err(400, "roles must alternate between user and assistant"))
        assert alt.reason is FailoverReason.role_alternation

        sig = classifier.classify(_http_err(400, "thinking block signature cannot be modified"))
        assert sig.reason is FailoverReason.thinking_signature

        # Google GenAI APIError-shaped exceptions (.code / .status)
        g_rl = classifier.classify(_http_err(429, "Too many requests per minute", status="RESOURCE_EXHAUSTED"))
        assert g_rl.reason is FailoverReason.rate_limit and g_rl.retryable is True

        g_quota = classifier.classify(_http_err(429, "Quota exceeded for project", status="RESOURCE_EXHAUSTED"))
        assert g_quota.reason is FailoverReason.billing and g_quota.should_fallback is True

        g_auth = classifier.classify(_http_err(401, "API key not valid", status="UNAUTHENTICATED"))
        assert g_auth.is_auth is True

        g_perm = classifier.classify(_http_err(403, "Permission denied", status="PERMISSION_DENIED"))
        assert g_perm.is_auth is True

        g_ovf = classifier.classify(
            _http_err(400, "The input token count (2000000) exceeds the maximum number of tokens", status="INVALID_ARGUMENT")
        )
        assert g_ovf.reason is FailoverReason.context_overflow and g_ovf.should_compress is True

        g_unavail = classifier.classify(_http_err(503, "The model is overloaded", status="UNAVAILABLE"))
        assert g_unavail.is_transient is True and g_unavail.retryable is True

    def test_model_metadata_registry_per_instance_and_offline(self) -> None:
        reg_a = ModelMetadataRegistry()
        reg_b = ModelMetadataRegistry()
        reg_a.set_context_length("internal-llm-v1", 65_536)

        assert reg_a.get_context_length("internal-llm-v1") == 65_536
        assert reg_b.get_context_length("internal-llm-v1") != 65_536
        assert reg_a.get_context_length("claude-sonnet-4-6") == 1_000_000
        assert parse_context_limit_from_error("maximum context length is 32768 tokens") == 32768
        assert estimate_tokens_rough("hello world") > 0
        assert estimate_tokens_rough("你好世界测试") >= 6


class TestPhase4ProviderRegressions:
    """Regression suite for retained Phase 4 red-team provider findings (#51/#58)."""

    def test_anthropic_adaptive_thinking_strips_sampling_params(self) -> None:
        # LOGIC-C5: Claude 4.6 adaptive thinking must strip temperature, top_p, and top_k
        client = AnthropicClient(
            model="claude-sonnet-4-6",
            reasoning_effort="high",
            temperature=0.2,
            extra_body={"top_k": 40, "top_p": 0.8, "temperature": 0.3, "custom_flag": True},
        )
        kwargs = client.build_request_kwargs(
            [{"role": "user", "content": "Think carefully."}],
            top_p=0.9,
        )
        assert kwargs.get("thinking", {}).get("type") == "adaptive"
        assert "temperature" not in kwargs
        assert "top_p" not in kwargs
        assert "top_k" not in kwargs
        extra = kwargs.get("extra_body") or {}
        assert "temperature" not in extra
        assert "top_p" not in extra
        assert "top_k" not in extra
        assert extra.get("custom_flag") is True

        manual = AnthropicClient(model="claude-sonnet-4-5", reasoning_effort="high", temperature=0.2)
        manual_kwargs = manual.build_request_kwargs(
            [{"role": "user", "content": "Think."}],
            top_p=0.9,
            extra_body={"top_k": 20},
        )
        assert manual_kwargs.get("thinking", {}).get("type") == "enabled"
        assert manual_kwargs.get("temperature") == 1
        assert "top_p" not in manual_kwargs
        assert "top_k" not in (manual_kwargs.get("extra_body") or {})

    def test_tool_history_for_request_strips_provider_blocks_and_merges_assistants(self) -> None:
        # LOGIC-H3: Degraded tool history strips provider replay blocks (incl. google_content_parts)
        history = [
            {"role": "user", "content": "Check a.py"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }
                ],
                "anthropic_content_blocks": [{"type": "tool_use", "id": "call_1", "name": "read_file", "input": {}}],
                "google_content_parts": [{"function_call": {"id": "call_1", "name": "read_file", "args": {}}}],
                "codex_message_items": [{"type": "message", "content": []}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            {"role": "assistant", "content": "All done."},
            {"role": "user", "content": "Summarize without tools."},
        ]
        degraded = tool_history_for_request(history, tools=_sample_tools(), tool_choice="none")
        assert [m["role"] for m in degraded] == ["user", "assistant", "user"]
        assistant_msg = degraded[1]
        assert "anthropic_content_blocks" not in assistant_msg
        assert "google_content_parts" not in assistant_msg
        assert "codex_message_items" not in assistant_msg
        assert "tool_calls" not in assistant_msg
        assert "[Tool calls:" in assistant_msg["content"]
        assert "[Tool result call_1]: file body" in assistant_msg["content"]
        assert "All done." in assistant_msg["content"]

        _, ant_msgs = convert_messages_to_anthropic(history, tools=_sample_tools(), tool_choice="none")
        assert not any(
            blk.get("type") in ("tool_use", "tool_result")
            for m in ant_msgs
            for blk in m.get("content", [])
            if isinstance(blk, dict)
        )
        oai_client = OpenAIClient(model="gpt-4o", api_key="sk-fake")
        oai_kwargs = oai_client.build_chat_request_kwargs(history, tools=_sample_tools(), tool_choice="none")
        assert [m["role"] for m in oai_kwargs["messages"]] == ["user", "assistant", "user"]

    def test_anthropic_and_google_align_uniquified_duplicate_tool_ids(self) -> None:
        # LOGIC-H4: Stored duplicate tool IDs align positionally with uniquified canonical tool_calls
        assistant_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "dup_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
                {"id": "dup_1__2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b.py"}'}},
            ],
            "anthropic_content_blocks": [
                {"type": "tool_use", "id": "dup_1", "name": "read_file", "input": {"path": "a.py"}},
                {"type": "tool_use", "id": "dup_1", "name": "read_file", "input": {"path": "b.py"}},
            ],
            "google_content_parts": [
                {"function_call": {"id": "dup_1", "name": "read_file", "args": {"path": "a.py"}}},
                {"function_call": {"id": "dup_1", "name": "read_file", "args": {"path": "b.py"}}},
            ],
        }
        msgs = [
            {"role": "user", "content": "Read two files"},
            assistant_msg,
            {"role": "tool", "tool_call_id": "dup_1", "content": "A"},
            {"role": "tool", "tool_call_id": "dup_1__2", "content": "B"},
        ]

        _, ant_wire = convert_messages_to_anthropic(msgs, tools=_sample_tools())
        ant_tus = [b for b in ant_wire[1]["content"] if b.get("type") == "tool_use"]
        assert [(b["id"], b["input"]["path"]) for b in ant_tus] == [("dup_1", "a.py"), ("dup_1__2", "b.py")]

        _, g_wire = convert_messages_to_google_genai(msgs, tools=_sample_tools())
        g_fcs = [p["function_call"] for p in g_wire[1]["parts"] if "function_call" in p]
        assert [(fc["id"], fc["args"]["path"]) for fc in g_fcs] == [("dup_1", "a.py"), ("dup_1__2", "b.py")]

    def test_anthropic_rejected_thinking_retry_disables_thinking(self) -> None:
        # LOGIC-H9: Retrying after thinking signature rejection strips thinking AND omits thinking param
        seen_kwargs: list[dict[str, Any]] = []

        class _FakeMessages:
            def create(self, **kwargs: Any) -> Any:
                seen_kwargs.append(dict(kwargs))
                if len(seen_kwargs) == 1:
                    exc = RuntimeError("Invalid `signature` in `thinking` block")
                    exc.status_code = 400  # type: ignore[attr-defined]
                    raise exc
                return SimpleNamespace(
                    id="msg_retry_ok",
                    model="claude-sonnet-4-6",
                    stop_reason="end_turn",
                    content=[SimpleNamespace(type="text", text="Recovered cleanly.")],
                    usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                )

        fake_sdk = SimpleNamespace(messages=_FakeMessages())
        client = AnthropicClient(
            model="claude-sonnet-4-6",
            reasoning_effort="high",
            sdk_client=fake_sdk,
        )
        route_key = "anthropic:https://api.anthropic.com:claude-sonnet-4-6"
        msgs = [
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tu_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"x"}'}}
                ],
                "anthropic_content_blocks": [
                    {"type": "thinking", "thinking": "thought", "signature": "bad_sig"},
                    {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "x"}},
                ],
                "provider_data": {"thinking_route_key": route_key},
            },
            {"role": "tool", "tool_call_id": "tu_1", "content": "ok"},
        ]
        res = client.complete(msgs, tools=_sample_tools(), stream=False)
        assert res.content == "Recovered cleanly."
        assert len(seen_kwargs) == 2
        assert "thinking" in seen_kwargs[0]
        assert "thinking" not in seen_kwargs[1]
        assert not any(
            blk.get("type") == "thinking"
            for m in seen_kwargs[1]["messages"]
            for blk in m.get("content", [])
            if isinstance(blk, dict)
        )

    def test_anthropic_caching_nested_tool_result_blank_text_and_trailing_assistant(self) -> None:
        # LOGIC-M1: Recursive strip inside tool_result content, blank text scrubbing, trailing assistant pad
        def _count_cc(obj: Any) -> int:
            if isinstance(obj, dict):
                return (1 if "cache_control" in obj else 0) + sum(_count_cc(v) for v in obj.values())
            if isinstance(obj, list):
                return sum(_count_cc(v) for v in obj)
            return 0

        system_blocks = [{"type": "text", "text": "Sys"}]
        wire_tools = convert_tools_to_anthropic(_sample_tools())
        wire_msgs = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "nested result", "cache_control": {"type": "ephemeral"}},
                        ],
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "   \n  "}]},
            {"role": "user", "content": [{"type": "text", "text": "Next question"}]},
        ]
        apply_anthropic_prompt_caching(system_blocks, wire_msgs, wire_tools)
        assert _count_cc([system_blocks, wire_msgs, wire_tools]) <= 4
        nested = wire_msgs[0]["content"][0]["content"][0]
        assert "cache_control" not in nested
        assert "cache_control" not in wire_msgs[1]["content"][0]

        client = AnthropicClient(model="claude-sonnet-4-6", reasoning_effort="high")
        kwargs = client.build_request_kwargs(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "   \n   "},
                {"role": "assistant", "content": "Actual reply"},
            ]
        )
        assert kwargs["messages"][-1]["role"] == "user"
        for m in kwargs["messages"]:
            for blk in m.get("content", []):
                if isinstance(blk, dict) and blk.get("type") == "text":
                    assert blk["text"].strip() != ""

    def test_responses_stream_assembler_fallback_and_empty_tool_name_guard(self) -> None:
        # LOGIC-M8 + LOGIC-L1: Fallback to streamed _fc_by_item_id; skip empty raw tool names
        from hermes_core.providers.openai_client import _ResponsesStreamAssembler, _ToolCallAccumulator

        asm = _ResponsesStreamAssembler(model="gpt-5.4", callbacks=StreamCallbacks())
        asm.feed(
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file"},
            }
        )
        asm.feed({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"path":'})
        asm.feed({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '"a.py"}'})
        asm.feed(
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "function_call", "id": "fc_empty", "call_id": "call_empty", "name": ""},
            }
        )
        asm.feed(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_empty_output",
                    "model": "gpt-5.4",
                    "status": "completed",
                    "output": [],
                    "usage": {"input_tokens": 20, "output_tokens": 10},
                },
            }
        )
        res = asm.finalize()
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].id == "call_1"
        assert res.tool_calls[0].name == "read_file"
        assert res.tool_calls[0].parse_arguments() == {"path": "a.py"}

        raw_chat = SimpleNamespace(
            id="cmpl_empty_tc",
            model="gpt-4o",
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="hello",
                        tool_calls=[
                            SimpleNamespace(id="c0", function=SimpleNamespace(name="", arguments="{}")),
                            SimpleNamespace(id="c1", function=SimpleNamespace(name="   ", arguments="{}")),
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )
        assert normalize_chat_completion_response(raw_chat).tool_calls == []

        raw_resp = SimpleNamespace(
            id="resp_empty_tc",
            model="gpt-5.4",
            status="completed",
            output=[SimpleNamespace(type="function_call", id="fc0", call_id="c0", name="", arguments="{}")],
            usage=SimpleNamespace(input_tokens=5, output_tokens=5),
        )
        assert normalize_responses_response(raw_resp).tool_calls == []

        acc = _ToolCallAccumulator()
        acc.feed(SimpleNamespace(index=0, id="c0", function=SimpleNamespace(name="", arguments="{}")))
        assert acc.finalize() == []


class TestBundledRealSDKCompatibility:
    """Live compatibility smoke tests against the real bundled SDKs (openai, anthropic, google-genai)
    using ``httpx.MockTransport`` with poisoned vendor environment variables."""

    def test_real_openai_anthropic_and_google_genai_sdk_mock_transport_zero_env_leak(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Poison ALL vendor env vars to verify strict zero-ambient-env isolation on real SDK clients!
        for env_key, env_val in (
            ("OPENAI_API_KEY", "sk-poisoned-env-openai"),
            ("OPENAI_BASE_URL", "https://poisoned-openai.invalid/v1"),
            ("OPENAI_ORG_ID", "org-poisoned-env"),
            ("OPENAI_PROJECT_ID", "proj-poisoned-env"),
            ("ANTHROPIC_API_KEY", "sk-ant-poisoned-env"),
            ("ANTHROPIC_AUTH_TOKEN", "poisoned-ant-token"),
            ("ANTHROPIC_BASE_URL", "https://poisoned-anthropic.invalid"),
            ("GOOGLE_API_KEY", "AIza-poisoned-google"),
            ("GEMINI_API_KEY", "AIza-poisoned-gemini"),
        ):
            monkeypatch.setenv(env_key, env_val)

        # 1. Real Anthropic SDK: explicit api_key + gateway-only header auth (no x-api-key leak!)
        ant_reqs: list[httpx.Request] = []

        def _ant_handler(req: httpx.Request) -> httpx.Response:
            ant_reqs.append(req)
            return httpx.Response(
                200,
                json={
                    "id": "msg_real_ant_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Anthropic real SDK ok"}],
                    "usage": {"input_tokens": 12, "output_tokens": 4},
                },
            )

        ant_http_1 = httpx.Client(transport=httpx.MockTransport(_ant_handler))
        ant_client_1 = AnthropicClient(
            model="claude-sonnet-4-6",
            api_key="sk-ant-explicit-key",
            http_client=ant_http_1,
            prompt_caching=False,
        )
        try:
            res_ant_1 = ant_client_1.complete([{"role": "user", "content": "ping"}], stream=False)
            assert res_ant_1.content == "Anthropic real SDK ok"
            assert ant_reqs[-1].url.host == "api.anthropic.com"
            assert ant_reqs[-1].headers.get("x-api-key") == "sk-ant-explicit-key"
        finally:
            ant_client_1.close()
            ant_http_1.close()

        ant_http_gw = httpx.Client(transport=httpx.MockTransport(_ant_handler))
        ant_client_gw = AnthropicClient(
            model="claude-sonnet-4-6",
            api_key=None,
            auth_token=None,
            base_url="https://gateway.corp.internal/anthropic",
            default_headers={"Authorization": "Bearer corp-jwt-ant"},
            http_client=ant_http_gw,
            prompt_caching=False,
        )
        try:
            res_ant_gw = ant_client_gw.complete([{"role": "user", "content": "ping"}], stream=False)
            assert res_ant_gw.content == "Anthropic real SDK ok"
            assert ant_reqs[-1].url.host == "gateway.corp.internal"
            assert "x-api-key" not in ant_reqs[-1].headers
            assert ant_reqs[-1].headers.get("authorization") == "Bearer corp-jwt-ant"
        finally:
            ant_client_gw.close()
            ant_http_gw.close()

        # 2. Real Google GenAI SDK: real types.HttpOptions / Content / Tool / ThinkingConfig + gateway sentinel strip
        g_reqs: list[httpx.Request] = []
        g_bodies: list[dict[str, Any]] = []

        def _google_handler(req: httpx.Request) -> httpx.Response:
            g_reqs.append(req)
            g_bodies.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "responseId": "g_real_1",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "plan", "thought": True},
                                    {"text": "Google real SDK ok"},
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 25,
                        "candidatesTokenCount": 7,
                        "totalTokenCount": 32,
                        "thoughtsTokenCount": 3,
                    },
                },
            )

        g_http_gw = httpx.Client(transport=httpx.MockTransport(_google_handler))
        g_client = GoogleGenAIClient(
            model="gemini-2.5-pro",
            api_key=None,
            base_url="https://gateway.corp.internal/gemini",
            api_version="v1beta",
            default_headers={"Authorization": "Bearer corp-jwt-google"},
            reasoning_effort="medium",
            http_client=g_http_gw,
        )
        try:
            res_g = g_client.complete(
                [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": "Say hello."},
                ],
                tools=_sample_tools(),
                stream=False,
            )
            assert res_g.content == "Google real SDK ok"
            assert res_g.reasoning == "plan"
            assert res_g.usage.prompt_tokens == 25
            assert res_g.usage.reasoning_tokens == 3
            assert g_reqs[-1].url.host == "gateway.corp.internal"
            assert "x-goog-api-key" not in g_reqs[-1].headers
            assert g_reqs[-1].headers.get("authorization") == "Bearer corp-jwt-google"
            body = g_bodies[-1]
            assert body.get("tools") and body["tools"][0]["functionDeclarations"][0]["name"] == "read_file"
            thinking_wire = body.get("generationConfig", {}).get("thinkingConfig", {})
            assert thinking_wire.get("includeThoughts", thinking_wire.get("include_thoughts")) is True
            assert thinking_wire.get("thinkingBudget", thinking_wire.get("thinking_budget")) == 8192
        finally:
            g_client.close()
            g_http_gw.close()

        # 3. Real OpenAI SDK: gateway-only auth strips sentinel Bearer & ignores poisoned OPENAI_* env vars
        oai_reqs: list[httpx.Request] = []

        def _oai_handler(req: httpx.Request) -> httpx.Response:
            oai_reqs.append(req)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-real-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "OpenAI real SDK ok"},
                        }
                    ],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
                },
            )

        oai_http_gw = httpx.Client(transport=httpx.MockTransport(_oai_handler))
        oai_client = OpenAIClient(
            model="gpt-4o",
            api_key=None,
            base_url="https://gateway.corp.internal/openai/v1",
            default_headers={"X-Corp-Gateway-Token": "gw-tok-123"},
            http_client=oai_http_gw,
        )
        try:
            res_oai = oai_client.complete([{"role": "user", "content": "ping"}], stream=False)
            assert res_oai.content == "OpenAI real SDK ok"
            assert oai_reqs[-1].url.host == "gateway.corp.internal"
            assert "authorization" not in oai_reqs[-1].headers
            assert "openai-organization" not in oai_reqs[-1].headers
            assert "openai-project" not in oai_reqs[-1].headers
            assert oai_reqs[-1].headers.get("x-corp-gateway-token") == "gw-tok-123"
        finally:
            oai_client.close()
            oai_http_gw.close()

