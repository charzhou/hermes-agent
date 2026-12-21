"""Exercise Gemini's raw HTTP lifetime with the installed SDK and offline responses."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from hermes_core import GoogleGenAIClient, InterruptToken

_MESSAGES = [{"role": "user", "content": "hello"}]
_OK = b'{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}'


class Body(httpx.AsyncByteStream):
    def __init__(self, wait=False):
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        if not wait:
            self.resume.set()
        self.closes = 0

    async def __aiter__(self):
        self.started.set()
        await self.resume.wait()
        yield b"data: " + _OK + b"\n\n"

    async def aclose(self):
        self.closes += 1


@pytest.mark.parametrize("with_tools,redirect", [(False, False), (True, False), (True, True)])
async def test_interrupt_between_gemini_headers_and_iteration_closes_only_that_call(with_tools, redirect):
    token = InterruptToken()
    first, second = Body(), Body(wait=True)
    # With function declarations the SDK opens HTTP before returning its
    # iterator. Otherwise the first iteration opens it.
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]

    async def reply(request):
        if request.headers["x-session"] == "first":
            if redirect and request.url.path != "/gateway/rewritten":
                return httpx.Response(307, headers={"Location": "/gateway/rewritten"})
            token.cancel()
            body = first
        else:
            body = second
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply), trust_env=False, follow_redirects=True) as http:
        async with GoogleGenAIClient(model="gemini-2.5-flash", api_key="demo", async_http_client=http) as client:
            pending = asyncio.create_task(client.acomplete(_MESSAGES, extra_headers={"X-Session": "second"}))
            try:
                await asyncio.wait_for(second.started.wait(), 2)
                result = await client.acomplete(
                    _MESSAGES, extra_headers={"X-Session": "first"}, is_interrupted=token.is_set,
                    tools=tools if with_tools else None,
                )
                if with_tools:
                    assert not first.started.is_set()
                assert first.closes == 1 and not second.closes
                assert not result.tool_calls and result.finish_reason == "interrupted"
            finally:
                second.resume.set()
                completed = await asyncio.wait_for(pending, 2)
            assert completed.content == "ok" and second.closes == 1
        assert not http.is_closed


async def test_cancelling_gemini_body_read_releases_http_response():
    body = Body(wait=True)

    async def reply(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply), trust_env=False) as http:
        async with GoogleGenAIClient(model="gemini-2.5-flash", api_key="demo", async_http_client=http) as client:
            task = asyncio.create_task(client.acomplete(_MESSAGES))
            await asyncio.wait_for(body.started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert body.closes == 1


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_gemini_does_not_build_unused_transports_from_ambient_tls(monkeypatch, tmp_path, asynchronous):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "absent.pem"))
    monkeypatch.setenv("HTTPS_PROXY", "unsupported://proxy.invalid")

    def reply(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        return httpx.Response(200, content=_OK, headers={"content-type": "application/json"})

    transport = httpx.MockTransport(reply)
    if asynchronous:
        async with httpx.AsyncClient(transport=transport, trust_env=False) as http:
            async with GoogleGenAIClient(model="gemini-2.5-flash", api_key="demo", async_http_client=http) as client:
                await client.awarmup()
                assert (await client.acomplete(_MESSAGES, stream=False)).content == "ok"
    else:
        with httpx.Client(transport=transport, trust_env=False) as http:
            with GoogleGenAIClient(model="gemini-2.5-flash", api_key="demo", http_client=http) as client:
                client.warmup()
                assert client.complete(_MESSAGES, stream=False).content == "ok"
