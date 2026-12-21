"""Exercise the real OpenAI SDK against a two-frame loopback SSE server. No upstream calls."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, suppress

import httpx
from hermes_core import AgentConfig, AIAgent, EventType, OpenAIClient, ProviderConfig, ToolRegistry


def frame(text: str, finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl_loopback", "object": "chat.completion.chunk", "model": "bench", "created": 1,
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
    }
    if finish:
        payload["usage"] = {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22}
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


class Server:
    first = frame("o")
    last = frame("k", "stop") + b"data: [DONE]\n\n"
    headers = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\n"
        + f"Content-Length: {len(first) + len(last)}\r\n\r\n".encode()
    )

    def __init__(self):
        self.inflight = self.peak = self.opened = 0
        self.delay = 0.002
        self.requests: list[bytes] = []

    async def serve(self, reader, writer):
        self.opened += 1
        try:
            while True:
                headers = await reader.readuntil(b"\r\n\r\n")
                fields = dict(line.split(b": ", 1) for line in headers.lower().split(b"\r\n")[1:] if line)
                body = await reader.readexactly(int(fields[b"content-length"]))
                assert json.loads(body)["stream"]
                self.requests.append(body)
                self.inflight += 1
                self.peak = max(self.peak, self.inflight)
                try:
                    await asyncio.sleep(self.delay * 0.8)
                    writer.write(self.headers + self.first)
                    await writer.drain()
                    await asyncio.sleep(self.delay * 0.2)
                    writer.write(self.last)
                    await writer.drain()
                finally:
                    self.inflight -= 1
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()


async def batch(client, server, n, active=0):
    server.requests.clear()
    server.peak = server.opened = 0
    config = ProviderConfig(model="bench", max_retries=0, request_timeout=15)
    limit = asyncio.Semaphore(active) if active else None

    async def run(agent):
        deltas = []

        def observe(event):
            if event.type is EventType.TEXT_DELTA:
                deltas.append((event.text, (time.perf_counter() - start) * 1000))

        if limit is None:
            result = await agent.arun_conversation("hello", event_callback=observe)
        else:
            async with limit:
                result = await agent.arun_conversation("hello", event_callback=observe)
        assert result.completed and result.final_response == "ok", result.error
        assert result.usage["total_tokens"] == 22 and result.api_calls == 1
        assert [d[0] for d in deltas] == ["o", "k"] and not result.metadata.get("persistence_errors")
        return deltas[0][1], (time.perf_counter() - start) * 1000

    async with AsyncExitStack() as stack:
        agents = [
            await stack.enter_async_context(AIAgent(
                AgentConfig(provider=config, session_id=f"bench-{i}"),
                llm_client=client, tool_registry=ToolRegistry(),
            )) for i in range(n)
        ]
        # Keep the prompt byte-identical even if an A/B run crosses midnight.
        for agent in agents:
            agent._session_start_date = "2026-12-21"
        start = time.perf_counter()
        results = await asyncio.gather(*(run(agent) for agent in agents))
    assert len(server.requests) == n and server.inflight == 0
    first, finish = map(sorted, zip(*results))
    p95 = math.ceil(n * 0.95) - 1
    return first[p95], finish[p95], finish[-1], server.peak, server.opened


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 64, 128])
    parser.add_argument("--delay-ms", type=float, default=250)
    parser.add_argument("--connections", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0, help="sync executor size, zero uses asyncio's default")
    parser.add_argument("--active", type=int, default=0, help="host admission limit, zero admits all")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--transport", choices=["sync", "async"], default="async")
    args = parser.parse_args()
    if args.rounds < 1 or min(args.sessions) < 1 or args.delay_ms < 0 or args.connections < 1 or args.active < 0:
        parser.error("Invalid workload")
    if args.workers < 0 or (args.workers and args.transport != "sync"):
        parser.error("--workers requires the sync transport and a non-negative size")
    if args.workers:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(args.workers))

    server = Server()
    limit = args.connections
    opts = dict(trust_env=False, limits=httpx.Limits(
        max_connections=limit, max_keepalive_connections=limit, keepalive_expiry=60,
    ))
    async with AsyncExitStack() as stack:
        listener = await stack.enter_async_context(
            await asyncio.start_server(server.serve, "127.0.0.1", 0, backlog=limit)
        )
        url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}/v1"
        if args.transport == "sync":
            options = {"http_client": stack.enter_context(httpx.Client(**opts))}
        else:
            options = {"async_http_client": await stack.enter_async_context(httpx.AsyncClient(**opts))}
        client = OpenAIClient(model="bench", api_key="loopback", base_url=url, **options)
        stack.push_async_callback(client.aclose)
        await batch(client, server, 1)
        # Exercise increasing loads before timing the shared SDK client.
        # Closed SSE streams may still need a new TCP connection per request.
        for n in range(64, max(args.sessions), 64):
            await batch(client, server, n, args.active)
        await batch(client, server, max(args.sessions), args.active)
        server.delay = args.delay_ms / 1000
        for n in args.sessions:
            sample = None
            runs = []
            for _ in range(args.rounds):
                runs.append(await batch(client, server, n, args.active))
                digest = hashlib.sha256(b"\n".join(sorted(server.requests))).hexdigest()
                if sample is not None:
                    assert digest == sample
                sample = digest
            first, end, total, peak, opened = map(statistics.median, zip(*runs))
            print(json.dumps(dict(
                transport=args.transport, sessions=n, delay_ms=args.delay_ms, rounds=args.rounds,
                p95_first_ms=round(first, 2), p95_complete_ms=round(end, 2), batch_ms=round(total, 2),
                turns_per_sec=round(1000 * n / total, 2), peak=peak, new_connections=opened,
                limit=limit, active=args.active, workers=args.workers, requests=sample,
            )), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
