"""Offline wall-clock benchmark for complete turns. Run with the same interpreter on both revisions."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace

from hermes_core import (
    AgentConfig,
    AIAgent,
    EventType,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ScopedSessionStore,
    SQLiteSessionStore,
    ToolCall,
    ToolRegistry,
    UsageInfo,
    register_builtin_tools,
)
from hermes_core._accel import HAS_NATIVE
from hermes_core.providers.anthropic_adapter import stream_anthropic_with_callbacks
from hermes_core.providers.base import StreamCallbacks
from hermes_core.providers.google_genai_adapter import stream_google_genai_with_callbacks
from hermes_core.tools.builtin.session_search import session_search_tool

ROUTE = ProviderConfig(model="offline", context_length=256_000)
CHUNK = "甲乙丙丁"
DELTAS = 16_384


class Client(LLMClient):
    provider_name = "offline"
    api_mode = "chat_completions"
    model = "offline"

    def __init__(self, tool: str = "", delay: float = 0.0):
        self.tool = tool
        self.delay = delay
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        usage = UsageInfo(prompt_tokens=25, completion_tokens=3, total_tokens=28)
        if self.tool and messages[-1]["role"] == "user":
            call = ToolCall(f"call_{self.calls}", self.tool, "{}")
            return LLMResponse(tool_calls=[call], finish_reason="tool_calls", usage=usage)
        if self.tool:
            result = json.loads(messages[-1]["content"])
            if self.tool == "session_search":
                assert result["count"] == 10
                assert all(row["message_count"] == 2000 for row in result["results"])
            else:
                assert result == {"value": 42}
        return LLMResponse(content="done", usage=usage)


def history(pairs, text, tool=False):
    rows = []
    for i in range(pairs):
        rows.append({"role": "user", "content": f"{i} {text}"})
        if tool:
            call = ToolCall(f"old_{i}", "lookup", "{}")
            rows.extend([
                {"role": "assistant", "content": None, "tool_calls": [call.to_openai_dict()]},
                {"role": "tool", "name": "lookup", "content": '{"value":42}', "tool_call_id": call.id},
            ])
        rows.append({"role": "assistant", "content": text})
    return rows


class StreamClient(Client):
    """Supply decoded events to the real adapters without making network calls."""

    def complete(self, messages, **kwargs):
        cb = StreamCallbacks(on_text_delta=kwargs["on_text_delta"], is_interrupted=kwargs["is_interrupted"])
        if self.model == "anthropic":
            events = chain(
                [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}],
                repeat({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": CHUNK}}, DELTAS),
                [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}}, {"type": "message_stop"}],
            )
            sdk = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: events))
            return stream_anthropic_with_callbacks(sdk, {}, callbacks=cb)
        events = chain(
            repeat({"candidates": [{"content": {"parts": [{"text": CHUNK}]}}]}, DELTAS),
            [{"candidates": [{"finish_reason": "STOP"}]}],
        )
        sdk = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **_: events))
        return stream_google_genai_with_callbacks(sdk, model=self.model, contents=[], config=None, callbacks=cb)


async def measure_stream(model, rounds):
    timings = []
    client = StreamClient()
    client.model = model
    for sample in range(rounds + 1):
        async with AIAgent(AgentConfig(provider=ROUTE), llm_client=client, tool_registry=ToolRegistry()) as agent:
            count = 0
            end = None
            start = time.perf_counter_ns()
            async for event in agent.astream("hello"):
                if event.type is EventType.TEXT_DELTA:
                    count += 1
                elif event.type is EventType.TURN_END:
                    end = event
            elapsed = time.perf_counter_ns() - start
            assert end and end.data["completed"] and end.text == CHUNK * DELTAS and count == DELTAS
            if sample:
                timings.append(elapsed / 1e6)
    return statistics.median(timings)


async def measure(case, root, rounds):
    browse = case == "browse-sqlite"
    cold = case == "cold-default"
    delay = 0.050 if case == "wait-50ms" else 0.0
    tool = "session_search" if browse else "lookup" if case == "tool" else ""
    batch = 2 if browse or delay else 12
    rows = {
        "text": (256, "Review this short message."),
        "async": (256, "Review this short message."),
        "wait-50ms": (256, "Review this short message."),
        "cjk": (64, "数据分析" * 256),
        "tool": (64, "Review tool results."),
    }.get(case)
    seed = history(*rows, tool=bool(tool)) if rows else []
    durations = []
    store = SQLiteSessionStore(root / "bench.db") if browse else InMemorySessionStore()
    try:
        sessions = ScopedSessionStore(store, "bench")
        if browse:
            archive = history(1000, "x" * 128)
            for i in range(10):
                sid = f"archive_{i}"
                sessions.create_session(sid)
                sessions.update_messages(sid, archive)
            # Separate direct tool cost from the full agent + two model calls below.
            samples = []
            for _ in range(rounds + 1):
                start = time.perf_counter_ns()
                result = session_search_tool(store=sessions)
                samples.append((time.perf_counter_ns() - start) / 1e6)
                assert json.loads(result)["count"] == 10
            print(f"{'browse-tool-only':18} {statistics.median(samples[1:]):10.4f}", flush=True)
        for sample in range(rounds + 1):
            client = Client(tool, delay)
            config = AgentConfig(provider=ROUTE, session_id="active")
            if cold:
                start = time.perf_counter_ns()
                for _ in range(batch):
                    with AIAgent(config, llm_client=client) as agent:
                        result = agent.run_conversation("hello")
                elapsed = time.perf_counter_ns() - start
            else:
                if sample == 0:
                    sessions.create_session("active")
                sessions.update_messages("active", seed)
                registry = ToolRegistry()
                if browse:
                    register_builtin_tools(registry, include_toolsets=("session_search",))
                elif tool:
                    registry.register("lookup", "demo", {"description": "lookup"}, lambda args: {"value": 42})
                with AIAgent(config, session_store=sessions, llm_client=client, tool_registry=registry) as agent:
                    _ = agent.enabled_tool_names
                    start = time.perf_counter_ns()
                    for _ in range(batch):
                        if case == "async":
                            result = await agent.arun_conversation("hello")
                        else:
                            result = agent.run_conversation("hello")
                        assert result.completed and not result.metadata.get("persistence_errors")
                    elapsed = time.perf_counter_ns() - start
            assert client.calls == batch * (2 if tool else 1)
            assert result.completed and result.final_response == "done"
            assert result.usage["total_tokens"] == (56 if tool else 28)
            if sample:
                durations.append(elapsed / (batch * 1e6))
    finally:
        store.close()
    return statistics.median(durations)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(f"Native: {HAS_NATIVE}. Median of {args.rounds} batches, ms/operation. One warmup batch excluded.")
    with tempfile.TemporaryDirectory() as tmp:
        for case in ("cold-default", "short", "text", "async", "tool", "cjk", "browse-sqlite", "wait-50ms"):
            ms = await measure(case, Path(tmp), args.rounds)
            print(f"{case:18} {ms:10.4f}", flush=True)
        for model in ("anthropic", "gemini"):
            ms = await measure_stream(model, args.rounds)
            print(f"{'stream-' + model:18} {ms:10.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
