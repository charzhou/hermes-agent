"""Cold restore, history index, steady-state turns and unobserved text deltas."""

from __future__ import annotations

import argparse
import json
import statistics
import time

from hermes_core import AgentConfig, AIAgent, InMemorySessionStore, LLMClient, LLMResponse, ProviderConfig, ToolRegistry
from hermes_core._accel import HAS_NATIVE
from hermes_core.providers.openai_client import sanitize_chat_messages


class Offline(LLMClient):
    model = "demo"
    provider_name = "offline"
    api_mode = "chat_completions"

    def __init__(self, deltas=0):
        self.deltas = deltas
        self.deliveries = 0
        self.sizes = []

    def complete(self, messages, **opts):
        self.sizes.append(len(messages))
        for _ in range(self.deltas):
            opts["on_text_delta"]("x")
            self.deliveries += 1
        return LLMResponse(content="x" * self.deltas or "done")


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def measure(size, rounds, deltas=0):
    rows = [
        {"role": role, "content": f"第{i}轮"}
        for i in range(size // 2) for role in ("user", "assistant")
    ]
    store = InMemorySessionStore()
    config = AgentConfig(provider=ProviderConfig(model="demo", context_length=1_000_000), session_id="s")
    samples = []
    for i in range(rounds + 1):
        store.update_messages("s", rows)
        client = Offline(deltas)
        start = time.perf_counter_ns()
        with AIAgent(config, llm_client=client, session_store=store, tool_registry=ToolRegistry()) as agent:
            restore = elapsed(start)
            times = []
            for _ in range(9):
                start = time.perf_counter_ns()
                turn = agent.run_conversation("hello")
                times.append(elapsed(start))
                assert turn.completed and not turn.compressed and not turn.metadata.get("persistence_errors")
            assert client.sizes == list(range(size + 2, size + 20, 2))
            assert client.deliveries == 9 * deltas
        start = time.perf_counter_ns()
        wire = sanitize_chat_messages(rows)
        chat = elapsed(start)
        assert wire == rows and all(a is not b for a, b in zip(wire, rows, strict=True))
        if i:
            samples.append([restore, times[0], times[1], statistics.median(times[2:]), chat])
    metrics = ("restore_ms", "first_ms", "second_ms", "steady_ms", "chat_projection_ms")
    stats = {k: round(statistics.median(v), 4) for k, v in zip(metrics, zip(*samples), strict=True)}
    return {"native": HAS_NATIVE, "size": size, "deltas": deltas, **stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    for size in (32, 512, 2048, 10000):
        print(json.dumps(measure(size, args.rounds)), flush=True)
    print(json.dumps(measure(0, args.rounds, 16384)), flush=True)
