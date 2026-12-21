"""Measure SQLite batch latency and event-loop responsiveness with and without offload."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from hermes_core import (
    AgentConfig,
    AIAgent,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    SQLiteSessionStore,
    ToolRegistry,
    UsageInfo,
)
from hermes_core.runtime import ExecutionPools


class Offline(LLMClient):
    provider_name = "offline"
    api_mode = "chat_completions"
    model = "offline"

    def complete(self, messages, **opts):
        return LLMResponse(content="ok", usage=UsageInfo(prompt_tokens=5, completion_tokens=2, total_tokens=7))

    async def acomplete(self, messages, **opts):
        await asyncio.sleep(0.010)
        return self.complete(messages)


def hold_writer(path, ready, hold_ms):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        ready.set()
        time.sleep(hold_ms / 1000)
        conn.rollback()


async def measure(pool, n, rounds, hold_ms, batch_size=1):
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as blocker:
        path = Path(tmp) / "sessions.db"
        async with AsyncExitStack() as stack:
            store = stack.enter_context(SQLiteSessionStore(path))
            cfg = AgentConfig(provider=ProviderConfig(model="offline"))
            pools = ExecutionPools(storage=pool, storage_batch_size=batch_size)
            agents = [
                await stack.enter_async_context(AIAgent(
                    cfg, llm_client=Offline(), tool_registry=ToolRegistry(), session_store=store,
                    execution_pools=pools,
                )) for _ in range(n)
            ]
            samples = []
            for i in range(rounds + 1):
                if hold_ms:
                    ready = threading.Event()
                    writer = blocker.submit(hold_writer, path, ready, hold_ms)
                    assert ready.wait(5)

                async def batch():
                    results = await asyncio.gather(*(agent.arun_conversation("hello") for agent in agents))
                    return results, (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                task = asyncio.create_task(batch())
                lag = 0.0
                while not task.done():
                    tick = time.perf_counter()
                    await asyncio.sleep(0.001)
                    lag = max(lag, (time.perf_counter() - tick) * 1000 - 1)
                results, elapsed = await task
                if hold_ms:
                    writer.result()
                assert all(r.completed and r.usage["total_tokens"] == 7 and not r.metadata.get("persistence_errors")
                           for r in results)
                if i:
                    samples.append((elapsed, lag))
            for agent in agents:
                row = store.get_session(agent.session_id)
                assert row.message_revision == len(row.messages) == 2 * (rounds + 1)
                assert row.total_tokens == 7 * (rounds + 1)
                assert [m["role"] for m in row.messages] == ["user", "assistant"] * (rounds + 1)
            elapsed, lag = map(statistics.median, zip(*samples))
            return dict(
                sessions=n, hold_ms=hold_ms, storage="pool" if pool else "inline",
                storage_batch_size=batch_size, rounds=rounds, batch_ms=round(elapsed, 3), max_lag_ms=round(lag, 3),
            )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 32, 128])
    parser.add_argument("--hold-ms", type=int, default=50)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.sessions) < 1 or args.hold_ms < 0:
        parser.error("Invalid workload")
    with ThreadPoolExecutor(1, thread_name_prefix="db") as pool:
        workloads = [(n, 0) for n in args.sessions]
        if args.hold_ms:
            workloads.append((1, args.hold_ms))
        for n, hold in workloads:
            for executor, size in ((None, 1), (pool, 1), (pool, 8)):
                print(json.dumps(await measure(executor, n, args.rounds, hold, size)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
