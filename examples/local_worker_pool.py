"""Offline host example: sticky worker processes and tenant-scoped warm sessions.

One coordinator owns the entire queue. All tools are disabled. If multiple
coordinators or shared writable resources are needed, claim them in the host
before restoring a session (docs/local-sqlite-workers.md).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

from hermes_core import (
    AgentConfig,
    AIAgent,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ScopedSessionStore,
    SQLiteSessionStore,
    ToolRegistry,
)
from hermes_core.runtime import ExecutionPools


@dataclass(frozen=True, slots=True)
class Job:
    # Supplied by a trusted host after user and conversation authorization.
    tenant: str
    session: str
    prompt: str

    @property
    def affinity(self) -> str:
        # Avoid Python's per-process randomized hash and delimiter collisions.
        key = json.dumps([self.tenant, self.session], separators=(",", ":"))
        return hashlib.sha256(key.encode()).hexdigest()


class OfflineClient(LLMClient):
    model = "offline"
    api_mode = "chat_completions"
    provider_name = "demo"

    def complete(self, messages, **kwargs):
        # This example's gateway understands the opaque header. No SDK default
        # is changed and no user or credential is encoded directly in the key.
        assert kwargs["extra_headers"]["X-Session-Affinity"] == kwargs["session_id"]
        prompts = [m["content"] for m in messages if m["role"] == "user"]
        return LLMResponse(content=" / ".join(prompts))


async def _serve(pipe: Connection, path: Path, slot: int, max_active: int) -> None:
    # Nothing with connections or threads crosses the spawn boundary.
    with ExitStack() as stack:
        store = stack.enter_context(SQLiteSessionStore(path))
        pools = ExecutionPools(
            model=stack.enter_context(ThreadPoolExecutor(4, thread_name_prefix="model")),
            tools=stack.enter_context(ThreadPoolExecutor(2, thread_name_prefix="tool")),
            storage=stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="store")),
            storage_batch_size=8,
        )
        agents: dict[str, AIAgent] = {}
        clients: dict[str, LLMClient] = {}
        limit = asyncio.Semaphore(max_active)
        async with AsyncExitStack() as resources:
            async def run_session(group):
                async with limit:
                    head = group[0][1]
                    key = head.affinity
                    # Here each tenant has exactly one credential, route and TLS
                    # profile. Include all three identities when they can vary.
                    if head.tenant not in clients:
                        client = await resources.enter_async_context(OfflineClient())
                        # Built-in provider adapters also expose await client.awarmup().
                        clients[head.tenant] = client
                    if key not in agents:
                        client = clients[head.tenant]
                        route = replace(
                            ProviderConfig(model=client.model),
                            default_headers={"X-Session-Affinity": key},
                        )
                        config = AgentConfig(provider=route, session_id=key)
                        scoped = ScopedSessionStore(store, head.tenant)

                        def restore():
                            return AIAgent(
                                config, llm_client=client, tool_registry=ToolRegistry(),
                                session_store=scoped, execution_pools=pools,
                            )

                        agent = await asyncio.get_running_loop().run_in_executor(pools.storage, restore)
                        agents[key] = await resources.enter_async_context(agent)
                    agent = agents[key]
                    for sequence, job in group:
                        result = await agent.arun_conversation(job.prompt)
                        if not result.completed or result.metadata.get("persistence_errors"):
                            raise RuntimeError("Reconcile the pending task before retrying")
                        output[sequence] = (slot, result.final_response)

            # Only this worker can mutate its assigned sessions until it exits.
            while True:
                try:
                    batch = await asyncio.to_thread(pipe.recv)
                except EOFError:
                    return
                if batch is None:
                    return
                groups = defaultdict(list)
                output = {}
                for sequence, job in batch:
                    groups[job.affinity].append((sequence, job))
                async with asyncio.TaskGroup() as group:
                    for jobs in groups.values():
                        group.create_task(run_session(jobs))
                await asyncio.to_thread(pipe.send, output)


def _worker(pipe: Connection, path: Path, slot: int, max_active: int) -> None:
    with pipe:
        asyncio.run(_serve(pipe, path, slot, max_active))


class LocalWorkers:
    """Small, finite session set. Dispatch batches from a single owner thread."""

    def __init__(self, path: Path, count: int, *, max_active: int = 8):
        if count < 1 or max_active < 1 or not path.is_absolute():
            raise ValueError("Supply positive concurrency limits and an absolute path")
        self.path = path
        self.count = count
        self.max_active = max_active
        self.workers = []
        self.failed = False

    def __enter__(self):
        if self.workers or self.failed:
            raise RuntimeError("Worker pool already active or awaiting reconciliation")
        # Finish schema initialization once before any worker opens the file.
        with SQLiteSessionStore(self.path):
            pass
        ctx = multiprocessing.get_context("spawn")
        try:
            for slot in range(self.count):
                owner, child = ctx.Pipe()
                process = ctx.Process(target=_worker, args=(child, self.path, slot, self.max_active))
                try:
                    process.start()
                except BaseException:
                    owner.close()
                    raise
                finally:
                    child.close()
                self.workers.append((owner, process))
        except BaseException:
            self.close()
            raise
        return self

    def run(self, jobs: list[Job]):
        if self.failed or len(self.workers) != self.count:
            raise RuntimeError("Worker pool unavailable. Reconcile any incomplete jobs before restarting.")
        queues = [[] for _ in self.workers]
        for sequence, job in enumerate(jobs):
            if not job.tenant or not job.session:
                raise ValueError("Missing host identity")
            queues[int(job.affinity, 16) % self.count].append((sequence, job))
        try:
            for (pipe, _), batch in zip(self.workers, queues, strict=True):
                pipe.send(batch)
            outputs = {}
            for pipe, _ in self.workers:
                if not pipe.poll(30):
                    raise TimeoutError("Worker did not reply. Check its state before retrying.")
                outputs.update(pipe.recv())
            return [outputs[i] for i in range(len(jobs))]
        except BaseException:
            # A late pipe reply cannot be accepted as a later batch's result.
            self.failed = True
            raise

    def close(self) -> None:
        for pipe, process in self.workers:
            try:
                pipe.send(None)
            except (EOFError, BrokenPipeError, OSError):
                pass
            finally:
                pipe.close()
        for _, process in self.workers:
            process.join()
            process.close()
        self.workers.clear()

    def __exit__(self, *exc):
        self.close()


def main() -> None:
    with TemporaryDirectory() as tmp:
        path = Path(tmp).resolve() / "sessions.db"
        with LocalWorkers(path, 2) as workers:
            first = workers.run([Job("A", "s", "first"), Job("B", "s", "separate"), Job("A", "s", "second")])
            second = workers.run([Job("A", "s", "third"), Job("B", "s", "next")])
            assert first[0][0] == first[2][0] == second[0][0]
            assert second[0][1] == "first / second / third"
            assert second[1][1] == "separate / next"
            print("Warm sessions:", second)
        # Change the worker count only after the old owners have stopped.
        with LocalWorkers(path, 1) as workers:
            resumed = workers.run([Job("A", "s", "resumed")])
            assert resumed == [(0, "first / second / third / resumed")]
            print("Recovered after handoff:", resumed)


if __name__ == "__main__":
    main()
