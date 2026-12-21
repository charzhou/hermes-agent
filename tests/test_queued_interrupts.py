"""Hard cancellation must reach work queued behind a busy host executor."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from hermes_core import (
    AgentConfig,
    AIAgent,
    DefaultContextEngine,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ToolCall,
    ToolRegistry,
)
from hermes_core.runtime import ExecutionPools


class _OccupiedPool(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=1)
        self.started = threading.Event()
        self.queued = threading.Event()
        self.release = threading.Event()
        self.blocker = super().submit(self._hold_worker)

    def _hold_worker(self):
        self.started.set()
        return self.release.wait(10)

    def submit(self, *args, **kwargs):
        future = super().submit(*args, **kwargs)
        self.queued.set()
        return future

    async def interrupt_queued_turn(self, agent):
        try:
            assert await asyncio.to_thread(self.started.wait, 3)
            turn = asyncio.create_task(agent.arun_conversation("go"))
            assert await asyncio.to_thread(self.queued.wait, 3)
            assert not turn.done()
            agent.interrupt("stop before dispatch", hard_cancel=True)
        finally:
            self.release.set()
        result = await asyncio.wait_for(turn, 3)
        assert self.blocker.result(timeout=3)
        assert result.interrupted and not result.completed


class _Client(LLMClient):
    provider_name = model = "offline"
    api_mode = "chat_completions"

    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        return LLMResponse(tool_calls=[ToolCall("c1", "write_note", "{}")], finish_reason="tool_calls")


async def test_interrupt_queued_sync_model_skips_request():
    client = _Client()
    with _OccupiedPool() as pool:
        async with AIAgent(
            AgentConfig(provider=ProviderConfig(model="offline")),
            llm_client=client, tool_registry=ToolRegistry(), execution_pools=ExecutionPools(model=pool),
        ) as agent:
            await pool.interrupt_queued_turn(agent)
    assert client.calls == 0


async def test_interrupt_queued_context_tool_skips_side_effect():
    writes = []

    class Engine(DefaultContextEngine):
        def get_tools(self):
            return [{"type": "function", "function": {"name": "write_note", "parameters": {"type": "object"}}}]

        def handle_tool_call(self, name, args, **kwargs):
            writes.append(name)
            return "ok"

    client = _Client()
    with _OccupiedPool() as pool:
        async with AIAgent(
            AgentConfig(provider=ProviderConfig(model="offline")),
            llm_client=client, context_engine=Engine(), tool_registry=ToolRegistry(),
            execution_pools=ExecutionPools(tools=pool),
        ) as agent:
            await pool.interrupt_queued_turn(agent)
    assert client.calls == 1
    assert writes == []
