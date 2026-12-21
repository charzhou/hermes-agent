"""Turn admission, blocking-pool isolation, cancellation and ordered storage."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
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
)
from hermes_core.agent._turn_lock import TurnLock
from hermes_core.runtime import ExecutionPools, current_run_context
from hermes_core.runtime.execution import run_storage


class _Client(LLMClient):
    provider_name = "test"
    model = "offline"
    api_mode = "chat_completions"

    def complete(self, messages, **options):
        return LLMResponse(content="done", usage=UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5))


def _config(sid="session"):
    return AgentConfig(provider=ProviderConfig(model="offline"), session_id=sid)


def _pools(stack):
    return ExecutionPools(*(
        stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix=prefix))
        for prefix in ("models", "tools", "db")
    ))


async def test_thread_affinity_order_and_context(tmp_path):
    seen, events = [], []
    owner = threading.get_ident()

    def observe(operation):
        ctx = current_run_context()
        seen.append((operation, threading.current_thread().name, ctx.session_id, ctx.turn_id))

    class Store(SQLiteSessionStore):
        def append_message(self, session_id, message, **kwargs):
            observe(message["role"])
            return super().append_message(session_id, message, **kwargs)

        def add_usage(self, *args, **kwargs):
            observe("usage")
            return super().add_usage(*args, **kwargs)

        def update_prompt(self, *args, **kwargs):
            observe("prompt")
            return super().update_prompt(*args, **kwargs)

    class Client(_Client):
        def complete(self, messages, **kwargs):
            observe("model")
            if messages[-1]["role"] == "tool":
                return super().complete(messages)
            return LLMResponse(
                tool_calls=[ToolCall("t1", "query", "{}")], finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    def query(args):
        observe("invoke")
        return {"ok": True}

    registry = ToolRegistry()
    registry.register("query", "custom", {}, query)
    with ExitStack() as stack:
        pools = _pools(stack)
        db = stack.enter_context(Store(tmp_path / "turn.db"))
        scope = ScopedSessionStore(db, "one")
        async with AIAgent(
            _config(), tool_registry=registry, llm_client=Client(), session_store=scope, execution_pools=pools,
            event_callback=lambda e: events.append((threading.get_ident(), e)),
        ) as agent:
            result = await agent.arun_conversation("go")
            assert result.completed and result.usage["total_tokens"] == 7
            assert not result.metadata.get("persistence_errors")
        assert [operation for operation, *_ in seen] == [
            "prompt", "user", "model", "usage", "assistant", "invoke", "tool", "model", "usage", "assistant",
        ]
        for op, thread, session_id, turn_id in seen:
            assert thread.startswith({"model": "models", "invoke": "tools"}.get(op, "db"))
            assert (session_id, turn_id) == ("session", result.turn_id)
        assert all(tid == owner for tid, _ in events)
        assert events[-1][1].type == EventType.TURN_END
        record = scope.get_session("session")
        assert record.total_tokens == 7 and record.message_revision == 4
        assert [row["role"] for row in record.messages] == ["user", "assistant", "tool", "assistant"]
        assert ScopedSessionStore(db, "two").get_session("session") is None
        # Lifetime remains with the host even after the agent is closed.
        for executor in (pools.model, pools.tools, pools.storage):
            assert executor.submit(int, 7).result() == 7


async def test_blocked_tools_do_not_starve_model_or_store():
    release = threading.Event()
    with ExitStack() as stack:
        pools = _pools(stack)
        started = threading.Event()

        def wait():
            started.set()
            release.wait(4)

        busy = pools.tools.submit(wait)
        try:
            assert await asyncio.to_thread(started.wait, 1)
            async with AIAgent(_config(), tool_registry=ToolRegistry(), llm_client=_Client(), execution_pools=pools) as agent:
                result = await asyncio.wait_for(agent.arun_conversation("test"), 2)
                assert result.completed and not busy.done()
        finally:
            release.set()


async def test_blocked_sqlite_writer_does_not_block_other_turns_or_reorder_writes(tmp_path):
    with ExitStack() as stack:
        pools = _pools(stack)
        db = stack.enter_context(SQLiteSessionStore(tmp_path / "locked.db"))
        agent = AIAgent(
            _config(), tool_registry=ToolRegistry(), llm_client=_Client(), execution_pools=pools, session_store=db,
        )
        blocker = stack.enter_context(SQLiteSessionStore(tmp_path / "locked.db"))
        blocker._conn.execute("BEGIN IMMEDIATE")
        try:
            task = asyncio.create_task(agent.arun_conversation("queued"))
            for _ in range(100):
                await asyncio.sleep(0.002)
                if agent.system_prompt is not None:
                    break
            assert not task.done() and agent.system_prompt is not None
            async with AIAgent(_config("other"), tool_registry=ToolRegistry(), llm_client=_Client()) as other:
                assert (await other.arun_conversation("ok")).completed
            assert not task.done()
        finally:
            blocker._conn.execute("ROLLBACK")
        assert (await task).completed
        await agent.aclose()
        record = db.get_session("session")
        assert record.system_prompt and [r["role"] for r in record.messages] == ["user", "assistant"]


async def test_cancelled_write_drains_before_turn_handoff():
    start, release, committed = threading.Event(), threading.Event(), threading.Event()
    lock = TurnLock()

    def write():
        start.set()
        release.wait(3)
        committed.set()

    with ThreadPoolExecutor(1) as pool:
        async def first():
            async with lock:
                await run_storage(ExecutionPools(storage=pool), write)

        async def second():
            async with lock:
                assert committed.is_set()

        t1 = asyncio.create_task(first())
        try:
            assert await asyncio.to_thread(start.wait, 1)
            t2 = asyncio.create_task(second())
            for _ in range(2):
                t1.cancel()
                await asyncio.sleep(0)
                assert not t1.done() and not t2.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await t1
        await asyncio.wait_for(t2, 1)


async def test_turn_lock_withdrawal_after_handoff_preserves_next_waiter():
    lock = TurnLock()
    order = []

    async def turn(index):
        async with lock:
            order.append(index)

    with lock:
        tasks = [asyncio.create_task(turn(i)) for i in range(30)]
        await asyncio.sleep(0)
        for t in tasks[1::2]:
            t.cancel()
        await asyncio.sleep(0)
    # The permit is already in transit, but the first task hasn't resumed.
    tasks[0].cancel()
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 2)
    assert order == list(range(2, 30, 2))
    with lock:
        pass


async def test_many_queued_turns_do_not_consume_default_workers():
    started, release = asyncio.Event(), asyncio.Event()

    class Native(_Client):
        async def acomplete(self, messages, **kwargs):
            if not started.is_set():
                started.set()
                await release.wait()
            return self.complete(messages)

    async with AIAgent(_config(), llm_client=Native(), tool_registry=ToolRegistry()) as agent:
        tasks = [asyncio.create_task(agent.arun_conversation(str(i))) for i in range(64)]
        await started.wait()
        await asyncio.sleep(0)
        assert len(agent._turn_lock._waiters) == 63
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 5)
        assert all(result.completed for result in results)
        assert [r["content"] for r in agent.history if r["role"] == "user"] == list(map(str, range(64)))


async def test_store_exception_still_reaches_result_and_stream():
    class Broken(InMemorySessionStore):
        def add_usage(self, *args, **kwargs):
            raise OSError("read only")

    with ThreadPoolExecutor(1) as pool:
        async with AIAgent(
            _config(), session_store=Broken(), llm_client=_Client(), tool_registry=ToolRegistry(),
            execution_pools=ExecutionPools(storage=pool),
        ) as agent:
            result = await agent.arun_conversation("sync-like")
            events = [e async for e in agent.astream("stream")]
        assert events[-1].data["persistence_errors"] == result.metadata["persistence_errors"] == ["add_usage: OSError"]


async def test_hook_installed_midstream_sees_later_deltas_only():
    forwarded = []

    class Burst(_Client):
        def complete(self, messages, **opts):
            opts["on_text_delta"]("a")
            agent.hook_registry.register("on_event", lambda event: forwarded.append(event))
            opts["on_text_delta"]("b")
            opts["on_thinking_delta"]("c")
            return LLMResponse(content="ab")

    async with AIAgent(_config(), llm_client=Burst(), tool_registry=ToolRegistry()) as agent:
        result = await agent.arun_conversation("go")
        assert result.final_response == "ab"
    assert [e.text for e in forwarded if e.type in (EventType.TEXT_DELTA, EventType.THINKING_DELTA)] == ["b", "c"]


def test_subclass_observes_deltas_without_public_callbacks():
    observed = []

    class Monitor(AIAgent):
        def _emit_event(self, event, **kwargs):
            observed.append(event)
            super()._emit_event(event, **kwargs)

    class Burst(_Client):
        def complete(self, messages, **opts):
            opts["on_text_delta"]("complete")
            return LLMResponse(content="complete")

    with Monitor(_config(), llm_client=Burst(), tool_registry=ToolRegistry()) as agent:
        assert agent.chat("go") == "complete"
    assert [e.text for e in observed if e.type == EventType.TEXT_DELTA] == ["complete"]


async def test_turn_lock_handoff_across_threads_and_loops():
    order = []
    lock = TurnLock()
    started = threading.Event()

    def sync():
        started.set()
        with lock:
            order.append("sync")

    async def coroutine(label):
        async with lock:
            order.append(label)

    async with lock:
        loop = asyncio.get_running_loop()
        first = loop.run_in_executor(None, sync)
        assert await asyncio.to_thread(started.wait, 1)
        async with asyncio.timeout(3):
            while len(lock._waiters) < 1:
                await asyncio.sleep(0)
            middle = asyncio.create_task(coroutine("same loop"))
            await asyncio.sleep(0)
            last = loop.run_in_executor(None, lambda: asyncio.run(coroutine("another loop")))
            while len(lock._waiters) < 3:
                await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(first, middle, last), 3)
    assert order == ["sync", "same loop", "another loop"]


@pytest.mark.parametrize("blocked_role", ["user", "assistant"])
@pytest.mark.parametrize("batch_size", [1, 8])
async def test_cancelled_turn_during_commit_resumes_from_durable_snapshot(tmp_path, blocked_role, batch_size):
    started, release = threading.Event(), threading.Event()

    class Store(SQLiteSessionStore):
        def append_message(self, session_id, message, **kwargs):
            super().append_message(session_id, message, **kwargs)
            if message["role"] == blocked_role and not release.is_set():
                started.set()
                assert release.wait(4)

    with ThreadPoolExecutor(1) as pool, Store(tmp_path / "interrupted.db") as store:
        async with AIAgent(
            _config(), tool_registry=ToolRegistry(), llm_client=_Client(), session_store=store,
            execution_pools=ExecutionPools(storage=pool, storage_batch_size=batch_size),
        ) as agent:
            # Force the hard-cancel path that a timed-out stream shutdown can take.
            turn = asyncio.create_task(agent._arun_conversation_native("first"))
            try:
                assert await asyncio.to_thread(started.wait, 1)
                turn.cancel()
                await asyncio.sleep(0)
                assert not turn.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await turn
            record = store.get_session("session")
            assert record.message_revision == agent._message_revision
            assert [m for m in agent.history if m["role"] != "system"] == record.messages
            result = await agent.arun_conversation("second")
            assert result.completed and not result.metadata.get("persistence_errors")
            assert any("first" in m["content"] for m in result.messages if m["role"] == "user")
            # SQLite also attaches persistence timestamps to newly appended rows.
            actual = [(m["role"], m["content"]) for m in agent.history if m["role"] != "system"]
            assert actual == [(m["role"], m["content"]) for m in store.get_session("session").messages]


async def test_cancel_after_reconfigure_commit_finishes_closing_old_client():
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class SlowClose(_Client):
        async def aclose(self):
            started.set()
            await release.wait()
            closed.set()

    async with AIAgent(_config(), client_factory=lambda cfg: SlowClose(), tool_registry=ToolRegistry()) as agent:
        assert (await agent.arun_conversation("first")).completed
        task = asyncio.create_task(agent.areconfigure(llm_client=_Client()))
        try:
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set() and type(agent._llm_client) is _Client
        assert (await agent.arun_conversation("next")).completed


async def test_batched_events_preserve_order_and_independent_metadata():
    class Burst(_Client):
        async def acomplete(self, messages, **opts):
            for i in range(257):
                opts["on_text_delta"](str(i))
            return self.complete(messages)

    async with AIAgent(_config(), llm_client=Burst(), tool_registry=ToolRegistry()) as agent:
        events = [event async for event in agent.astream("go")]
    deltas = [event for event in events if event.type == EventType.TEXT_DELTA]
    assert [event.text for event in deltas] == list(map(str, range(257)))
    original = dict(deltas[0].data)
    deltas[0].data.clear()
    assert original["model"] == "offline" and original["attempt_id"]
    assert all(event.data == original for event in deltas[1:])
    assert events[-1].type == EventType.TURN_END


async def test_storage_batch_preserves_context_order_exceptions_and_cancellation():
    marker = contextvars.ContextVar("marker")
    started, release = threading.Event(), threading.Event()
    writes = []

    class CountingPool(ThreadPoolExecutor):
        submissions = 0

        def submit(self, *args, **kwargs):
            self.submissions += 1
            return super().submit(*args, **kwargs)

    def persist(i):
        if i == 0:
            started.set()
            assert release.wait(3)
        writes.append((i, marker.get()))
        if i == 2:
            raise OSError("single write failure")
        return i * 2

    with CountingPool(1) as executor:
        pools = ExecutionPools(storage=executor, storage_batch_size=4)

        async def one(i):
            marker.set(i)
            return await run_storage(pools, persist, i)

        tasks = [asyncio.create_task(one(i)) for i in range(9)]
        try:
            assert await asyncio.to_thread(started.wait, 1)
            tasks[1].cancel()
            await asyncio.sleep(0)
            assert not tasks[1].done() and not tasks[0].done()
        finally:
            release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 3)
        assert executor.submissions == 3
        assert writes == [(i, i) for i in range(9)]
        assert isinstance(results[1], asyncio.CancelledError) and isinstance(results[2], OSError)
        assert results[0] == 0 and results[3:] == [6, 8, 10, 12, 14, 16]
        assert await run_storage(pools, int, "42") == 42 and executor.submissions == 4


async def test_storage_batch_belongs_to_host_and_loop():
    with ThreadPoolExecutor(1) as executor:
        pools = ExecutionPools(storage=executor, storage_batch_size=8)

        async def batch(key):
            outputs = await asyncio.gather(*(run_storage(pools, str, (key, i)) for i in range(12)))
            assert outputs == [str((key, i)) for i in range(12)]

        await asyncio.gather(batch(1), asyncio.to_thread(asyncio.run, batch(2)))
    with pytest.raises(RuntimeError, match="shutdown"):
        await run_storage(pools, str, 23)


@pytest.mark.parametrize("size", [0, -1, True, 2.5])
def test_invalid_storage_batch_size_rejected(size):
    with pytest.raises(ValueError, match="positive integer"):
        ExecutionPools(storage_batch_size=size)
    with pytest.raises(ValueError, match="storage executor"):
        ExecutionPools(storage_batch_size=2)


@pytest.mark.parametrize("stage", ["update_messages", "update_prompt"])
async def test_cancelled_compression_finishes_publishing_durable_result(tmp_path, stage):
    from hermes_core import DefaultContextEngine

    started, release, arm = threading.Event(), threading.Event(), threading.Event()
    events = []

    class Engine(DefaultContextEngine):
        def should_compress(self, **kwargs):
            return True

        def compress(self, messages, **kwargs):
            self._previous_summary = "abbreviated"
            self.compression_count += 1
            return [{"role": "user", "content": "abbreviated"}]

    class Store(SQLiteSessionStore):
        def update_messages(self, *args, **kwargs):
            super().update_messages(*args, **kwargs)
            self.pause("update_messages")

        def update_prompt(self, *args, **kwargs):
            super().update_prompt(*args, **kwargs)
            self.pause("update_prompt")

        def pause(self, operation):
            if arm.is_set() and stage == operation:
                started.set()
                assert release.wait(4)

    with ThreadPoolExecutor(1) as executor, Store(tmp_path / "compression.db") as store:
        async with AIAgent(
            _config(), llm_client=_Client(), tool_registry=ToolRegistry(), session_store=store,
            context_engine=Engine(context_length=32000), event_callback=events.append,
            execution_pools=ExecutionPools(storage=executor, storage_batch_size=4),
        ) as agent:
            assert (await agent.arun_conversation("start")).completed
            await agent.areconfigure(system_prompt="new rules after compression")
            arm.set()
            task = asyncio.create_task(agent._arun_conversation_native("again"))
            try:
                assert await asyncio.to_thread(started.wait, 1)
                task.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            saved = store.get_session("session")
            assert saved.messages == agent.history and saved.messages[0]["content"] == "abbreviated"
            assert saved.system_prompt == agent.system_prompt and "new rules after compression" in agent.system_prompt
            assert agent.context_engine.compression_count == 1
            assert agent.context_engine._previous_summary == "abbreviated"
            done = [e for e in events if e.type == EventType.COMPRESSION_END]
            assert len(done) == 1 and done[0].data["compressed"]


@pytest.mark.parametrize("stage", ["tool", "usage"])
async def test_cancel_during_write_preserves_completed_effects_and_usage(stage):
    started, release = threading.Event(), threading.Event()
    effects, events = [], []

    class Store(InMemorySessionStore):
        def pause(self, operation):
            if stage == operation and not started.is_set():
                started.set()
                assert release.wait(4)

        def add_usage(self, *args, **kwargs):
            super().add_usage(*args, **kwargs)
            self.pause("usage")

        def append_message(self, session_id, message, **kwargs):
            super().append_message(session_id, message, **kwargs)
            if message["role"] == "tool":
                self.pause("tool")

    class Client(_Client):
        def complete(self, messages, **opts):
            if messages[-1]["content"] != "start":
                return super().complete(messages)
            return LLMResponse(
                tool_calls=[ToolCall(f"c{i}", "record", f'{{"i":{i}}}') for i in range(2)],
                finish_reason="tool_calls", usage=UsageInfo(prompt_tokens=99, completion_tokens=2, total_tokens=101),
            )

    def record(args):
        effects.append(args["i"])
        return {"saved": args["i"]}

    registry = ToolRegistry()
    registry.register("record", "custom", {"parameters": {"type": "object", "properties": {"i": {"type": "integer"}}}}, record)
    store = Store()
    with ThreadPoolExecutor(1) as executor:
        async with AIAgent(
            _config(), llm_client=Client(), tool_registry=registry, session_store=store, event_callback=events.append,
            execution_pools=ExecutionPools(storage=executor, storage_batch_size=8),
        ) as agent:
            turn = asyncio.create_task(agent._arun_conversation_native("start"))
            try:
                assert await asyncio.to_thread(started.wait, 1)
                turn.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await turn
            saved = store.get_session("session")
            assert saved.total_tokens == agent.session_usage["total_tokens"] == 101
            assert agent.context_engine.last_prompt_tokens == 99
            assert len([event for event in events if event.type == EventType.USAGE]) == 1
            if stage == "tool":
                assert sorted(effects) == [0, 1]
                assert [m["tool_call_id"] for m in saved.messages if m["role"] == "tool"] == ["c0", "c1"]
                assert agent.history == saved.messages
                assert (await agent.arun_conversation("resume")).completed
                assert sorted(effects) == [0, 1]
            else:
                assert not effects
