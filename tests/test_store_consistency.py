"""Storage contracts for concurrent agents and resume."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from hermes_core import InMemorySessionStore, MessageRecord, ScopedSessionStore, SQLiteSessionStore
from hermes_core.runtime.fast_json import fast_dumps, fast_loads


@pytest.fixture(params=["memory", "sqlite"])
def backend(request, tmp_path):
    store = InMemorySessionStore() if request.param == "memory" else SQLiteSessionStore(tmp_path / "sessions.db")
    yield store
    store.close()


def test_record_preserves_storage_fields_and_detaches_nested_content(backend):
    content = [{"type": "text", "text": "original"}]
    backend.append_message("s", MessageRecord("user", content, token_count=10, timestamp=123, metadata={"info": "abc"}))
    content[0]["text"] = "changed"
    row = backend.get_session("s").messages[0]
    assert row["content"][0]["text"] == "original"
    assert (row["timestamp"], row["token_count"], row["metadata"]) == (123, 10, {"info": "abc"})


def test_concurrent_scoped_counters_and_snapshot_guard(backend):
    scoped = ScopedSessionStore(backend, "tenant")
    other = ScopedSessionStore(backend, "other")
    rec = scoped.create_session("s", metadata={"host": "ok"})
    other.create_session("s")
    scoped.append_message("s", {"role": "user", "content": "original", "timestamp": 123})

    def worker(i):
        scoped.add_usage("s", {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 5})
        scoped.update_prompt("s", "sys", system_message="remember")
        scoped.append_message("s", {"role": "assistant", "content": str(i)})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(20)))
    with pytest.raises(RuntimeError, match="revision"):
        scoped.update_messages("s", [], expected_revision=rec.message_revision)
    final = scoped.get_session("s")
    assert len(final.messages) == 21 and final.messages[0]["timestamp"] == 123
    assert (final.input_tokens, final.output_tokens, final.total_tokens) == (40, 20, 100)
    assert final.metadata == {"host": "ok", "_hermes_system_message": "remember"}
    assert other.get_session("s").total_tokens == 0
    assert not other.get_session("s").messages
    assert scoped.search_messages("original")[0].timestamp == 123


def test_scoped_generic_store_pages_past_other_tenants():
    class Generic(InMemorySessionStore):
        _supports_tenant_scoping = False

    inner = Generic()
    tenant, other = ScopedSessionStore(inner, "target"), ScopedSessionStore(inner, "other")
    for i in range(3):
        tenant.append_message(str(i), {"role": "user", "content": "receipt", "timestamp": i + 1})
    for i in range(510):
        other.append_message(str(i), {"role": "user", "content": "receipt", "timestamp": i + 10})
    assert [r.session_id for r in tenant.list_sessions(limit=1, offset=1)] == ["1"]
    assert len(tenant.search_messages("receipt", limit=3)) == 3


def test_lossless_big_integer_json_and_sqlite(backend):
    data = {"doc": [18446744073709551617, -9223372036854775809]}
    for raw in (fast_dumps(data), fast_dumps(data).encode(), memoryview(fast_dumps(data).encode())):
        assert fast_loads(raw) == data
    backend.create_session("s", metadata=data)
    assert backend.get_session("s").metadata == data


def test_sqlite_legacy_counters_backfilled_once(tmp_path):
    import sqlite3
    from contextlib import closing

    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE sessions(
                session_id TEXT PRIMARY KEY, system_prompt TEXT, model TEXT, parent_session_id TEXT, title TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}',
                input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0, tool_call_count INTEGER NOT NULL DEFAULT 0);
            INSERT INTO sessions(session_id,created_at,updated_at,input_tokens,output_tokens,system_prompt)
            VALUES ('s',123,124,27,8,'legacy');
        """)
    with SQLiteSessionStore(path) as store:
        rec = store.get_session("s")
        assert rec.total_tokens == 35 and rec.message_revision == 0 and rec.system_prompt == "legacy"
        store.append_message("s", {"role": "user", "content": "after migration"})
        store.add_usage("s", {"prompt_tokens": 1, "total_tokens": 3})
    with SQLiteSessionStore(path) as store:
        assert store.get_session("s").total_tokens == 38
        assert store.get_session("s").messages[0]["content"] == "after migration"
