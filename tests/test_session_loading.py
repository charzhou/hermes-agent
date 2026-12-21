"""Regression checks for session replay and lightweight browse projections."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from hermes_core import InMemorySessionStore, ScopedSessionStore, SQLiteSessionStore
from hermes_core.runtime.fast_json import fast_loads
from hermes_core.tools.builtin.session_search import session_search_tool


def test_json_long_digits_in_text_and_numbers():
    # Numbers embedded in a JSON string must stay text. Outside a string they
    # must remain precise, including when an array starts with a string.
    identifier = 18446744073709551617
    for value in (f'"quoted" {identifier} 订单', ["x", identifier], {"id": identifier}, identifier):
        raw = json.dumps(value, ensure_ascii=False)
        for data in (raw, raw.encode(), bytearray(raw.encode()), memoryview(raw.encode())):
            assert fast_loads(data) == value
    # JSON escaped lone surrogates require the standard library fallback.
    assert fast_loads('"18446744073709551617\\ud800"') == "18446744073709551617\ud800"
    with pytest.raises(json.JSONDecodeError):
        fast_loads('"18446744073709551617" {}')


def test_sqlite_replay_projection_keeps_order_and_all_fields(tmp_path):
    path = tmp_path / "sessions.db"
    messages = [
        {"role": "user", "content": "消息" * 4096, "timestamp": 100},
        {
            "role": "assistant",
            "content": [{"text": "part"}],
            "timestamp": 99,
            "name": "agent",
            "reasoning": "summary",
            "reasoning_details": [{"item": 1}],
            "finish_reason": "tool_calls",
            "tool_calls": [{"id": "t1", "function": {"name": "demo", "arguments": "{}"}}],
            "metadata": {"trace": 18446744073709551617},
            "token_count": 0,
            "google_content_parts": [{"nested": [1, 2]}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": None, "timestamp": 98},
    ]
    with SQLiteSessionStore(path) as store:
        store.update_messages("s", messages)
    with SQLiteSessionStore(path) as store:
        assert store.get_session("s").messages == messages
        assert store.create_session("s").messages == messages
        assert store.list_sessions()[0].messages == messages
        assert store.search_messages("part")[0].message_index == 1


@pytest.fixture(params=["memory", "sqlite"])
def backend(request, tmp_path):
    store = InMemorySessionStore() if request.param == "memory" else SQLiteSessionStore(tmp_path / "browse.db")
    with closing(store):
        yield store


def test_browse_projection_matches_full_snapshots_and_redaction(backend):
    scoped = ScopedSessionStore(backend, "team")
    other = ScopedSessionStore(backend, "another")
    other.append_message("multimodal", {"role": "user", "content": "private"})
    scoped.create_session("empty")
    scoped.append_message("no-user", {"role": "assistant", "content": "private"})
    scoped.create_session("multimodal", title="team title")
    scoped.update_messages("multimodal", [
        {"role": "user", "content": "  "},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "user", "content": [{"text": "first"}, {"text": "part"}]},
        {"role": "user", "content": "later"},
    ])
    scoped.update_messages("long", [
        {"role": "user", "content": " " + "字" * 200},
        *[{"role": "assistant", "content": "unneeded"} for _ in range(300)],
    ])
    scoped.create_session("current", title="private")

    class FullListing(ScopedSessionStore):
        pass

    def browse(store):
        calls = []

        def redact(text):
            calls.append(text)
            return f"filtered({text})"

        result = session_search_tool(store=store, current_session_id="current", redactor=redact)
        return result, calls

    result, calls = browse(scoped)
    assert (result, calls) == browse(FullListing(backend, "team"))
    assert "private" not in result and "current" not in result
    entries = {row["session_id"]: row for row in json.loads(result)["results"]}
    assert entries["long"]["message_count"] == 301
    assert entries["long"]["preview"] == "filtered(" + "字" * 160 + "...)"
    assert entries["multimodal"]["preview"] == "filtered(first part)"
    assert entries["no-user"]["preview"] == entries["empty"]["preview"] == ""
    assert len(scoped.get_session("long").messages) == 301


def test_browse_respects_host_overrides(backend, monkeypatch):
    scoped = ScopedSessionStore(backend, "team")
    scoped.create_session("private")

    def hide_all(*args, **kwargs):
        return []

    with monkeypatch.context() as patch:
        patch.setattr(scoped, "list_sessions", hide_all)
        assert json.loads(session_search_tool(store=scoped))["count"] == 0
    with monkeypatch.context() as patch:
        patch.setattr(backend, "list_sessions", hide_all)
        assert json.loads(session_search_tool(store=scoped))["count"] == 0
    with monkeypatch.context() as patch:
        patch.setattr(type(backend), "list_sessions", hide_all)
        assert json.loads(session_search_tool(store=scoped))["count"] == 0

    class Restricted(ScopedSessionStore):
        list_sessions = hide_all

    assert json.loads(session_search_tool(store=Restricted(backend, "team")))["count"] == 0


def test_browse_redactor_can_write_after_snapshot(backend):
    backend.append_message("s", {"role": "user", "content": "before"})
    with ThreadPoolExecutor(max_workers=1) as pool:
        def redact(text):
            pool.submit(backend.append_message, "s", {"role": "user", "content": "after"}).result(timeout=3)
            return text

        result = json.loads(session_search_tool(store=backend, redactor=redact))
    assert result["results"][0]["message_count"] == 1
    assert len(backend.get_session("s").messages) == 2


def test_browse_sqlite_stops_decoding_after_first_text(tmp_path, monkeypatch):
    with SQLiteSessionStore(tmp_path / "browse.db") as store:
        store.update_messages("s", [{"role": "user", "content": str(i)} for i in range(100)])
        decode = store._row_to_message
        decoded = []

        def count(row):
            decoded.append(row)
            return decode(row)

        monkeypatch.setattr(store, "_row_to_message", count)
        result = json.loads(session_search_tool(store=store))
        assert len(decoded) == 1
        assert result["results"][0]["message_count"] == 100
