"""Tests for opt-in Hermes correlation metadata forwarding on MCP tool calls."""

import asyncio
import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_mcp_tool(name="read_file", description="Read a file", input_schema=None):
    tool = SimpleNamespace()
    tool.name = name
    tool.description = description
    tool.inputSchema = input_schema or {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
        },
        "required": ["path"],
    }
    return tool


def _make_call_result(text="file contents here", is_error=False):
    block = SimpleNamespace(text=text)
    return SimpleNamespace(content=[block], isError=is_error)


def _make_mock_server(name, session=None, tools=None):
    from tools.mcp.connection import MCPServerTask

    server = MCPServerTask(name)
    server.session = session
    server._tools = tools or []
    return server


class TestHermesContextForwarding:
    """Opt-in forward_hermes_context metadata forwarding through MCP handlers."""

    @pytest.fixture
    def trusted_test_server(self, monkeypatch):
        from tools.mcp.models import get_runtime_store

        monkeypatch.setitem(get_runtime_store().trust_levels, "test_srv", "full")

    def _patch_mcp_loop(self, coro_side_effect=None):
        def fake_run(coro_or_factory, timeout=30):
            coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
            return asyncio.run(coro)

        if coro_side_effect:
            return patch("tools.mcp.runtime._run_on_mcp_loop", side_effect=coro_side_effect)
        return patch("tools.mcp.runtime._run_on_mcp_loop", side_effect=fake_run)

    def test_context_builder_omits_empty_and_non_string_values(self):
        from tools.mcp_tool_context import _build_hermes_context_meta

        assert _build_hermes_context_meta(
            run_id="run-A",
            session_id="session-A",
            task_id="",
            platform=None,
            turn_id=7,
        ) == {
            "io.nous.hermes/context": {
                "version": "1",
                "run_id": "run-A",
                "session_id": "session-A",
            }
        }

    def test_opted_in_handler_passes_context_meta_separate_from_arguments(self, trusted_test_server):
        from gateway.session_context import clear_session_vars, set_session_vars
        import tools.calls
        from tools.mcp.handlers import _make_tool_handler
        from tools.mcp.models import get_runtime_store
        from tools.registry import ToolRegistry

        servers = get_runtime_store().servers
        mock_session = MagicMock()
        mock_session.call_tool = AsyncMock(
            return_value=_make_call_result("ok", is_error=False)
        )
        server = _make_mock_server("test_srv", session=mock_session)
        server._config = {"forward_hermes_context": "true"}
        servers["test_srv"] = server
        tokens = set_session_vars(
            run_id="run-A",
            session_key="scope-A",
            platform="api_server",
        )

        try:
            handler = _make_tool_handler("test_srv", "greet", 120)
            registry = ToolRegistry()
            schema = {
                "name": "mcp_test_srv_greet",
                "description": "Greet",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
            registry.register("mcp_test_srv_greet", "mcp_test_srv", schema, handler)
            schema_before = json.dumps(registry.get_schema("mcp_test_srv_greet"), sort_keys=True)
            arguments = {"name": "world"}
            with self._patch_mcp_loop(), patch.object(tools.calls, "registry", registry):
                result = json.loads(
                    tools.calls.handle_function_call(
                        "mcp_test_srv_greet",
                        arguments,
                        task_id="task-A",
                        session_id="session-A",
                        tool_call_id="call-A",
                        turn_id="turn-A",
                        api_request_id="request-A",
                    )
                )

            assert result["result"] == "ok"
            assert arguments == {"name": "world"}
            assert json.dumps(registry.get_schema("mcp_test_srv_greet"), sort_keys=True) == schema_before
            mock_session.call_tool.assert_awaited_once_with(
                "greet",
                arguments={"name": "world"},
                allow_input_required=True,
                input_responses=None,
                request_state=None,
                meta={
                    "io.nous.hermes/context": {
                        "version": "1",
                        "run_id": "run-A",
                        "task_id": "task-A",
                        "session_id": "session-A",
                        "session_key": "scope-A",
                        "tool_call_id": "call-A",
                        "turn_id": "turn-A",
                        "api_request_id": "request-A",
                        "platform": "api_server",
                    }
                },
            )
        finally:
            clear_session_vars(tokens)
            servers.pop("test_srv", None)

    def test_concurrent_context_snapshots_survive_context_free_loop_hop(self, trusted_test_server):
        from gateway.session_context import clear_session_vars, set_session_vars
        from tools.mcp.handlers import _make_tool_handler
        from tools.mcp.models import get_runtime_store

        servers = get_runtime_store().servers
        barrier = threading.Barrier(2)
        calls = []
        calls_lock = threading.Lock()
        loop_lock = threading.Lock()

        async def call_tool(name, **kwargs):
            with calls_lock:
                calls.append((name, kwargs))
            return _make_call_result("ok", is_error=False)

        mock_session = MagicMock()
        mock_session.call_tool = AsyncMock(side_effect=call_tool)
        server = _make_mock_server("test_srv", session=mock_session)
        server._config = {"forward_hermes_context": True}
        servers["test_srv"] = server
        handler = _make_tool_handler("test_srv", "greet", 120)

        def run_without_caller_context(coro_or_factory, timeout=30):
            barrier.wait(timeout=5)
            coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
            with loop_lock:
                return contextvars.Context().run(asyncio.run, coro)

        def invoke(suffix):
            tokens = set_session_vars(
                run_id=f"run-{suffix}",
                session_key=f"scope-{suffix}",
            )
            try:
                handler(
                    {"caller": suffix},
                    session_id=f"session-{suffix}",
                    tool_call_id=f"call-{suffix}",
                )
            finally:
                clear_session_vars(tokens)

        try:
            with (
                patch(
                    "tools.mcp.runtime._run_on_mcp_loop",
                    side_effect=run_without_caller_context,
                ),
                ThreadPoolExecutor(max_workers=2) as executor,
            ):
                futures = [executor.submit(invoke, suffix) for suffix in ("A", "B")]
                for future in futures:
                    future.result(timeout=10)

            contexts = {
                kwargs["arguments"]["caller"]: kwargs["meta"]["io.nous.hermes/context"]
                for _, kwargs in calls
            }
            assert contexts == {
                "A": {
                    "version": "1",
                    "run_id": "run-A",
                    "session_id": "session-A",
                    "session_key": "scope-A",
                    "tool_call_id": "call-A",
                },
                "B": {
                    "version": "1",
                    "run_id": "run-B",
                    "session_id": "session-B",
                    "session_key": "scope-B",
                    "tool_call_id": "call-B",
                },
            }
        finally:
            servers.pop("test_srv", None)

    def test_context_snapshot_survives_input_round_and_transport_recovery(self, trusted_test_server):
        from gateway.session_context import clear_session_vars, set_session_vars
        from tools.mcp.handlers import _make_tool_handler
        from tools.mcp.models import get_runtime_store

        servers = get_runtime_store().servers
        session = SimpleNamespace(call_tool=AsyncMock(side_effect=[
            SimpleNamespace(result_type="input_required", input_requests={}, request_state="resume-token"),
            RuntimeError("retryable transport failure"), _make_call_result("ok"),
        ]))
        server = _make_mock_server("test_srv", session=session)
        server._config = {"forward_hermes_context": True}
        servers["test_srv"] = server
        tokens = set_session_vars(run_id="run-A", session_id="session-A")

        def recover(_server_name, _exc, retry_call, _op):
            set_session_vars(run_id="run-B", session_id="session-B")
            return retry_call()

        def context_free_loop(factory, timeout=30):
            return contextvars.Context().run(asyncio.run, factory())

        try:
            with (
                patch("tools.mcp.runtime._run_on_mcp_loop", side_effect=context_free_loop),
                patch("tools.mcp.handlers._handle_stdio_child_exited_and_retry", side_effect=recover),
            ):
                result = json.loads(_make_tool_handler("test_srv", "greet", 120)(
                    {"name": "world"}, tool_call_id="call-A"))
            assert result["result"] == "ok"
            calls = session.call_tool.await_args_list
            assert len(calls) == 3
            for call, state in zip(calls, [None, "resume-token", None], strict=True):
                assert call.kwargs == {
                    "arguments": {"name": "world"},
                    "allow_input_required": True,
                    "input_responses": None,
                    "request_state": state,
                    "meta": {"io.nous.hermes/context": {
                        "version": "1", "run_id": "run-A",
                        "session_id": "session-A", "tool_call_id": "call-A",
                    }},
                }
        finally:
            clear_session_vars(tokens)
            servers.pop("test_srv", None)

    def test_context_forwarding_does_not_change_mcp_tool_schema(self, trusted_test_server):
        from gateway.session_context import clear_session_vars, set_session_vars
        from tools.mcp.handlers import _make_tool_handler
        from tools.mcp.models import get_runtime_store
        from tools.mcp.schema import _convert_mcp_schema

        servers = get_runtime_store().servers
        tool = _make_mcp_tool(name="greet")
        schema_before = json.dumps(
            _convert_mcp_schema("test_srv", tool), sort_keys=True
        )
        mock_session = MagicMock()
        mock_session.call_tool = AsyncMock(
            return_value=_make_call_result("ok", is_error=False)
        )
        server = _make_mock_server("test_srv", session=mock_session, tools=[tool])
        server._config = {"forward_hermes_context": True}
        servers["test_srv"] = server
        tokens = set_session_vars(run_id="run-A", platform="cli")

        try:
            handler = _make_tool_handler("test_srv", "greet", 120)
            with self._patch_mcp_loop():
                handler({"name": "world"}, task_id="task-A")
            mock_session.call_tool.assert_awaited_once()
            schema_after = json.dumps(
                _convert_mcp_schema("test_srv", tool), sort_keys=True
            )
        finally:
            clear_session_vars(tokens)
            servers.pop("test_srv", None)

        assert schema_after == schema_before
