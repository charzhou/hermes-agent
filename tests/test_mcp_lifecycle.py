"""Task ownership, bounded discovery and registration rollback."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from hermes_core import MCPClientManager, MCPServerConfig, ToolRegistry
from hermes_core.tools.mcp import client as module
from hermes_core.tools.mcp.client import MCPServerClient
from hermes_core.tools.mcp.models import MCPToolInfo

CFG = MCPServerConfig(name="fixture", command="offline", timeout_seconds=1.0)


class Fake:
    def __init__(self, cfg):
        self.name = cfg.name
        self.config = cfg
        self.is_connected = False
        self.closed = 0

    async def connect(self):
        self.is_connected = True
        self.loop = asyncio.get_running_loop()
        return [MCPToolInfo(self.name, x, x, "", {}) for x in ("one", "two")]

    async def close(self):
        if self.is_connected:
            assert asyncio.get_running_loop() is self.loop
            self.closed += 1
        self.is_connected = False


async def test_retire_on_reconfigure_and_remove():
    reg = ToolRegistry()
    mgr = MCPClientManager([CFG], registry=reg, client_factory=Fake)
    await mgr.aconnect_all(raise_on_error=True)
    old = mgr.get_client("fixture")
    mgr.add_server(MCPServerConfig(name="fixture", command="new"))
    new = mgr.get_client("fixture")
    assert new.config.command == "new"
    await mgr.aconnect_all(raise_on_error=True)
    mgr.remove_server("fixture")
    await mgr.aclose_all()
    assert old.closed == new.closed == 1
    assert not reg.list_tool_names() and not reg.get_custom_toolsets() and not reg.get_toolset_aliases()


async def test_collision_rolls_back_registry_and_connection():
    reg = ToolRegistry()
    reg.register("two", "app", {}, lambda: "keep")
    mgr = MCPClientManager([CFG], registry=reg, client_factory=Fake)
    with pytest.raises(ValueError):
        await mgr.aconnect_all(raise_on_error=True)
    assert reg.list_tool_names() == ["two"]
    assert not mgr.list_registered_tools()
    assert not mgr.get_client("fixture").is_connected
    await mgr.aclose_all()


async def test_bad_cursor_stops_discovery():
    class Repeat:
        calls = 0

        async def list_tools(self, cursor=None):
            self.calls += 1
            assert self.calls <= 3
            return SimpleNamespace(nextCursor="abc", tools=[])

    client = MCPServerClient(CFG)
    client._session = Repeat()
    with pytest.raises(RuntimeError, match="cursor"):
        await client._discover_tools_locked()


def test_transport_and_session_exit_on_entering_task(monkeypatch):
    tasks = []

    @asynccontextmanager
    async def streams(params):
        tasks.append(asyncio.current_task())
        try:
            yield None, None
        finally:
            tasks.append(asyncio.current_task())

    class Session:
        def __init__(self, *args):
            pass

        async def initialize(self):
            pass

        async def __aenter__(self):
            tasks.append(asyncio.current_task())
            return self

        async def __aexit__(self, *args):
            tasks.append(asyncio.current_task())

        async def list_tools(self):
            return SimpleNamespace(tools=[])

    monkeypatch.setattr(module, "_require_mcp_sdk", lambda: (Session, SimpleNamespace))
    monkeypatch.setattr(module, "_require_stdio_transport", lambda: streams)
    for _ in range(2):
        tasks.clear()
        with MCPClientManager([CFG]) as mgr:
            assert mgr.get_client("fixture").is_connected
        assert len(tasks) == 4 and len(set(tasks)) == 1


async def test_close_invalidates_inflight_connection():
    started = asyncio.Event()

    class Slow(Fake):
        async def connect(self):
            started.set()
            await asyncio.sleep(5)
            return await super().connect()

    reg = ToolRegistry()
    mgr = MCPClientManager([CFG], registry=reg, client_factory=Slow)
    pending = asyncio.create_task(mgr.aconnect_server("fixture"))
    await started.wait()
    await mgr.aclose_all()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not reg.list_tool_names() and not mgr.list_registered_tools()


async def test_owner_loop_rejects_sync_close_and_keeps_host_override():
    reg = ToolRegistry()
    mgr = MCPClientManager([CFG], registry=reg, client_factory=Fake)
    await mgr.aconnect_all(raise_on_error=True)
    with pytest.raises(RuntimeError, match="aclose_all"):
        mgr.close_all()
    replacement = reg.register("one", "app", {}, lambda: "host", override=True)
    with pytest.raises(ValueError, match="conflict"):
        await mgr.aconnect_server("fixture")
    await mgr.aclose_all()
    assert reg.get("one") is replacement
    assert not mgr.get_client("fixture").is_connected


async def test_reconnect_after_background_transport_error(monkeypatch):
    opened = []
    fail = asyncio.Event()

    @asynccontextmanager
    async def streams(params):
        opened.append(params)
        async with asyncio.TaskGroup() as group:
            if len(opened) == 1:

                async def drop():
                    await fail.wait()
                    raise ConnectionError("transport disconnected")

                group.create_task(drop())
            yield None, None

    class Session:
        def __init__(self, *args):
            pass

        async def initialize(self):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            return SimpleNamespace(tools=[])

    monkeypatch.setattr(module, "_require_mcp_sdk", lambda: (Session, SimpleNamespace))
    monkeypatch.setattr(module, "_require_stdio_transport", lambda: streams)
    client = MCPServerClient(CFG)
    await client.connect()
    fail.set()
    await asyncio.wait_for(asyncio.shield(client._owner), 1)
    assert not client.is_connected
    await client.connect()
    assert len(opened) == 2 and client.is_connected
    await client.close()
