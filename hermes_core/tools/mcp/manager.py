"""Per-instance, thread-safe MCP client manager binding servers to a ``ToolRegistry``.

Replaces legacy global MCP manager state with an instantiable ``MCPClientManager``
driven strictly by injected ``list[MCPServerConfig]`` and bound to a single
``ToolRegistry`` instance.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from hermes_core.config import MCPServerConfig
from hermes_core.tools.mcp.client import MCPServerClient
from hermes_core.tools.mcp.models import (
    MCPServerState,
    MCPServerStatus,
    MCPToolInfo,
)
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

logger = logging.getLogger(__name__)


class MCPClientManager:
    """Manages MCP server connections and registers discovered tools into one ``ToolRegistry``.

    - Strictly per-instance (zero global client registry).
    - Supports both async lifecycle (``aconnect_all`` / ``aclose_all``) and
      synchronous lifecycle (``connect_all`` / ``close_all`` via a lazy private
      background event loop thread started only when needed).
    - Never starts background threads or touches disk on ``__init__``.
    """

    def __init__(
        self,
        servers: Sequence[MCPServerConfig] = (),
        registry: Optional[ToolRegistry] = None,
        *,
        client_factory: Optional[Callable[[MCPServerConfig], MCPServerClient]] = None,
    ) -> None:
        self._registry = registry
        self._client_factory = client_factory or MCPServerClient
        self._lock = threading.RLock()
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPServerClient] = {}
        self._registered_by_server: dict[str, list[str]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._owns_loop: bool = False
        self._client_loops: dict[str, asyncio.AbstractEventLoop] = {}

        for cfg in servers:
            self.add_server(cfg)

    @property
    def registry(self) -> Optional[ToolRegistry]:
        return self._registry

    def bind_registry(self, registry: ToolRegistry) -> None:
        """Bind (or rebind) the target ``ToolRegistry`` for MCP tool registration."""
        with self._lock:
            self._registry = registry

    def add_server(self, config: MCPServerConfig) -> None:
        """Register an ``MCPServerConfig`` with this manager (does not connect yet)."""
        with self._lock:
            self._configs[config.name] = config
            if config.name not in self._clients:
                self._clients[config.name] = self._client_factory(config)

    def remove_server(self, name: str) -> None:
        """Unregister server tools and remove its config from this manager."""
        with self._lock:
            self._deregister_server_tools_locked(name)
            self._configs.pop(name, None)
            self._clients.pop(name, None)

    def list_servers(self) -> list[str]:
        with self._lock:
            return list(self._configs.keys())

    def get_client(self, name: str) -> Optional[MCPServerClient]:
        with self._lock:
            return self._clients.get(name)

    def status(self) -> dict[str, MCPServerState]:
        with self._lock:
            return {name: client.state for name, client in self._clients.items()}

    def list_registered_tools(self, server_name: Optional[str] = None) -> list[str]:
        with self._lock:
            if server_name is not None:
                return list(self._registered_by_server.get(server_name, ()))
            out: list[str] = []
            for names in self._registered_by_server.values():
                out.extend(names)
            return out

    # ------------------------------------------------------------------
    # Lazy private event loop for sync callers
    # ------------------------------------------------------------------

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(
                target=_runner,
                name="hermes-mcp-loop",
                daemon=True,
            )
            thread.start()
            ready.wait(timeout=5.0)
            self._loop = loop
            self._loop_thread = thread
            self._owns_loop = True
            return loop

    def _run_on_loop(self, coro: Any, *, timeout: Optional[float] = None) -> Any:
        loop = self._ensure_loop()
        fut: concurrent.futures.Future[Any] = asyncio.run_coroutine_threadsafe(
            coro, loop
        )
        return fut.result(timeout=timeout)

    def _stop_loop(self) -> None:
        with self._lock:
            owns = self._owns_loop
            loop = self._loop if owns else None
            thread = self._loop_thread if owns else None
            if owns:
                self._loop = None
                self._loop_thread = None
                self._owns_loop = False
            self._client_loops.clear()
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=2.0)
            try:
                loop.close()
            except RuntimeError:
                pass

    # ------------------------------------------------------------------
    # ToolRegistry registration / deregistration
    # ------------------------------------------------------------------

    def _make_tool_handler(
        self, client: MCPServerClient, info: MCPToolInfo
    ) -> Callable[[dict[str, Any], ToolExecutionContext], Any]:
        """Build a handler that works cleanly from both sync worker threads and async loops."""

        def _call_on_owner_loop(
            args: dict[str, Any],
            ctx: Optional[ToolExecutionContext],
            *,
            prefer_async: bool,
        ) -> Any:
            if ctx is not None and ctx.interrupt_token is not None and ctx.interrupt_token.is_interrupted():
                return tool_error("MCP tool execution interrupted.", interrupted=True)
            if not client.is_connected:
                return tool_error(
                    f"MCP server '{client.name}' is not connected (status={client.state.status})."
                )
            call_timeout = float(client.config.timeout_seconds)

            with self._lock:
                owner_loop = self._client_loops.get(client.name) or self._loop

            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None

            if owner_loop is not None and not owner_loop.is_closed():
                if running is owner_loop:
                    # Caller is already on the MCP session's owning event loop.
                    return client.call_tool(
                        info.original_name, args, timeout=call_timeout
                    )
                cfut = asyncio.run_coroutine_threadsafe(
                    client.call_tool(info.original_name, args, timeout=call_timeout),
                    owner_loop,
                )
                if prefer_async and running is not None:
                    # Native async caller (ToolExecutor.aexecute) on a different loop.
                    return asyncio.wrap_future(cfut)
                # Synchronous caller (ToolExecutor.execute on worker thread OR sync call from
                # another loop): block on the concurrent.futures.Future directly — NEVER call
                # asyncio.run() or wrap_future into a foreign loop!
                return cfut.result(timeout=call_timeout + 5.0)

            return client.call_tool(info.original_name, args, timeout=call_timeout)

        def _handler(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> Any:
            return _call_on_owner_loop(args, ctx, prefer_async=False)

        async def _ahandler(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> Any:
            res = _call_on_owner_loop(args, ctx, prefer_async=True)
            if asyncio.isfuture(res) or asyncio.iscoroutine(res):
                return await res
            return res

        _handler._hermes_async_handler = _ahandler  # type: ignore[attr-defined]
        return _handler

    def _register_server_tools_locked(
        self,
        client: MCPServerClient,
        tools: Sequence[MCPToolInfo],
    ) -> list[str]:
        self._deregister_server_tools_locked(client.name)
        if self._registry is None:
            return []

        toolset_name = f"mcp-{client.name}"
        registered: list[str] = []
        for info in tools:
            schema = {
                "name": info.registered_name,
                "description": info.description,
                "parameters": info.input_schema,
            }
            self._registry.register(
                name=info.registered_name,
                toolset=toolset_name,
                schema=schema,
                handler=self._make_tool_handler(client, info),
                check_fn=lambda _ctx=None, _c=client: _c.is_connected,
                is_async=False,
                description=info.description,
                is_builtin=False,
            )
            registered.append(info.registered_name)

        self._registry.register_toolset(
            toolset_name,
            tools=registered,
            description=f"MCP tools from server '{client.name}'",
        )
        if client.name != toolset_name:
            self._registry.register_toolset_alias(client.name, toolset_name)
        self._registered_by_server[client.name] = registered
        return registered

    def _deregister_server_tools_locked(self, server_name: str) -> None:
        names = self._registered_by_server.pop(server_name, [])
        if self._registry is None:
            return
        for name in names:
            self._registry.unregister(name)

    # ------------------------------------------------------------------
    # Async lifecycle API
    # ------------------------------------------------------------------

    async def aconnect_server(self, name: str) -> list[MCPToolInfo]:
        """Connect one configured server asynchronously and register its tools."""
        with self._lock:
            client = self._clients.get(name)
            if client is None:
                raise KeyError(f"Unknown MCP server: '{name}'")
        running_loop = asyncio.get_running_loop()
        tools = await client.connect()
        with self._lock:
            self._client_loops[name] = running_loop
            if self._loop is None:
                self._loop = running_loop
                self._owns_loop = False
            self._register_server_tools_locked(client, tools)
        return tools

    async def aconnect_all(
        self, *, raise_on_error: bool = False
    ) -> dict[str, list[MCPToolInfo]]:
        """Connect all configured servers and register discovered tools into ``self.registry``."""
        with self._lock:
            names = list(self._configs.keys())
        discovered: dict[str, list[MCPToolInfo]] = {}
        for name in names:
            try:
                discovered[name] = await self.aconnect_server(name)
            except Exception as exc:
                logger.warning("Failed to connect MCP server '%s': %s", name, exc)
                if raise_on_error:
                    raise
                discovered[name] = []
        return discovered

    async def adisconnect_server(self, name: str) -> None:
        """Disconnect one server and deregister its tools from ``self.registry``."""
        with self._lock:
            client = self._clients.get(name)
            self._deregister_server_tools_locked(name)
            self._client_loops.pop(name, None)
        if client is not None:
            await client.close()

    async def aclose_all(self) -> None:
        """Disconnect all servers and deregister all MCP tools."""
        with self._lock:
            clients = list(self._clients.items())
            for name in list(self._registered_by_server):
                self._deregister_server_tools_locked(name)
            self._client_loops.clear()
            if not self._owns_loop:
                self._loop = None
        for _, client in clients:
            try:
                await client.close()
            except Exception as exc:
                logger.debug("Error closing MCP client '%s': %s", client.name, exc)

    async def acall_tool(
        self,
        server_name: str,
        original_tool_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> str:
        with self._lock:
            client = self._clients.get(server_name)
        if client is None:
            raise KeyError(f"Unknown MCP server: '{server_name}'")
        return await client.call_tool(
            original_tool_name, arguments, timeout=timeout
        )

    # ------------------------------------------------------------------
    # Sync lifecycle API (uses lazy private event loop)
    # ------------------------------------------------------------------

    def connect_server(self, name: str) -> list[MCPToolInfo]:
        """Synchronously connect one configured server and register its tools."""
        with self._lock:
            cfg = self._configs.get(name)
        if cfg is None:
            raise KeyError(f"Unknown MCP server: '{name}'")
        return self._run_on_loop(
            self.aconnect_server(name),
            timeout=float(cfg.timeout_seconds) + 10.0,
        )

    def connect_all(
        self, *, raise_on_error: bool = False
    ) -> dict[str, list[MCPToolInfo]]:
        """Synchronously connect all configured servers on this manager's private loop."""
        with self._lock:
            if not self._configs:
                return {}
            total_timeout = sum(
                float(cfg.timeout_seconds) for cfg in self._configs.values()
            ) + 15.0
        return self._run_on_loop(
            self.aconnect_all(raise_on_error=raise_on_error),
            timeout=total_timeout,
        )

    def disconnect_server(self, name: str) -> None:
        """Synchronously disconnect one server and deregister its tools."""
        with self._lock:
            has_loop = self._loop is not None and not self._loop.is_closed()
        if has_loop:
            self._run_on_loop(self.adisconnect_server(name), timeout=15.0)
        else:
            with self._lock:
                self._deregister_server_tools_locked(name)
                client = self._clients.get(name)
                if client is not None:
                    client.state.status = MCPServerStatus.DISCONNECTED

    def close_all(self) -> None:
        """Synchronously disconnect all servers, deregister tools, and stop the loop thread."""
        with self._lock:
            has_loop = self._loop is not None and not self._loop.is_closed()
        if has_loop:
            try:
                self._run_on_loop(self.aclose_all(), timeout=15.0)
            except Exception as exc:
                logger.debug("Error closing MCP clients on private loop: %s", exc)
            finally:
                self._stop_loop()
        else:
            with self._lock:
                for name in list(self._registered_by_server):
                    self._deregister_server_tools_locked(name)
                for client in self._clients.values():
                    client.state.status = MCPServerStatus.DISCONNECTED

    # ------------------------------------------------------------------
    # Context manager ergonomics
    # ------------------------------------------------------------------

    def __enter__(self) -> MCPClientManager:
        self.connect_all()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close_all()

    async def __aenter__(self) -> MCPClientManager:
        await self.aconnect_all()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose_all()


__all__ = [
    "MCPClientManager",
]
