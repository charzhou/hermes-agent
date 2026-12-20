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
        self._connecting: dict[str, asyncio.Task[list[MCPToolInfo]]] = {}
        self._registered_entries: dict[str, dict[str, Any]] = {}
        self._registered_by_server: dict[str, list[str]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._owns_loop: bool = False
        self._retired: list[concurrent.futures.Future[None]] = []
        self._client_loops: dict[str, asyncio.AbstractEventLoop] = {}

        for cfg in servers:
            self.add_server(cfg)

    @property
    def registry(self) -> Optional[ToolRegistry]:
        return self._registry

    def bind_registry(self, registry: ToolRegistry) -> None:
        """Bind (or rebind) the target ``ToolRegistry`` for MCP tool registration."""
        with self._lock:
            if self._registered_by_server and registry is not self._registry:
                raise RuntimeError("Disconnect MCP servers before rebinding the registry")
            self._registry = registry

    def _retire_locked(self, name: str) -> concurrent.futures.Future[None] | None:
        self._deregister_server_tools_locked(name)
        client = self._clients.pop(name, None)
        owner = self._client_loops.pop(name, None)
        pending = self._connecting.pop(name, None)
        self._configs.pop(name, None)
        if client is None or owner is None:
            return None
        if not owner.is_running():
            logger.warning("MCP loop closed before server %s could be retired", name)
            return None
        future = asyncio.run_coroutine_threadsafe(self._close_client(client, owner, pending), owner)
        self._retired = [item for item in self._retired if not item.done()]
        future.add_done_callback(self._log_retirement)
        self._retired.append(future)
        return future

    @staticmethod
    def _log_retirement(future: concurrent.futures.Future[None]) -> None:
        if not future.cancelled() and (error := future.exception()) is not None:
            logger.warning("MCP retirement failed: %s", error)

    def add_server(self, config: MCPServerConfig) -> None:
        """Replace changed configurations with a fresh, disconnected client."""
        with self._lock:
            if self._configs.get(config.name) == config:
                return
            new_client = self._client_factory(config)
            if config.name in self._clients:
                self._retire_locked(config.name)
            self._configs[config.name] = config
            self._clients[config.name] = new_client

    def remove_server(self, name: str) -> None:
        """Remove immediately and queue transport closure on the owning loop."""
        with self._lock:
            self._retire_locked(name)

    async def aremove_server(self, name: str) -> None:
        """Remove and wait for transport cleanup before returning."""
        with self._lock:
            future = self._retire_locked(name)
        if future is not None:
            await asyncio.wrap_future(future)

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
            if self._loop is not None and self._loop.is_running():
                return self._loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner() -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(ready.set)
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
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            coro.close()
            raise RuntimeError("Use the async MCP lifecycle API from the owner event loop")
        fut: concurrent.futures.Future[Any] = asyncio.run_coroutine_threadsafe(
            coro, loop
        )
        try:
            return fut.result(timeout=timeout)
        except TimeoutError:
            fut.cancel()
            raise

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

            if owner_loop is not None and not owner_loop.is_running():
                return tool_error("MCP owner loop is not running.")
            if owner_loop is not None:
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

            return tool_error("MCP server has no active owner loop.")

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
        if self._registry is None:
            return []

        with self._registry.registration_transaction():
            group = f"mcp-{client.name}"
            alias = self._registry.get_toolset_aliases().get(client.name)
            if alias is not None and (alias != group or client.name not in self._registered_by_server):
                raise ValueError(f"MCP toolset alias conflict: {client.name!r}")
            if self._registry.get_custom_toolset(group) is not None and client.name not in self._registered_by_server:
                raise ValueError(f"MCP toolset conflict: {group!r}")
            for name, entry in self._registered_entries.get(client.name, {}).items():
                if self._registry.get(name) is entry:
                    self._registry.unregister(name)
            if len({t.registered_name for t in tools}) != len(tools):
                raise ValueError(f"Duplicate MCP tool names for {client.name!r}")
            for info in tools:
                if info.registered_name in self._registry:
                    raise ValueError(f"MCP tool name conflict: {info.registered_name!r}")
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
            self._registered_entries[client.name] = {n: self._registry.get(n) for n in registered}
        self._registered_by_server[client.name] = registered
        return registered

    def _deregister_server_tools_locked(self, server_name: str) -> None:
        names = self._registered_by_server.pop(server_name, None)
        if self._registry is None or names is None:
            return
        with self._registry.registration_transaction():
            for name, entry in self._registered_entries.pop(server_name, {}).items():
                if self._registry.get(name) is entry:
                    self._registry.unregister(name)
            self._registry.unregister_toolset(f"mcp-{server_name}")

    # ------------------------------------------------------------------
    # Async lifecycle API
    # ------------------------------------------------------------------

    async def aconnect_server(self, name: str) -> list[MCPToolInfo]:
        """Connect one configured server asynchronously and register its tools."""
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.get(name)
            if client is None:
                raise KeyError(f"Unknown MCP server: '{name}'")
            old_owner = self._client_loops.get(name)
            if old_owner is not None and old_owner is not loop:
                raise RuntimeError(f"MCP server {name!r} is already bound to another loop")
            if name in self._connecting:
                raise RuntimeError(f"MCP server {name!r} is already connecting")
            task = loop.create_task(client.connect())
            self._connecting[name] = task
            self._client_loops[name] = loop
            if self._loop is None:
                self._loop = loop
                self._owns_loop = False
        try:
            tools = await task
            with self._lock:
                if self._connecting.get(name) is not task:
                    raise RuntimeError(f"MCP server {name!r} disconnected during setup")
                self._register_server_tools_locked(client, tools)
                del self._connecting[name]
            return tools
        except BaseException:
            with self._lock:
                current = self._connecting.get(name) is task
                if current:
                    del self._connecting[name]
                    if old_owner is None:
                        self._client_loops.pop(name, None)
            if current and old_owner is None:
                await client.close()
            raise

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

    @staticmethod
    async def _close_client(
        client: MCPServerClient,
        owner: asyncio.AbstractEventLoop | None,
        pending: asyncio.Task[Any] | None,
    ) -> None:
        if owner is None or owner is asyncio.get_running_loop():
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await client.close()
        elif owner.is_running():
            cleanup = MCPClientManager._close_client(client, owner, pending)
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(cleanup, owner))
        else:
            logger.warning("MCP server %s outlived its owner loop", client.name)

    async def adisconnect_server(self, name: str) -> None:
        with self._lock:
            client = self._clients.get(name)
            self._deregister_server_tools_locked(name)
            owner = self._client_loops.pop(name, None)
            pending = self._connecting.pop(name, None)
        if client is not None:
            await self._close_client(client, owner, pending)

    async def aclose_all(self) -> None:
        """Drain all active and retired clients before releasing the event loop."""
        with self._lock:
            clients = [(c, self._client_loops.get(n), self._connecting.get(n)) for n, c in self._clients.items()]
            self._connecting.clear()
            retired, self._retired = self._retired, []
            for name in list(self._registered_by_server):
                self._deregister_server_tools_locked(name)
            self._client_loops.clear()
            if not self._owns_loop:
                self._loop = None
        work = [self._close_client(*item) for item in clients]
        results = await asyncio.gather(*work, *(asyncio.wrap_future(f) for f in retired), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("MCP cleanup failed: %s", result)
        if self._owns_loop and self._loop is not asyncio.get_running_loop():
            self._stop_loop()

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
            owner = self._client_loops.get(server_name)
        if client is None:
            raise KeyError(f"Unknown MCP server: '{server_name}'")
        if owner is not None and owner is not asyncio.get_running_loop():
            if not owner.is_running():
                raise RuntimeError("The MCP owner loop is closed")
            fut = asyncio.run_coroutine_threadsafe(
                client.call_tool(original_tool_name, arguments, timeout=timeout), owner
            )
            return await asyncio.wrap_future(fut)
        return await client.call_tool(original_tool_name, arguments, timeout=timeout)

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
            has_loop = self._loop is not None and self._loop.is_running()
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
            has_loop = self._loop is not None and self._loop.is_running()
        if has_loop:
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not None and (current is self._loop or current in self._client_loops.values()):
                raise RuntimeError("Call await aclose_all() from the MCP owner loop")
            self._run_on_loop(self.aclose_all(), timeout=15.0)
            self._stop_loop()
        else:
            with self._lock:
                for name in list(self._registered_by_server):
                    self._deregister_server_tools_locked(name)
                for client in self._clients.values():
                    if not hasattr(client, "state"):
                        continue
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
