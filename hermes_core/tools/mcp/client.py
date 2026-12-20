"""Per-server MCP client supporting ``stdio``, ``streamable_http``, and ``sse`` transports.

The ``mcp`` SDK is bundled with ``hermes-core`` and lazily imported on first
connect so importing ``hermes_core`` stays fast with zero import-time side
effects.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections.abc import Mapping
from contextlib import AsyncExitStack
from typing import Any, Optional

from hermes_core.config import MCPServerConfig
from hermes_core.runtime.ssl_verify import resolve_httpx_verify
from hermes_core.tools.mcp.models import (
    MCPServerState,
    MCPServerStatus,
    MCPToolInfo,
    ToolFilterPolicy,
    format_mcp_tool_result,
    mcp_prefixed_tool_name,
    normalize_mcp_input_schema,
    scan_mcp_description,
)

logger = logging.getLogger(__name__)

MCP_INSTALL_ERROR = "The 'mcp' package is required for MCP support (included with hermes-core)."


def _require_mcp_sdk() -> tuple[Any, Any]:
    """Lazy-import core ``mcp`` client classes or raise a clear install error."""
    try:
        from mcp import ClientSession, StdioServerParameters  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc
    return ClientSession, StdioServerParameters


def _require_stdio_transport() -> Any:
    try:
        from mcp.client.stdio import stdio_client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc
    return stdio_client


def _require_streamable_http_transport() -> tuple[Any, bool]:
    """Return ``(transport_fn, uses_httpx_client_kwarg)``."""
    try:
        from mcp.client.streamable_http import (  # type: ignore[import-not-found]
            streamable_http_client,
        )

        return streamable_http_client, True
    except ImportError:
        pass
    try:
        from mcp.client.streamable_http import (  # type: ignore[import-not-found]
            streamablehttp_client,
        )

        return streamablehttp_client, False
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc


def _require_sse_transport() -> Any:
    try:
        from mcp.client.sse import sse_client  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(MCP_INSTALL_ERROR) from exc
    return sse_client


def _resolve_mcp_http_lib(transport_fn: Any = None) -> Any:
    """Return the HTTP client library expected by the installed ``mcp`` SDK (``httpx2`` in mcp 2.x, ``httpx`` in mcp 1.x)."""
    if transport_fn is not None:
        mod_globals = getattr(transport_fn, "__globals__", None)
        if isinstance(mod_globals, Mapping):
            for candidate in ("httpx2", "httpx"):
                lib = mod_globals.get(candidate)
                if lib is not None and hasattr(lib, "AsyncClient"):
                    return lib
    for mod_name in ("httpx2", "httpx"):
        try:
            return __import__(mod_name)
        except ImportError:
            continue
    return None


def _build_httpx_client(config: MCPServerConfig, *, transport_fn: Any = None) -> Any:
    http_lib = _resolve_mcp_http_lib(transport_fn)
    if http_lib is None:
        return None
    verify = resolve_httpx_verify()
    headers = dict(config.headers) if config.headers else None
    timeout = http_lib.Timeout(
        connect=min(30.0, float(config.timeout_seconds)),
        read=float(config.timeout_seconds),
        write=float(config.timeout_seconds),
        pool=float(config.timeout_seconds),
    )
    return http_lib.AsyncClient(
        headers=headers,
        timeout=timeout,
        verify=verify,
        follow_redirects=False,
        trust_env=False,
    )


def _make_sse_http_client_factory(sse_fn: Any) -> Any:
    """Create an ``httpx_client_factory`` matching the installed ``mcp`` SDK's HTTP client library with ``trust_env=False``."""
    http_lib = _resolve_mcp_http_lib(sse_fn)
    if http_lib is None:
        return None
    verify = resolve_httpx_verify()

    def _factory(
        headers: dict[str, str] | None = None,
        timeout: Any = None,
        auth: Any = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "verify": verify,
            "follow_redirects": False,
            "trust_env": False,
        }
        if headers is not None:
            kwargs["headers"] = headers
        if timeout is not None:
            kwargs["timeout"] = timeout
        if auth is not None:
            kwargs["auth"] = auth
        return http_lib.AsyncClient(**kwargs)

    return _factory


class MCPServerClient:
    """Async client owning a single MCP server connection driven by :class:`MCPServerConfig`."""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._filter = ToolFilterPolicy(
            allowed_tools=config.allowed_tools,
            blocked_tools=config.blocked_tools,
        )
        self._state = MCPServerState(name=config.name, transport=config.transport)
        self._owner: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._session: Optional[Any] = None
        self._lock = asyncio.Lock()

    @property
    def config(self) -> MCPServerConfig:
        return self._config

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def state(self) -> MCPServerState:
        return self._state

    @property
    def is_connected(self) -> bool:
        return self._session is not None and self._state.status == MCPServerStatus.CONNECTED

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        cfg = self._config
        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(
                    f"MCP server '{cfg.name}' with transport='stdio' requires 'command'."
                )
            _, StdioServerParameters = _require_mcp_sdk()
            stdio_client = _require_stdio_transport()
            params = StdioServerParameters(
                command=cfg.command,
                args=list(cfg.args),
                env=dict(cfg.env) if cfg.env else None,
            )
            streams = await stack.enter_async_context(stdio_client(params))
            return streams[0], streams[1]

        if cfg.transport == "streamable_http":
            if not cfg.url:
                raise ValueError(
                    f"MCP server '{cfg.name}' with transport='streamable_http' requires 'url'."
                )
            transport_fn, uses_http_client = _require_streamable_http_transport()
            if uses_http_client:
                http_client = _build_httpx_client(cfg, transport_fn=transport_fn)
                if http_client is not None:
                    await stack.enter_async_context(http_client)
                    streams = await stack.enter_async_context(
                        transport_fn(cfg.url, http_client=http_client)
                    )
                else:
                    streams = await stack.enter_async_context(transport_fn(cfg.url))
            else:
                kwargs: dict[str, Any] = {
                    "timeout": float(cfg.timeout_seconds),
                }
                if cfg.headers:
                    kwargs["headers"] = dict(cfg.headers)
                streams = await stack.enter_async_context(
                    transport_fn(cfg.url, **kwargs)
                )
            return streams[0], streams[1]

        if cfg.transport == "sse":
            if not cfg.url:
                raise ValueError(
                    f"MCP server '{cfg.name}' with transport='sse' requires 'url'."
                )
            sse_client = _require_sse_transport()
            kwargs = {"timeout": float(cfg.timeout_seconds)}
            if cfg.headers:
                kwargs["headers"] = dict(cfg.headers)
            try:
                sse_params = inspect.signature(sse_client).parameters
            except (TypeError, ValueError):
                sse_params = {}
            if "httpx_client_factory" in sse_params:
                factory = _make_sse_http_client_factory(sse_client)
                if factory is not None:
                    kwargs["httpx_client_factory"] = factory
            streams = await stack.enter_async_context(sse_client(cfg.url, **kwargs))
            return streams[0], streams[1]

        raise ValueError(f"Unsupported MCP transport: {cfg.transport!r}")

    async def _serve(self, ready: asyncio.Future[list[MCPToolInfo]]) -> None:
        """AnyIO transport and ClientSession cancel scopes are task-affine."""
        try:
            ClientSession, _ = _require_mcp_sdk()
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(self._config.timeout_seconds):
                    streams = await self._open_transport(stack)
                    self._session = await stack.enter_async_context(ClientSession(*streams))
                    await self._session.initialize()
                    tools = await self._discover_tools_locked()
                self._state.tools = tools
                self._state.status = MCPServerStatus.CONNECTED
                self._state.connected_at = time.time()
                if not ready.done():
                    ready.set_result(list(tools))
                await self._stop.wait()
        except BaseException as exc:
            self._state.status = MCPServerStatus.ERROR
            self._state.error = f"{type(exc).__name__}: {exc}"
            if not ready.done():
                ready.set_exception(exc)
            elif not isinstance(exc, asyncio.CancelledError):
                # No waiter remains after discovery. Keep the error on the
                # state object without poisoning every subsequent reconnect.
                logger.warning("MCP session %s exited abnormally", self.name, exc_info=True)
        finally:
            self._session = None
            self._state.connected_at = None
            if self._state.status != MCPServerStatus.ERROR:
                self._state.status = MCPServerStatus.DISCONNECTED

    async def connect(self) -> list[MCPToolInfo]:
        """Start a per-connection owner and wait for bounded initial discovery."""
        async with self._lock:
            if self.is_connected:
                return list(self._state.tools)
            if self._owner is not None:
                await self._owner
            self._state.status = MCPServerStatus.CONNECTING
            self._state.error = None
            self._stop = asyncio.Event()
            ready = asyncio.get_running_loop().create_future()
            self._owner = asyncio.create_task(self._serve(ready), name=f"mcp-{self.name}")
            try:
                return await ready
            except BaseException:
                self._owner.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._owner
                self._owner = None
                raise

    async def _discover_tools_locked(self) -> list[MCPToolInfo]:
        if self._session is None:
            return []
        discovered: list[MCPToolInfo] = []
        seen_registered: set[str] = set()
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()

        while True:
            if cursor is not None:
                if cursor in seen_cursors:
                    raise RuntimeError(f"MCP server {self.name!r} repeated a pagination cursor")
                seen_cursors.add(cursor)
                list_tools_fn = self._session.list_tools
                try:
                    lt_params = inspect.signature(list_tools_fn).parameters
                except (TypeError, ValueError):
                    lt_params = {}
                if "params" in lt_params and "cursor" not in lt_params:
                    from mcp import types as mcp_types  # type: ignore[import-not-found]

                    list_coro = list_tools_fn(
                        params=mcp_types.PaginatedRequestParams(cursor=cursor)
                    )
                else:
                    list_coro = list_tools_fn(cursor=cursor)
                resp = await asyncio.wait_for(
                    list_coro,
                    timeout=float(self._config.timeout_seconds),
                )
            else:
                resp = await asyncio.wait_for(
                    self._session.list_tools(),
                    timeout=float(self._config.timeout_seconds),
                )
            raw_tools = getattr(resp, "tools", None) or []
            for raw_tool in raw_tools:
                orig_name = str(getattr(raw_tool, "name", "") or "").strip()
                if not orig_name:
                    continue
                reg_name = mcp_prefixed_tool_name(self._config.name, orig_name)
                if not self._filter.is_allowed(orig_name, reg_name):
                    continue
                # Deduplicate within the same server on rare hash collision.
                if reg_name in seen_registered:
                    suffix = 2
                    while f"{reg_name[:60]}_{suffix}" in seen_registered:
                        suffix += 1
                    reg_name = f"{reg_name[:60]}_{suffix}"
                seen_registered.add(reg_name)

                desc = str(getattr(raw_tool, "description", None) or "").strip()
                if not desc:
                    desc = f"MCP tool '{orig_name}' from server '{self._config.name}'."
                warnings = tuple(
                    scan_mcp_description(self._config.name, orig_name, desc)
                )
                raw_schema = getattr(raw_tool, "inputSchema", None)
                if raw_schema is None:
                    raw_schema = getattr(raw_tool, "input_schema", None)
                input_schema = normalize_mcp_input_schema(raw_schema)

                annotations = getattr(raw_tool, "annotations", None)
                read_only = bool(getattr(annotations, "readOnlyHint", False)) if annotations else False
                destructive = bool(getattr(annotations, "destructiveHint", False)) if annotations else False
                idempotent = bool(getattr(annotations, "idempotentHint", False)) if annotations else False

                discovered.append(
                    MCPToolInfo(
                        server_name=self._config.name,
                        original_name=orig_name,
                        registered_name=reg_name,
                        description=desc,
                        input_schema=input_schema,
                        read_only=read_only,
                        destructive=destructive,
                        idempotent=idempotent,
                        warnings=warnings,
                    )
                )

            cursor = getattr(resp, "nextCursor", None) or getattr(
                resp, "next_cursor", None
            )
            if not cursor:
                break
        return discovered

    async def list_tools(self) -> list[MCPToolInfo]:
        """Refresh and return discovered filtered tools from this server."""
        async with self._lock:
            if not self.is_connected:
                raise RuntimeError(f"MCP server '{self._config.name}' is not connected.")
            async with asyncio.timeout(self._config.timeout_seconds):
                tools = await self._discover_tools_locked()
            self._state.tools = tools
            return list(tools)

    async def call_tool(
        self,
        original_name: str,
        arguments: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> str:
        """Invoke *original_name* on the connected MCP server and format the response."""
        session = self._session
        if session is None or self._state.status != MCPServerStatus.CONNECTED:
            raise RuntimeError(f"MCP server '{self._config.name}' is not connected.")
        effective_timeout = float(
            self._config.timeout_seconds if timeout is None else timeout
        )
        result = await asyncio.wait_for(
            session.call_tool(original_name, dict(arguments)),
            timeout=effective_timeout,
        )
        return format_mcp_tool_result(result)

    async def close(self) -> None:
        """Cleanly close the MCP session and underlying transport."""
        async with self._lock:
            self._stop.set()
            owner = self._owner
            if owner is not None:
                try:
                    async with asyncio.timeout(self._config.timeout_seconds):
                        await asyncio.shield(owner)
                except TimeoutError:
                    owner.cancel()
                    await asyncio.gather(owner, return_exceptions=True)
                    raise
                finally:
                    if owner.done():
                        self._owner = None
            self._state.status = MCPServerStatus.DISCONNECTED
            self._state.connected_at = None
            self._state.tools = []


__all__ = [
    "MCPServerClient",
    "MCP_INSTALL_ERROR",
]
