"""Per-instance MCP client and tool-registration subsystem for ``hermes-core``.

Modules:
- ``models``: status/tool dataclasses, naming, allow/block filtering, schema normalization, result formatting.
- ``client``: single-server ``MCPServerClient`` (``stdio``, ``streamable_http``, ``sse``) with lazy ``mcp`` import.
- ``manager``: per-instance, thread-safe ``MCPClientManager`` binding discovered tools into a ``ToolRegistry``.
"""

from __future__ import annotations

from hermes_core.tools.mcp.client import MCP_INSTALL_ERROR, MCPServerClient
from hermes_core.tools.mcp.manager import MCPClientManager
from hermes_core.tools.mcp.models import (
    MAX_MCP_RESULT_CHARS,
    MAX_MCP_TOOL_NAME_LEN,
    MCPServerState,
    MCPServerStatus,
    MCPToolInfo,
    ToolFilterPolicy,
    format_mcp_tool_result,
    mcp_prefixed_tool_name,
    normalize_mcp_input_schema,
    scan_mcp_description,
)

__all__ = [
    "MAX_MCP_RESULT_CHARS",
    "MAX_MCP_TOOL_NAME_LEN",
    "MCPClientManager",
    "MCPServerClient",
    "MCPServerState",
    "MCPServerStatus",
    "MCPToolInfo",
    "MCP_INSTALL_ERROR",
    "ToolFilterPolicy",
    "format_mcp_tool_result",
    "mcp_prefixed_tool_name",
    "normalize_mcp_input_schema",
    "scan_mcp_description",
]
