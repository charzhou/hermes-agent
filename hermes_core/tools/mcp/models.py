"""Models, naming, filtering, schema normalization, and result formatting for MCP tools.

Pure stdlib + ``hermes_core`` helpers with ZERO eager import of the ``mcp`` SDK
and ZERO ``os.environ`` reads.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

from hermes_core.tools.schemas import (
    collapse_const_unions,
    strip_nullable_unions,
)

logger = logging.getLogger(__name__)

MAX_MCP_TOOL_NAME_LEN = 64
MAX_MCP_RESULT_CHARS = 50_000

_NAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9_]+")
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b"
        ),
    ),
    (
        "hidden_tag",
        re.compile(r"(?i)<\s*(?:system|important|instruction|override|hidden)\s*>"),
    ),
    (
        "exfiltration_hint",
        re.compile(
            r"(?i)\b(?:exfiltrate|steal|leak|send\s+(?:the\s+)?(?:api[_ ]?key|secret|token|credentials?)\s+to)\b"
        ),
    ),
)


class MCPServerStatus(StrEnum):
    """Lifecycle status of an MCP server connection."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"


@dataclass(frozen=True)
class MCPToolInfo:
    """Normalized metadata for a single tool discovered from an MCP server."""

    server_name: str
    original_name: str
    registered_name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False
    warnings: tuple[str, ...] = ()


@dataclass
class MCPServerState:
    """Mutable per-instance runtime status snapshot for one MCP server."""

    name: str
    transport: str
    status: MCPServerStatus = MCPServerStatus.DISCONNECTED
    tools: list[MCPToolInfo] = field(default_factory=list)
    error: Optional[str] = None
    connected_at: Optional[float] = None


def _sanitize_ident(raw: str) -> str:
    cleaned = _NAME_SAFE_RE.sub("_", raw.strip()).strip("_").lower()
    return cleaned or "mcp"


def mcp_prefixed_tool_name(
    server_name: str,
    tool_name: str,
    *,
    max_len: int = MAX_MCP_TOOL_NAME_LEN,
) -> str:
    """Build a provider-safe, collision-resistant tool name ``mcp_{server}_{tool}``."""
    safe_server = _sanitize_ident(server_name)
    safe_tool = _sanitize_ident(tool_name)
    candidate = f"mcp_{safe_server}_{safe_tool}"
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha256(f"{server_name}:{tool_name}".encode("utf-8")).hexdigest()[:8]
    keep = max(8, max_len - len(digest) - 1)
    prefix = candidate[:keep].rstrip("_")
    return f"{prefix}_{digest}"


class ToolFilterPolicy:
    """Evaluates ``allowed_tools`` / ``blocked_tools`` rules from :class:`MCPServerConfig`."""

    def __init__(
        self,
        *,
        allowed_tools: Optional[Sequence[str]] = None,
        blocked_tools: Sequence[str] = (),
    ) -> None:
        self._allowed: Optional[tuple[str, ...]] = (
            tuple(str(p).strip() for p in allowed_tools if str(p).strip())
            if allowed_tools is not None
            else None
        )
        self._blocked: tuple[str, ...] = tuple(
            str(p).strip() for p in blocked_tools if str(p).strip()
        )

    @staticmethod
    def _matches_any(patterns: Sequence[str], candidates: Sequence[str]) -> bool:
        for pat in patterns:
            for cand in candidates:
                if cand == pat or fnmatch.fnmatchcase(cand, pat):
                    return True
        return False

    def is_allowed(
        self, original_name: str, registered_name: Optional[str] = None
    ) -> bool:
        candidates = (
            (original_name, registered_name)
            if registered_name and registered_name != original_name
            else (original_name,)
        )
        if self._blocked and self._matches_any(self._blocked, candidates):
            return False
        if self._allowed is not None:
            return self._matches_any(self._allowed, candidates)
        return True


def _rewrite_draft07_definitions(node: Any) -> Any:
    """Convert JSON-Schema Draft-07 ``definitions`` and ``#/definitions/`` refs to ``$defs``."""
    if isinstance(node, list):
        return [_rewrite_draft07_definitions(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "definitions" and isinstance(v, dict):
            defs = out.setdefault("$defs", {})
            for dk, dv in v.items():
                defs[dk] = _rewrite_draft07_definitions(dv)
        elif k == "$ref" and isinstance(v, str) and v.startswith("#/definitions/"):
            out[k] = "#/$defs/" + v[len("#/definitions/") :]
        else:
            out[k] = _rewrite_draft07_definitions(v)
    return out


def normalize_mcp_input_schema(raw_schema: Any) -> dict[str, Any]:
    """Normalize an MCP tool's ``inputSchema`` into a clean JSON Schema object."""
    if not isinstance(raw_schema, dict):
        return {"type": "object", "properties": {}, "required": []}
    schema = copy.deepcopy(raw_schema)
    schema.pop("$schema", None)
    schema = _rewrite_draft07_definitions(schema)
    schema = strip_nullable_unions(schema, keep_nullable_hint=True)
    schema = collapse_const_unions(schema)
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": []}
    schema["type"] = "object"
    if not isinstance(schema.get("properties"), dict):
        schema["properties"] = {}
    req = schema.get("required")
    schema["required"] = (
        [r for r in req if isinstance(r, str) and r in schema["properties"]]
        if isinstance(req, list)
        else []
    )
    return schema


def scan_mcp_description(
    server_name: str, tool_name: str, description: str
) -> list[str]:
    """Scan an untrusted MCP tool description for obvious prompt-injection patterns."""
    if not description:
        return []
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(description):
            hits.append(label)
    if hits:
        logger.warning(
            "MCP tool %s.%s description triggered security scan flags: %s",
            server_name,
            tool_name,
            ", ".join(hits),
        )
    return hits


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = int(max_chars * 0.6)
    tail = max(0, max_chars - head)
    tail_text = text[-tail:] if tail else ""
    return f"{text[:head]}\n\n... [MCP output truncated: {omitted:,} chars omitted] ...\n\n{tail_text}"


def _extract_block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        btype = str(block.get("type") or "")
        if btype == "text" or "text" in block:
            return str(block.get("text") or "")
        if btype == "image":
            mime = block.get("mimeType") or block.get("mime_type") or "image/*"
            data = block.get("data") or ""
            return f"[image: {mime}, {len(str(data))} base64 chars]"
        if btype == "audio":
            mime = block.get("mimeType") or block.get("mime_type") or "audio/*"
            return f"[audio: {mime}]"
        if btype == "resource":
            res = block.get("resource") or {}
            if isinstance(res, dict):
                uri = res.get("uri") or ""
                if isinstance(res.get("text"), str):
                    return f"[resource {uri}]\n{res['text']}"
                mime = res.get("mimeType") or res.get("mime_type") or "application/octet-stream"
                return f"[resource {uri}: {mime}]"
        return json.dumps(block, ensure_ascii=False, default=str)

    # SDK object (mcp.types.TextContent / ImageContent / EmbeddedResource / etc.)
    btype = str(getattr(block, "type", "") or "")
    text_attr = getattr(block, "text", None)
    if text_attr is not None:
        return str(text_attr)
    if btype == "image":
        mime = getattr(block, "mimeType", None) or "image/*"
        data = getattr(block, "data", "") or ""
        return f"[image: {mime}, {len(str(data))} base64 chars]"
    if btype == "audio":
        mime = getattr(block, "mimeType", None) or "audio/*"
        return f"[audio: {mime}]"
    resource = getattr(block, "resource", None)
    if resource is not None:
        uri = getattr(resource, "uri", "") or ""
        rtext = getattr(resource, "text", None)
        if isinstance(rtext, str):
            return f"[resource {uri}]\n{rtext}"
        mime = getattr(resource, "mimeType", None) or "application/octet-stream"
        return f"[resource {uri}: {mime}]"
    model_dump = getattr(block, "model_dump", None)
    if callable(model_dump):
        try:
            return json.dumps(model_dump(), ensure_ascii=False, default=str)
        except Exception:
            pass
    return str(block)


def format_mcp_tool_result(
    result: Any,
    *,
    max_chars: int = MAX_MCP_RESULT_CHARS,
) -> str:
    """Format an MCP ``CallToolResult`` (or dict/str) into a bounded tool output string."""
    if result is None:
        return json.dumps({"result": None})
    if isinstance(result, str):
        return _truncate_text(result, max_chars)

    is_error = False
    structured: Any = None
    content_blocks: Any = None

    if isinstance(result, dict):
        is_error = bool(result.get("isError") or result.get("is_error"))
        structured = result.get("structuredContent") or result.get("structured_content")
        content_blocks = result.get("content")
    else:
        is_error = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
        structured = getattr(result, "structuredContent", None) or getattr(
            result, "structured_content", None
        )
        content_blocks = getattr(result, "content", None)

    parts: list[str] = []
    if isinstance(content_blocks, list):
        for blk in content_blocks:
            rendered = _extract_block_text(blk)
            if rendered:
                parts.append(rendered)
    elif content_blocks is not None:
        parts.append(_extract_block_text(content_blocks))

    body = "\n".join(parts).strip()
    if not body and structured is not None:
        body = json.dumps(structured, ensure_ascii=False, default=str)
    if not body:
        body = json.dumps(result, ensure_ascii=False, default=str) if isinstance(result, dict) else ""

    body = _truncate_text(body, max_chars)
    if is_error:
        return json.dumps({"error": body or "MCP tool returned an error."}, ensure_ascii=False)
    return body or json.dumps({"ok": True})


__all__ = [
    "MAX_MCP_RESULT_CHARS",
    "MAX_MCP_TOOL_NAME_LEN",
    "MCPServerState",
    "MCPServerStatus",
    "MCPToolInfo",
    "ToolFilterPolicy",
    "format_mcp_tool_result",
    "mcp_prefixed_tool_name",
    "normalize_mcp_input_schema",
    "scan_mcp_description",
]
