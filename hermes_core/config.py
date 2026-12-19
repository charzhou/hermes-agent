"""Configuration dataclasses for ``hermes-core``.

All configuration is strictly caller-injected via immutable dataclasses.
Nothing in this module reads ``os.environ``, ``.env``, ``config.yaml``, or any
user home directory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "AgentConfig",
    "ApiMode",
    "ApprovalConfig",
    "ApprovalMode",
    "CompressionConfig",
    "DelegationConfig",
    "MCPServerConfig",
    "MCPTransport",
    "ProviderConfig",
    "SkillCuratorConfig",
    "TerminalBackendKind",
    "TerminalConfig",
]

ApprovalMode = Literal["auto", "ask", "deny", "smart"]
MCPTransport = Literal["stdio", "streamable_http", "sse"]
TerminalBackendKind = Literal["local"]

_VALID_APPROVAL_MODES = frozenset({"auto", "ask", "deny", "smart"})
_VALID_MCP_TRANSPORTS = frozenset({"stdio", "streamable_http", "sse"})


class ApiMode(StrEnum):
    """Supported canonical LLM wire protocol modes."""

    CHAT_COMPLETIONS = "chat_completions"
    RESPONSES = "responses"
    ANTHROPIC = "anthropic"
    GOOGLE_GENAI = "google_genai"


def _to_str_tuple(values: Sequence[str | Path] | None) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(v) for v in values)


def _to_optional_str_tuple(values: Sequence[str | Path] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    return tuple(str(v) for v in values)


def _copy_str_dict(mapping: Mapping[str, str] | None) -> dict[str, str]:
    if not mapping:
        return {}
    return {str(k): str(v) for k, v in mapping.items()}


@dataclass(frozen=True)
class ProviderConfig:
    """Caller-injected configuration for a single LLM provider route.

    Secret-bearing fields (``api_key``, ``default_headers``) are marked
    ``repr=False`` to avoid accidental leakage in tracebacks and structured logs.
    """

    api_mode: ApiMode = ApiMode.CHAT_COMPLETIONS
    model: str = ""
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_version: str | None = None
    default_headers: dict[str, str] = field(default_factory=dict, repr=False)
    extra_body: dict[str, Any] = field(default_factory=dict)
    request_timeout: float = 120.0
    stream_stale_timeout: float = 180.0
    max_retries: int = 3
    reasoning_effort: str | None = None
    prompt_caching: bool = True
    context_length: int | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    ssl_verify: bool | str = True
    client_cert: str | tuple[str, str] | None = None

    def __post_init__(self) -> None:
        mode = self.api_mode if isinstance(self.api_mode, ApiMode) else ApiMode(str(self.api_mode))
        object.__setattr__(self, "api_mode", mode)
        if self.api_version is not None:
            cleaned_ver = str(self.api_version).strip()
            object.__setattr__(self, "api_version", cleaned_ver or None)
        object.__setattr__(self, "default_headers", _copy_str_dict(self.default_headers))
        object.__setattr__(self, "extra_body", dict(self.extra_body) if self.extra_body else {})
        if isinstance(self.ssl_verify, Path):
            object.__setattr__(self, "ssl_verify", str(self.ssl_verify))
        elif isinstance(self.ssl_verify, str):
            cleaned_verify = self.ssl_verify.strip()
            object.__setattr__(self, "ssl_verify", cleaned_verify if cleaned_verify else True)
        if self.request_timeout <= 0:
            raise ValueError(f"request_timeout must be > 0, got {self.request_timeout}")
        if self.stream_stale_timeout <= 0:
            raise ValueError(f"stream_stale_timeout must be > 0, got {self.stream_stale_timeout}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.context_length is not None and self.context_length <= 0:
            raise ValueError(f"context_length must be > 0, got {self.context_length}")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be > 0, got {self.max_output_tokens}")

    def validate(self) -> None:
        """Validate required fields for executing requests against this route."""
        if not self.model or not self.model.strip():
            raise ValueError("ProviderConfig.model must be a non-empty model identifier")


@dataclass(frozen=True)
class CompressionConfig:
    """Context compaction and tool-result pruning settings."""

    enabled: bool = True
    threshold_ratio: float = 0.75
    target_ratio: float = 0.50
    summary_max_tokens: int = 4096

    def __post_init__(self) -> None:
        if not (0.0 < self.threshold_ratio <= 1.0):
            raise ValueError(f"threshold_ratio must be in (0, 1], got {self.threshold_ratio}")
        if not (0.0 < self.target_ratio <= 1.0):
            raise ValueError(f"target_ratio must be in (0, 1], got {self.target_ratio}")
        if self.summary_max_tokens <= 0:
            raise ValueError(f"summary_max_tokens must be > 0, got {self.summary_max_tokens}")


@dataclass(frozen=True)
class TerminalConfig:
    """Execution backend settings (local or custom registered backend)."""

    backend: str = "local"
    env: dict[str, str] = field(default_factory=dict, repr=False)
    timeout_seconds: float = 120.0
    max_output_chars: int = 50_000
    daemon_term_grace_seconds: float = 5.0
    allow_host_home: bool = False
    allow_host_code_execution: bool = False
    backend_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend or not str(self.backend).strip():
            raise ValueError("TerminalConfig.backend must be a non-empty string")
        object.__setattr__(self, "backend", str(self.backend).strip())
        object.__setattr__(self, "env", _copy_str_dict(self.env))
        object.__setattr__(
            self,
            "backend_options",
            dict(self.backend_options) if self.backend_options else {},
        )
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {self.timeout_seconds}")
        if self.max_output_chars <= 0:
            raise ValueError(f"max_output_chars must be > 0, got {self.max_output_chars}")
        if self.daemon_term_grace_seconds < 0:
            raise ValueError(f"daemon_term_grace_seconds must be >= 0, got {self.daemon_term_grace_seconds}")


@dataclass(frozen=True)
class ApprovalConfig:
    """Command execution and file-write approval policy."""

    mode: ApprovalMode = "ask"
    allow_patterns: tuple[str, ...] = ()
    write_allow_patterns: tuple[str, ...] = ()
    deny_patterns: tuple[str, ...] = ()
    check_file_writes: bool = True
    workspace_roots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in _VALID_APPROVAL_MODES:
            raise ValueError(f"ApprovalConfig.mode must be one of {sorted(_VALID_APPROVAL_MODES)}, got {self.mode!r}")
        object.__setattr__(self, "allow_patterns", _to_str_tuple(self.allow_patterns))
        object.__setattr__(self, "write_allow_patterns", _to_str_tuple(self.write_allow_patterns))
        object.__setattr__(self, "deny_patterns", _to_str_tuple(self.deny_patterns))
        object.__setattr__(self, "workspace_roots", _to_str_tuple(self.workspace_roots))


@dataclass(frozen=True)
class DelegationConfig:
    """Subagent delegation policy and resource bounds."""

    enabled: bool = True
    max_concurrent_children: int = 3
    max_spawn_depth: int = 2
    child_timeout_seconds: float = 300.0
    child_max_iterations: int = 50
    orchestrator_enabled: bool = False
    inherit_mcp_toolsets: bool = False
    child_provider: ProviderConfig | None = None

    def __post_init__(self) -> None:
        if self.max_concurrent_children < 1:
            raise ValueError(f"max_concurrent_children must be >= 1, got {self.max_concurrent_children}")
        if self.max_spawn_depth < 0:
            raise ValueError(f"max_spawn_depth must be >= 0, got {self.max_spawn_depth}")
        if self.child_timeout_seconds <= 0:
            raise ValueError(f"child_timeout_seconds must be > 0, got {self.child_timeout_seconds}")
        if self.child_max_iterations < 1:
            raise ValueError(f"child_max_iterations must be >= 1, got {self.child_max_iterations}")


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuration for a single MCP server connection."""

    name: str
    transport: MCPTransport = "stdio"
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict, repr=False)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    timeout_seconds: float = 30.0
    allowed_tools: tuple[str, ...] | None = None
    blocked_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("MCPServerConfig.name must be a non-empty string")
        if self.transport not in _VALID_MCP_TRANSPORTS:
            raise ValueError(
                f"MCPServerConfig.transport must be one of {sorted(_VALID_MCP_TRANSPORTS)}, got {self.transport!r}"
            )
        object.__setattr__(self, "args", _to_str_tuple(self.args))
        object.__setattr__(self, "env", _copy_str_dict(self.env))
        object.__setattr__(self, "headers", _copy_str_dict(self.headers))
        object.__setattr__(self, "allowed_tools", _to_optional_str_tuple(self.allowed_tools))
        object.__setattr__(self, "blocked_tools", _to_str_tuple(self.blocked_tools))
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {self.timeout_seconds}")
        if self.transport == "stdio" and not self.command:
            raise ValueError(f"MCPServerConfig '{self.name}' with transport='stdio' requires command")
        if self.transport in ("streamable_http", "sse") and not self.url:
            raise ValueError(f"MCPServerConfig '{self.name}' with transport={self.transport!r} requires url")


@dataclass(frozen=True)
class SkillCuratorConfig:
    """Post-session automatic skill distillation policy and bounds."""

    enabled: bool = False
    auto_on_session_end: bool = True
    auto_apply: bool = True
    min_tool_calls: int = 3
    max_skills_per_session: int = 3

    def __post_init__(self) -> None:
        if self.min_tool_calls < 0:
            raise ValueError(f"min_tool_calls must be >= 0, got {self.min_tool_calls}")
        if self.max_skills_per_session < 1:
            raise ValueError(f"max_skills_per_session must be >= 1, got {self.max_skills_per_session}")


_AUX_TASK_ALIASES: dict[str, tuple[str, ...]] = {
    "smart_approval": ("smart_approval", "approval"),
    "approval": ("approval", "smart_approval"),
    "curator": ("curator", "skill_curator"),
    "skill_curator": ("skill_curator", "curator"),
}


@dataclass(frozen=True)
class AgentConfig:
    """Top-level immutable configuration for an ``AIAgent`` instance."""

    provider: ProviderConfig
    fallback_providers: tuple[ProviderConfig, ...] = ()
    auxiliary_providers: dict[str, ProviderConfig] = field(default_factory=dict)
    workspace_dir: str | None = None
    max_iterations: int = 90
    system_prompt: str | None = None
    system_prompt_append: str | None = None
    enabled_toolsets: tuple[str, ...] | None = None
    disabled_toolsets: tuple[str, ...] = ()
    defer_tool_search: bool = False
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    terminal: TerminalConfig = field(default_factory=TerminalConfig)
    approval: ApprovalConfig = field(default_factory=ApprovalConfig)
    delegation: DelegationConfig = field(default_factory=DelegationConfig)
    skill_curator: SkillCuratorConfig = field(default_factory=SkillCuratorConfig)
    mcp_servers: tuple[MCPServerConfig, ...] = ()
    session_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    redact_secrets: bool = True
    extra_secrets_to_redact: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.provider, ProviderConfig):
            raise TypeError(f"AgentConfig.provider must be ProviderConfig, got {type(self.provider).__name__}")
        object.__setattr__(self, "fallback_providers", tuple(self.fallback_providers))
        object.__setattr__(
            self,
            "auxiliary_providers",
            dict(self.auxiliary_providers) if self.auxiliary_providers else {},
        )
        if self.workspace_dir is not None:
            object.__setattr__(self, "workspace_dir", str(self.workspace_dir))
        object.__setattr__(self, "enabled_toolsets", _to_optional_str_tuple(self.enabled_toolsets))
        object.__setattr__(self, "disabled_toolsets", _to_str_tuple(self.disabled_toolsets))
        object.__setattr__(self, "mcp_servers", tuple(self.mcp_servers))
        object.__setattr__(self, "metadata", dict(self.metadata) if self.metadata else {})
        object.__setattr__(self, "extra_secrets_to_redact", _to_str_tuple(self.extra_secrets_to_redact))
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}")

    def resolve_auxiliary_provider(self, task: str) -> ProviderConfig:
        """Resolve the provider for an auxiliary task (e.g. ``compression``, ``smart_approval``, ``curator``).

        Lookup order:
        1. ``auxiliary_providers[task]`` (with aliases ``smart_approval`` <-> ``approval``,
           ``curator`` <-> ``skill_curator``)
        2. ``auxiliary_providers["default"]``
        3. Primary ``provider``
        """
        for candidate in _AUX_TASK_ALIASES.get(task, (task,)):
            if candidate in self.auxiliary_providers:
                return self.auxiliary_providers[candidate]
        if "default" in self.auxiliary_providers:
            return self.auxiliary_providers["default"]
        return self.provider

    def resolve_workspace_roots(self) -> tuple[str, ...]:
        """Effective workspace root directories for file/approval boundary checks.

        Merges ``workspace_dir`` (if set) with ``approval.workspace_roots``,
        preserving order and removing exact duplicates.
        """
        roots: list[str] = []
        if self.workspace_dir:
            roots.append(self.workspace_dir)
        for root in self.approval.workspace_roots:
            if root and root not in roots:
                roots.append(root)
        return tuple(roots)
