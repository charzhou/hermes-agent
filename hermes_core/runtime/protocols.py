"""Core extension protocols, ABCs, and interchange data models for ``hermes-core``.

Every subsystem boundary (persistence, memory, skills, approvals, clarification,
context compaction, delegation routing, and terminal execution) is defined here
with zero coupling to any concrete backend or host environment.
"""

from __future__ import annotations

import copy
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from hermes_core.config import DelegationConfig, ProviderConfig

__all__ = [
    "ApprovalAction",
    "ApprovalDecision",
    "ApprovalHandler",
    "ApprovalRequest",
    "ClarifyHandler",
    "ClarifyRequest",
    "ClarifyResponse",
    "CommandResult",
    "ContextEngine",
    "CurationResult",
    "CuratorReviewHandler",
    "DelegationProvider",
    "DelegationRoute",
    "DelegationRouteError",
    "MemoryEntry",
    "MemoryStore",
    "MessageRecord",
    "RESERVED_TASK_PARAMETERS",
    "RiskLevel",
    "SearchHit",
    "SessionRecord",
    "SessionStore",
    "SkillCurationProposal",
    "SkillDocument",
    "SkillSource",
    "TerminalBackend",
]


# ---------------------------------------------------------------------------
# Persistence: Sessions & Messages
# ---------------------------------------------------------------------------


@dataclass
class MessageRecord:
    """Canonical stored message record within a session transcript."""

    role: str
    content: Any = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_name: str | None = None
    reasoning: str | None = None
    reasoning_details: Any = None
    finish_reason: str | None = None
    token_count: int | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    id: int | None = None

    def to_api_message(self) -> dict[str, Any]:
        """Convert to an OpenAI-style chat message dictionary."""
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            msg["tool_calls"] = copy.deepcopy(self.tool_calls)
        if self.tool_name is not None:
            msg["name"] = self.tool_name
        if self.reasoning is not None:
            msg["reasoning"] = self.reasoning
        if self.reasoning_details is not None:
            msg["reasoning_details"] = copy.deepcopy(self.reasoning_details)
        if self.finish_reason is not None:
            msg["finish_reason"] = self.finish_reason
        return msg

    @classmethod
    def from_api_message(cls, message: Mapping[str, Any]) -> MessageRecord:
        """Create a ``MessageRecord`` from an OpenAI-style message dict."""
        tool_calls = message.get("tool_calls")
        return cls(
            role=str(message.get("role", "user")),
            content=copy.deepcopy(message.get("content")),
            tool_call_id=message.get("tool_call_id"),
            tool_calls=copy.deepcopy(list(tool_calls)) if tool_calls is not None else None,
            tool_name=message.get("tool_name") or message.get("name"),
            reasoning=message.get("reasoning") or message.get("reasoning_content"),
            reasoning_details=copy.deepcopy(message.get("reasoning_details")),
            finish_reason=message.get("finish_reason"),
            token_count=message.get("token_count"),
            timestamp=time.time() if message.get("timestamp") is None else float(message["timestamp"]),
            metadata=dict(message.get("metadata") or {}),
        )


@dataclass
class SessionRecord:
    """Persisted conversation session state and accounting."""

    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str | None = None
    model: str | None = None
    parent_session_id: str | None = None
    title: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    tool_call_count: int = 0
    tenant_id: str = ""
    total_tokens: int = 0
    message_revision: int | None = None

    def add_usage(self, usage: Mapping[str, int]) -> None:
        # Legacy records may only have component counts.
        before = self.total_tokens or self.input_tokens + self.output_tokens
        inputs = int(usage.get("prompt_tokens") or 0)
        outputs = int(usage.get("completion_tokens") or 0)
        self.total_tokens = before + int(usage.get("total_tokens") or inputs + outputs)
        self.input_tokens += inputs
        self.output_tokens += outputs
        self.cache_read_tokens += int(usage.get("cached_tokens") or 0)
        self.cache_write_tokens += int(usage.get("cache_creation_tokens") or 0)
        self.reasoning_tokens += int(usage.get("reasoning_tokens") or 0)


@dataclass(frozen=True)
class SearchHit:
    """Single full-text search hit across persisted session messages."""

    session_id: str
    message_index: int
    role: str
    snippet: str
    score: float = 0.0
    timestamp: float = 0.0
    session_title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SessionStore(ABC):
    """Abstract base class for conversation session persistence."""

    @abstractmethod
    def create_session(
        self,
        session_id: str | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SessionRecord:
        """Create and persist a new session record."""

    @abstractmethod
    def get_session(self, session_id: str) -> SessionRecord | None:
        """Fetch a session record (including its messages), or ``None`` if absent."""

    @abstractmethod
    def save_session(self, record: SessionRecord) -> None:
        """Insert or update a session record and its messages atomically."""

    def add_usage(self, session_id: str, usage: Mapping[str, int]) -> None:
        """Legacy adapter. Multi-writer stores should implement an atomic increment."""
        rec = self.get_session(session_id)
        if rec is None:
            raise KeyError(session_id)
        rec.add_usage(usage)
        self.save_session(rec)

    def update_prompt(self, session_id: str, system_prompt: str, *, system_message: str | None = None) -> None:
        """Legacy adapter. Native stores update the prompt without rewriting messages."""
        rec = self.get_session(session_id)
        if rec is None:
            raise KeyError(session_id)
        rec.system_prompt = system_prompt
        if system_message is None:
            rec.metadata.pop("_hermes_system_message", None)
        else:
            rec.metadata["_hermes_system_message"] = system_message
        self.save_session(rec)

    @abstractmethod
    def append_message(self, session_id: str, message: Mapping[str, Any] | MessageRecord) -> None:
        """Append a single message to an existing session (creating if needed)."""

    @abstractmethod
    def update_messages(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
    ) -> None:
        """Replace the stored message sequence for ``session_id`` (e.g. after compaction)."""

    @abstractmethod
    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        parent_session_id: str | None = None,
    ) -> list[SessionRecord]:
        """List sessions ordered most-recently-updated first."""

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its messages; return ``True`` if it existed."""

    @abstractmethod
    def search_messages(
        self,
        query: str,
        *,
        limit: int = 20,
        session_id: str | None = None,
        roles: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Search stored messages matching ``query``."""

    def close(self) -> None:
        """Release underlying resources (file handles, DB connections)."""

    # Short aliases matching concise store conventions
    def create(
        self,
        session_id: str | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SessionRecord:
        return self.create_session(
            session_id,
            model=model,
            system_prompt=system_prompt,
            parent_session_id=parent_session_id,
            title=title,
            metadata=metadata,
        )

    def get(self, session_id: str) -> SessionRecord | None:
        return self.get_session(session_id)

    def save(self, record: SessionRecord) -> None:
        self.save_session(record)


# ---------------------------------------------------------------------------
# Persistence: Long-term Memory
# ---------------------------------------------------------------------------


@dataclass
class MemoryEntry:
    """Single key-value memory entry scoped to a namespace (e.g. ``memory``, ``user``)."""

    key: str
    content: str
    namespace: str = "memory"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoryStore(ABC):
    """Abstract base class for pluggable agent memory storage."""

    @abstractmethod
    def read(self, key: str, *, namespace: str = "memory") -> MemoryEntry | None:
        """Read a single entry by key, or ``None`` if absent."""

    @abstractmethod
    def write(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryEntry:
        """Create or overwrite a memory entry."""

    @abstractmethod
    def append(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        separator: str = "\n",
    ) -> MemoryEntry:
        """Append text to an existing entry (or create it if absent)."""

    @abstractmethod
    def delete(self, key: str, *, namespace: str = "memory") -> bool:
        """Delete a memory entry; return ``True`` if it existed."""

    @abstractmethod
    def list_entries(self, *, namespace: str | None = None) -> list[MemoryEntry]:
        """List stored memory entries, optionally filtered by namespace."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        """Search memory entries matching ``query``."""

    def render_for_prompt(self, *, max_chars: int = 6000) -> str:
        """Render stored entries into a static system-prompt memory block.

        Subclasses may override to customize layout or filtering. Returned text
        is strictly bounded to ``max_chars`` characters.
        """
        entries = self.list_entries()
        if not entries:
            return ""
        grouped: dict[str, list[MemoryEntry]] = {}
        for entry in entries:
            grouped.setdefault(entry.namespace, []).append(entry)

        sections: list[str] = []
        for ns in sorted(grouped):
            lines = [f"### {ns}"]
            for item in sorted(grouped[ns], key=lambda e: e.key):
                body = item.content.strip()
                if not body:
                    continue
                lines.append(f"- **{item.key}**: {body}")
            if len(lines) > 1:
                sections.append("\n".join(lines))
        rendered = "\n\n".join(sections)
        if max_chars > 0 and len(rendered) > max_chars:
            suffix = "\n... [memory truncated]"
            keep = max(0, max_chars - len(suffix))
            rendered = rendered[:keep] + suffix
        return rendered


# ---------------------------------------------------------------------------
# Persistence: Skills
# ---------------------------------------------------------------------------


@dataclass
class SkillDocument:
    """Structured representation of an instructional skill document."""

    name: str
    description: str
    content: str
    category: str = ""
    tags: tuple[str, ...] = ()
    version: str = ""
    frontmatter: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # A shallow snapshot shares the immutable strings. Body-only edits must
    # not overwrite or recreate attachments changed since loading the skill.
    _loaded_files: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tags, tuple):
            self.tags = tuple(str(t) for t in self.tags)


class SkillSource(ABC):
    """Abstract base class for skill discovery, loading, and optional persistence."""

    @abstractmethod
    def list_skills(self, *, category: str | None = None) -> list[SkillDocument]:
        """List available skills (optionally filtered by category)."""

    @abstractmethod
    def get_skill(self, name: str) -> SkillDocument | None:
        """Fetch the full ``SkillDocument`` by name, or ``None`` if absent."""

    def get_skill_file(self, name: str, rel_path: str) -> str | None:
        """Read a supporting file (e.g. ``references/guide.md``) attached to a skill."""
        doc = self.get_skill(name)
        if doc is None:
            return None
        normalized = rel_path.replace("\\", "/").lstrip("/")
        return doc.files.get(normalized)

    def save_skill(self, skill: SkillDocument) -> None:
        """Create or update a skill document. Read-only sources raise ``PermissionError``."""
        raise PermissionError(f"{type(self).__name__} is read-only and does not support save_skill")

    def delete_skill(self, name: str) -> bool:
        """Delete a skill document by name. Read-only sources raise ``PermissionError``."""
        raise PermissionError(f"{type(self).__name__} is read-only and does not support delete_skill")


@dataclass(frozen=True)
class SkillCurationProposal:
    """Structured skill creation/update proposal produced by post-session distillation."""

    action: Literal["create", "patch", "update"]
    name: str
    description: str = ""
    content: str = ""
    old_string: str = ""
    new_string: str = ""
    tags: tuple[str, ...] = ()
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.action not in ("create", "patch", "update"):
            raise ValueError(
                f"SkillCurationProposal.action must be 'create', 'patch', or 'update', got {self.action!r}"
            )
        if not isinstance(self.tags, tuple):
            object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))


@dataclass(frozen=True)
class CurationResult:
    """Outcome summary returned by ``SkillCurator.curate`` / ``AIAgent.curate_skills``."""

    status: Literal["applied", "draft", "skipped", "error"]
    proposals: tuple[SkillCurationProposal, ...] = ()
    applied: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()
    skipped_reason: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("applied", "draft", "skipped", "error"):
            raise ValueError(
                f"CurationResult.status must be 'applied', 'draft', 'skipped', or 'error', got {self.status!r}"
            )
        if not isinstance(self.proposals, tuple):
            object.__setattr__(self, "proposals", tuple(self.proposals))
        if not isinstance(self.applied, tuple):
            object.__setattr__(self, "applied", tuple(str(x) for x in self.applied))
        if not isinstance(self.rejected, tuple):
            object.__setattr__(self, "rejected", tuple(str(x) for x in self.rejected))


@runtime_checkable
class CuratorReviewHandler(Protocol):
    """Caller-injected review gate approving or rejecting curated skill proposals."""

    def review(self, proposal: SkillCurationProposal) -> bool | Awaitable[bool]:
        """Return ``True`` to apply ``proposal`` or ``False`` to reject it."""
        ...


# ---------------------------------------------------------------------------
# Approval & Clarification
# ---------------------------------------------------------------------------


class RiskLevel(StrEnum):
    """Severity classification for a gated command or file-write operation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalAction(StrEnum):
    """Granular approval decision returned by an ``ApprovalHandler``."""

    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    ALLOW_PATTERN = "allow_pattern"
    DENY = "deny"


@dataclass(frozen=True)
class ApprovalRequest:
    """Structured request presented to an ``ApprovalHandler``."""

    tool_name: str
    action: str
    target: str
    reason: str
    risk_level: RiskLevel = RiskLevel.HIGH
    pattern_key: str | None = None
    session_id: str = ""
    tool_call_id: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        level = self.risk_level if isinstance(self.risk_level, RiskLevel) else RiskLevel(str(self.risk_level))
        object.__setattr__(self, "risk_level", level)
        object.__setattr__(self, "details", dict(self.details) if self.details else {})


@dataclass(frozen=True)
class ApprovalDecision:
    """Decision returned by an ``ApprovalHandler``."""

    approved: bool
    action: ApprovalAction = ApprovalAction.DENY
    reason: str = ""
    pattern: str | None = None

    def __post_init__(self) -> None:
        action = self.action if isinstance(self.action, ApprovalAction) else ApprovalAction(str(self.action))
        if self.approved and action is ApprovalAction.DENY:
            action = ApprovalAction.ALLOW_ONCE
        elif not self.approved and action is not ApprovalAction.DENY:
            action = ApprovalAction.DENY
        object.__setattr__(self, "action", action)

    @classmethod
    def allow_once(cls, reason: str = "") -> ApprovalDecision:
        return cls(approved=True, action=ApprovalAction.ALLOW_ONCE, reason=reason)

    @classmethod
    def allow_session(cls, reason: str = "") -> ApprovalDecision:
        return cls(approved=True, action=ApprovalAction.ALLOW_SESSION, reason=reason)

    @classmethod
    def allow_pattern(cls, pattern: str, reason: str = "") -> ApprovalDecision:
        return cls(approved=True, action=ApprovalAction.ALLOW_PATTERN, reason=reason, pattern=pattern)

    @classmethod
    def deny(cls, reason: str = "") -> ApprovalDecision:
        return cls(approved=False, action=ApprovalAction.DENY, reason=reason)


@runtime_checkable
class ApprovalHandler(Protocol):
    """Caller-injected approval callback for dangerous commands and sensitive writes."""

    def approve(self, request: ApprovalRequest) -> ApprovalDecision | Awaitable[ApprovalDecision]:
        """Decide whether to allow or deny ``request``."""
        ...


@dataclass(frozen=True)
class ClarifyRequest:
    """Structured clarifying question emitted by the ``clarify`` tool."""

    question: str
    choices: tuple[str, ...] = ()
    default: str | None = None
    session_id: str = ""
    tool_call_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(str(c) for c in self.choices))
        object.__setattr__(self, "metadata", dict(self.metadata) if self.metadata else {})


@dataclass(frozen=True)
class ClarifyResponse:
    """Answer returned by a ``ClarifyHandler``."""

    answer: str
    selected_choice: str | None = None
    cancelled: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata) if self.metadata else {})


@runtime_checkable
class ClarifyHandler(Protocol):
    """Caller-injected callback that answers clarifying questions from the agent."""

    def clarify(self, request: ClarifyRequest) -> ClarifyResponse | Awaitable[ClarifyResponse]:
        """Return a ``ClarifyResponse`` answering ``request``."""
        ...


# ---------------------------------------------------------------------------
# Context Engine (harvested from agent/context_engine.py)
# ---------------------------------------------------------------------------


class ContextEngine(ABC):
    """Abstract base class for pluggable conversation context management.

    Lifecycle:
    ``on_session_start()`` -> per request ``prepare_messages()`` -> per API
    response ``update_from_response()`` -> ``should_compress()`` /
    ``compress()`` -> ``on_turn_complete()`` -> ``on_session_end()``.
    """

    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0
    threshold_tokens: int = 0
    context_length: int = 0
    compression_count: int = 0
    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this context engine (e.g. ``'default'``)."""

    def prepare_messages(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        """Optionally transform or select request messages before an LLM call.

        Returned messages apply only to the current request and MUST NOT mutate
        persisted transcript state. Default implementation returns
        ``request_messages`` unchanged.
        """
        return request_messages

    def update_from_response(self, usage: Mapping[str, Any]) -> None:
        """Update tracked token usage after an LLM response."""
        prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        total = int(usage.get("total_tokens", prompt + completion) or 0)
        if prompt > 0:
            self.last_prompt_tokens = prompt
        self.last_completion_tokens = completion
        self.last_total_tokens = total

    @abstractmethod
    def should_compress(
        self,
        prompt_tokens: int | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Return ``True`` when context compaction should run."""

    def should_compress_info(
        self,
        prompt_tokens: int | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str | None]:
        """Return ``(should_compress, block_reason)``."""
        return self.should_compress(prompt_tokens, messages), None

    @abstractmethod
    def compress(
        self,
        messages: list[dict[str, Any]],
        *,
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        """Compact ``messages`` into a valid message list fitting the context budget."""

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        *,
        cold_cache: bool = False,
        turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministically trim stale tool-result payloads without an LLM call."""
        return messages, 0

    def on_turn_complete(
        self,
        messages: list[dict[str, Any]],
        usage: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Observe a completed turn (read-only snapshot of messages and usage)."""

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        """Called once when a session initializes."""

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Called at real session boundaries (close/reset), never per-turn."""

    def on_session_reset(self) -> None:
        """Reset per-session counters and calibration state."""
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.compression_count = 0

    def get_tools(self) -> list[dict[str, Any]]:
        """Optional tool definitions exposed by this context engine."""
        return []

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Alias for :meth:`get_tools` for schema-builder compatibility."""
        return self.get_tools()

    def handle_tool_call(self, name: str, args: Mapping[str, Any], **kwargs: Any) -> str:
        """Handle a call to a tool returned by :meth:`get_tools`."""
        return json.dumps({"error": f"Unknown context engine tool: {name}"})

    def get_status(self) -> dict[str, Any]:
        """Standard status snapshot for telemetry and inspection."""
        last_prompt = max(self.last_prompt_tokens, 0)
        return {
            "name": self.name,
            "last_prompt_tokens": last_prompt,
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "usage_percent": min(100.0, last_prompt / self.context_length * 100.0) if self.context_length else 0.0,
            "compression_count": self.compression_count,
        }

    def update_model(self, model: str, context_length: int) -> None:
        """Recompute threshold tokens after a model or fallback switch."""
        self.context_length = context_length
        self.threshold_tokens = int(context_length * self.threshold_percent)

    def reconfigure(self, config: Any) -> None:
        """Optionally apply updated compaction settings at runtime (no-op by default)."""

    def clone_for_agent(self) -> ContextEngine:
        """Create an isolated copy for a child or sibling agent instance."""
        return copy.deepcopy(self)


# ---------------------------------------------------------------------------
# Delegation Provider (harvested from agent/delegation_provider.py)
# ---------------------------------------------------------------------------

RESERVED_TASK_PARAMETERS: frozenset[str] = frozenset({
    "goal",
    "context",
    "index",
    "output_schema",
    "images",
    "group",
    "role",
    "toolsets",
    "provider",
    "model",
    "base_url",
    "api_key",
    "api_mode",
})


class DelegationRouteError(ValueError):
    """Raised by :meth:`DelegationProvider.resolve_route` to refuse a task."""


@dataclass(frozen=True)
class DelegationRoute:
    """Resolved execution route for a delegated child agent task."""

    provider: ProviderConfig | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    toolsets: tuple[str, ...] | None = None
    max_iterations: int | None = None
    timeout_seconds: float | None = None
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.toolsets is not None:
            object.__setattr__(self, "toolsets", tuple(str(t) for t in self.toolsets))
        object.__setattr__(self, "metadata", dict(self.metadata) if self.metadata else {})


class DelegationProvider(ABC):
    """Abstract base class for pluggable subagent delegation routing."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this delegation routing provider."""

    def extra_task_schema_params(self, config: DelegationConfig) -> dict[str, dict[str, Any]]:
        """Additional per-task JSON-schema properties merged into ``delegate_task``.

        Must be deterministic for a given ``config`` (part of the cached prompt
        prefix). Parameter names in :data:`RESERVED_TASK_PARAMETERS` are refused.
        """
        return {}

    def description(self, config: DelegationConfig) -> str:
        """Optional deterministic guidance appended to the ``delegate_task`` description."""
        return ""

    @abstractmethod
    def resolve_route(
        self,
        task: Mapping[str, Any],
        config: DelegationConfig,
    ) -> DelegationRoute:
        """Determine the execution route for a single delegated task.

        Raise :class:`DelegationRouteError` to refuse the task with an
        actionable error message returned to the parent model.
        """


# ---------------------------------------------------------------------------
# Terminal Execution Protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandResult:
    """Normalized outcome of executing a foreground command in a terminal backend."""

    stdout: str = ""
    stderr: str = ""
    output: str = ""
    exit_code: int = 0
    timed_out: bool = False
    interrupted: bool = False
    truncated: bool = False
    duration_ms: float = 0.0
    cwd: str | None = None


@runtime_checkable
class TerminalBackend(Protocol):
    """Structural protocol satisfied by every terminal execution backend."""

    @property
    def name(self) -> str:
        """Short backend identifier (e.g. ``'local'`` or a custom registered backend name)."""
        ...

    def execute(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
        interrupt_token: Any = None,
        max_output_chars: int | None = None,
    ) -> CommandResult:
        """Run a foreground shell command and return a normalized ``CommandResult``."""
        ...

    def start_background(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Any:
        """Start a detached/background command and return a process handle."""
        ...

    def cleanup(self) -> None:
        """Tear down backend-owned resources (sandboxes, subprocesses, temp dirs)."""
        ...
