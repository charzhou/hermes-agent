"""``hermes-core`` — Embeddable Enterprise AI Agent SDK (Python >= 3.14).

Pure, zero-global, dependency-injected agent core carved from Hermes Agent:
- Zero ambient ``os.environ`` / ``.env`` / ``~/.hermes`` reads.
- Zero import-time side effects (no network, disk, or background thread creation on import).
- Strict per-instance isolation for multi-tenant concurrent execution.
- Byte-stable system prompt invariant with Anthropic/OpenAI prompt caching.
- First-class sync (``chat`` / ``run_conversation``) and async (``arun_conversation`` / ``astream``) APIs.

Low-level helpers (``ContextCompressor``, ``AuxiliaryClient``, ``ErrorClassifier``,
``ModelMetadataRegistry``, ``SecretRedactor``, ``ToolSearchConfig``, etc.) remain
cleanly importable from their respective subpackages (``hermes_core.agent``,
``hermes_core.providers``, ``hermes_core.runtime``, ``hermes_core.approval``,
``hermes_core.tools``).
"""

from __future__ import annotations

from hermes_core.agent import (
    AIAgent,
    DefaultContextEngine,
    DefaultDelegationProvider,
    IterationBudget,
    SkillCurator,
    TurnResult,
)
from hermes_core.approval import (
    ApprovalGate,
    ClarifyGate,
    SmartApprovalEvaluator,
)
from hermes_core.config import (
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    CompressionConfig,
    DelegationConfig,
    MCPServerConfig,
    ProviderConfig,
    SkillCuratorConfig,
    TerminalConfig,
)
from hermes_core.events import EventCallback, EventType, StreamEvent
from hermes_core.persistence import (
    DirectorySkillSource,
    InMemoryMemoryStore,
    InMemorySessionStore,
    InMemorySkillSource,
    ScopedSessionStore,
    SQLiteSessionStore,
)
from hermes_core.providers import (
    AnthropicClient,
    ClientFactory,
    GoogleGenAIClient,
    LLMClient,
    LLMResponse,
    OpenAIClient,
    ToolCall,
    UsageInfo,
    create_llm_client,
)
from hermes_core.runtime import (
    ApprovalAction,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    ClarifyHandler,
    ClarifyRequest,
    ClarifyResponse,
    CommandResult,
    ContextEngine,
    CurationResult,
    CuratorReviewHandler,
    DelegationProvider,
    HookRegistry,
    InterruptToken,
    MemoryEntry,
    MemoryStore,
    MessageRecord,
    RiskLevel,
    SearchHit,
    SessionRecord,
    SessionStore,
    SkillCurationProposal,
    SkillDocument,
    SkillSource,
    TerminalBackend,
)
from hermes_core.terminal_backends import (
    LocalTerminalBackend,
    ProcessRegistry,
    TerminalBackendFactory,
    create_terminal_backend,
)
from hermes_core.tools import (
    MCPClientManager,
    ToolEntry,
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
    register_builtin_tools,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Agent Core
    "AIAgent",
    "DefaultContextEngine",
    "DefaultDelegationProvider",
    "IterationBudget",
    "SkillCurator",
    "TurnResult",
    # Config
    "AgentConfig",
    "ApiMode",
    "ApprovalConfig",
    "CompressionConfig",
    "DelegationConfig",
    "MCPServerConfig",
    "ProviderConfig",
    "SkillCuratorConfig",
    "TerminalConfig",
    # Events
    "EventCallback",
    "EventType",
    "StreamEvent",
    # Runtime & Extension Protocols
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
    "HookRegistry",
    "InterruptToken",
    "MemoryEntry",
    "MemoryStore",
    "MessageRecord",
    "RiskLevel",
    "SearchHit",
    "SessionRecord",
    "SessionStore",
    "SkillCurationProposal",
    "SkillDocument",
    "SkillSource",
    "TerminalBackend",
    # Persistence
    "DirectorySkillSource",
    "InMemoryMemoryStore",
    "InMemorySessionStore",
    "InMemorySkillSource",
    "ScopedSessionStore",
    "SQLiteSessionStore",
    # Providers
    "AnthropicClient",
    "ClientFactory",
    "GoogleGenAIClient",
    "LLMClient",
    "LLMResponse",
    "OpenAIClient",
    "ToolCall",
    "UsageInfo",
    "create_llm_client",
    # Approval & Clarify
    "ApprovalGate",
    "ClarifyGate",
    "SmartApprovalEvaluator",
    # Terminal Backends & Processes
    "LocalTerminalBackend",
    "ProcessRegistry",
    "TerminalBackendFactory",
    "create_terminal_backend",
    # Tools & MCP
    "MCPClientManager",
    "ToolEntry",
    "ToolExecutionContext",
    "ToolExecutor",
    "ToolRegistry",
    "register_builtin_tools",
]
