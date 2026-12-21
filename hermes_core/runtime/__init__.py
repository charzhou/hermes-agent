"""Core runtime infrastructure for ``hermes-core``.

Modules:
- ``protocols``: Extension ABCs, structural Protocols, and interchange data models.
- ``hooks``: Per-instance, thread-safe ``HookRegistry`` with signature tolerance.
- ``context``: ``InterruptToken``, ``RunContext``, and ``contextvars`` thread propagation.
- ``redaction``: Pure secret redaction engine and per-agent ``SecretRedactor``.
- ``subprocess_compat``: Cross-platform Windows console hiding and process-tree teardown.
- ``ssl_verify``: Pure, per-client TLS context builder using ``truststore`` when available.
- ``async_utils``: Leak-safe coroutine scheduling and sync/async bridging helpers.
- ``execution``: Host-owned thread pools and ordered storage dispatch.
- ``timeouts``: Monotonic ``Deadline`` and reasoning-model stale-timeout floors.
"""

from __future__ import annotations

from hermes_core.runtime.async_utils import (
    aresolve_maybe_awaitable,
    consume_detached_task_result,
    resolve_maybe_awaitable,
    run_async_in_sync,
    safe_schedule_threadsafe,
)
from hermes_core.runtime.context import (
    InterruptToken,
    RunContext,
    bind_run_context,
    current_run_context,
    propagate_context_to_thread,
    spawn_context_thread,
)
from hermes_core.runtime.execution import ExecutionPools
from hermes_core.runtime.hooks import (
    FAIL_CLOSED_HOOKS,
    KNOWN_HOOKS,
    HookEntry,
    HookRegistry,
)
from hermes_core.runtime.protocols import (
    RESERVED_TASK_PARAMETERS,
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
    DelegationRoute,
    DelegationRouteError,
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
from hermes_core.runtime.redaction import (
    REDACT_WALK_DEPTH_MARKER,
    REDACT_WALK_MAX_DEPTH,
    REDACTION_UNAVAILABLE,
    SecretRedactor,
    is_secret_field_name,
    mask_secret,
    redact_for_egress,
    redact_structured,
    redact_terminal_output,
    redact_text,
)
from hermes_core.runtime.ssl_verify import (
    build_ssl_context,
    resolve_httpx_verify,
)
from hermes_core.runtime.subprocess_compat import (
    IS_WINDOWS,
    terminate_process_tree,
    windows_hide_flags,
)
from hermes_core.runtime.timeouts import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_STREAM_STALE_TIMEOUT_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    Deadline,
    get_reasoning_stale_timeout_floor,
    resolve_stream_stale_timeout,
)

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
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "DEFAULT_STREAM_STALE_TIMEOUT_SECONDS",
    "DEFAULT_TOOL_TIMEOUT_SECONDS",
    "Deadline",
    "DelegationProvider",
    "DelegationRoute",
    "DelegationRouteError",
    "FAIL_CLOSED_HOOKS",
    "HookEntry",
    "HookRegistry",
    "IS_WINDOWS",
    "ExecutionPools",
    "InterruptToken",
    "KNOWN_HOOKS",
    "MemoryEntry",
    "MemoryStore",
    "MessageRecord",
    "REDACTION_UNAVAILABLE",
    "REDACT_WALK_DEPTH_MARKER",
    "REDACT_WALK_MAX_DEPTH",
    "RESERVED_TASK_PARAMETERS",
    "RiskLevel",
    "RunContext",
    "SearchHit",
    "SecretRedactor",
    "SessionRecord",
    "SessionStore",
    "SkillCurationProposal",
    "SkillDocument",
    "SkillSource",
    "TerminalBackend",
    "aresolve_maybe_awaitable",
    "bind_run_context",
    "build_ssl_context",
    "consume_detached_task_result",
    "current_run_context",
    "get_reasoning_stale_timeout_floor",
    "is_secret_field_name",
    "mask_secret",
    "propagate_context_to_thread",
    "redact_for_egress",
    "redact_structured",
    "redact_terminal_output",
    "redact_text",
    "resolve_httpx_verify",
    "resolve_maybe_awaitable",
    "resolve_stream_stale_timeout",
    "run_async_in_sync",
    "safe_schedule_threadsafe",
    "spawn_context_thread",
    "terminate_process_tree",
    "windows_hide_flags",
]
