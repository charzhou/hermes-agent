"""Agent core engine package for ``hermes-core``.

Modules:
- ``core``: :class:`AIAgent` embeddable agent facade and lifecycle manager.
- ``loop``: Synchronous turn loop (:func:`run_turn_loop`) and :class:`TurnResult`.
- ``async_bridge``: First-class async execution (:func:`arun_conversation`, :func:`astream`).
- ``prompt_builder``: Byte-stable 3-tier system prompt assembly and :class:`SubdirectoryHintTracker`.
- ``prompt_caching``: Anthropic/OpenAI prompt caching and per-instance :class:`StablePrefixRegistry`.
- ``message_flow``: Role alternation, orphan tool repair, thinking preservation, and ``/steer`` injection.
- ``compression``: Multi-stage :class:`ContextCompressor` (pruning -> aux summary -> static fallback).
- ``context_engine``: :class:`DefaultContextEngine` and :func:`sanitize_memory_context`.
- ``auxiliary``: Per-agent :class:`AuxiliaryClient` (fires only ``pre/post_auxiliary_call`` hooks).
- ``curator``: Post-session automatic skill distillation (:class:`SkillCurator`).
- ``subagents``: :class:`DelegationRunner`, :class:`DefaultDelegationProvider`, :class:`ScopedIterationBudget`.
- ``iteration_budget``: Thread-safe shared parent+child :class:`IterationBudget`.
- ``retry_utils``: Decorrelated jittered backoff and provider ``Retry-After`` parsing.
"""

from __future__ import annotations

from hermes_core.agent.async_bridge import arun_conversation, astream
from hermes_core.agent.auxiliary import AuxiliaryClient, ClientFactoryFn
from hermes_core.agent.compression import (
    SUMMARY_END_MARKER,
    SUMMARY_PREFIX,
    ContextCompressor,
)
from hermes_core.agent.context_engine import (
    DefaultContextEngine,
    sanitize_memory_context,
)
from hermes_core.agent.core import AIAgent
from hermes_core.agent.curator import (
    CurationResult,
    CuratorReviewCallable,
    CuratorReviewHandler,
    SkillCurationProposal,
    SkillCurator,
)
from hermes_core.agent.iteration_budget import (
    IterationBudget,
    allows_another_model_call,
    normalize_budget_warning_ratio,
)
from hermes_core.agent.loop import TurnResult, run_turn_loop
from hermes_core.agent.message_flow import (
    STEER_DISPLAY_KIND,
    STEER_MARKER_CLOSE,
    STEER_MARKER_OPEN,
    build_assistant_message_dict,
    build_tool_result_message,
    canonicalize_api_tool_calls,
    clone_message_for_send,
    close_interrupted_tool_sequence,
    flatten_message_text,
    format_steer_marker,
    inject_steer_after_tool_results,
    normalize_finish_reason,
    repair_message_sequence,
    repair_tool_call_arguments,
    sanitize_messages_surrogates,
    sanitize_tool_pairs,
    steer_user_row,
    strip_internal_fields,
    strip_internal_markup,
    strip_think_blocks,
    uniquify_tool_call_ids,
)
from hermes_core.agent.prompt_builder import (
    DEFAULT_AGENT_IDENTITY,
    SubdirectoryHintTracker,
    SystemPromptParts,
    build_memory_guidance,
    build_skills_index_prompt,
    build_system_prompt,
    build_system_prompt_parts,
    build_workspace_context_prompt,
    execution_guidance_text,
)
from hermes_core.agent.prompt_caching import (
    StablePrefixRegistry,
    apply_anthropic_prompt_caching,
    build_openai_cache_kwargs,
    count_cache_markers,
    effective_cache_ttl,
    is_one_shot_request,
    strip_anthropic_cache_control,
)
from hermes_core.agent.retry_utils import (
    format_reset_window,
    interruptible_sleep,
    jittered_backoff,
    parse_retry_after_seconds,
    provider_retry_after_seconds,
    reset_delay_from_message,
)
from hermes_core.agent.subagents import (
    DELEGATE_BLOCKED_TOOLS,
    DELEGATE_BLOCKED_TOOLSETS,
    ORCHESTRATOR_BLOCKED_TOOLS,
    DefaultDelegationProvider,
    DelegationRunner,
    ScopedIterationBudget,
    SubagentTaskOutcome,
    append_output_contract,
    coerce_output_schema,
    extract_json_candidate,
    resolve_child_tool_surface,
    validate_output,
)

__all__ = [
    "AIAgent",
    "AuxiliaryClient",
    "ClientFactoryFn",
    "ContextCompressor",
    "CurationResult",
    "CuratorReviewCallable",
    "CuratorReviewHandler",
    "DEFAULT_AGENT_IDENTITY",
    "DELEGATE_BLOCKED_TOOLS",
    "DELEGATE_BLOCKED_TOOLSETS",
    "DefaultContextEngine",
    "DefaultDelegationProvider",
    "DelegationRunner",
    "IterationBudget",
    "ORCHESTRATOR_BLOCKED_TOOLS",
    "STEER_DISPLAY_KIND",
    "STEER_MARKER_CLOSE",
    "STEER_MARKER_OPEN",
    "SUMMARY_END_MARKER",
    "SUMMARY_PREFIX",
    "ScopedIterationBudget",
    "SkillCurationProposal",
    "SkillCurator",
    "StablePrefixRegistry",
    "SubagentTaskOutcome",
    "SubdirectoryHintTracker",
    "SystemPromptParts",
    "TurnResult",
    "allows_another_model_call",
    "append_output_contract",
    "apply_anthropic_prompt_caching",
    "arun_conversation",
    "astream",
    "build_assistant_message_dict",
    "build_memory_guidance",
    "build_openai_cache_kwargs",
    "build_skills_index_prompt",
    "build_system_prompt",
    "build_system_prompt_parts",
    "build_tool_result_message",
    "build_workspace_context_prompt",
    "canonicalize_api_tool_calls",
    "clone_message_for_send",
    "close_interrupted_tool_sequence",
    "coerce_output_schema",
    "count_cache_markers",
    "effective_cache_ttl",
    "execution_guidance_text",
    "extract_json_candidate",
    "flatten_message_text",
    "format_reset_window",
    "format_steer_marker",
    "inject_steer_after_tool_results",
    "interruptible_sleep",
    "is_one_shot_request",
    "jittered_backoff",
    "normalize_budget_warning_ratio",
    "normalize_finish_reason",
    "parse_retry_after_seconds",
    "provider_retry_after_seconds",
    "repair_message_sequence",
    "repair_tool_call_arguments",
    "reset_delay_from_message",
    "resolve_child_tool_surface",
    "run_turn_loop",
    "sanitize_memory_context",
    "sanitize_messages_surrogates",
    "sanitize_tool_pairs",
    "steer_user_row",
    "strip_anthropic_cache_control",
    "strip_internal_fields",
    "strip_internal_markup",
    "strip_think_blocks",
    "uniquify_tool_call_ids",
    "validate_output",
]
