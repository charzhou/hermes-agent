"""Enterprise LLM provider protocol layer for ``hermes-core``.

Supports the 4 canonical LLM wire protocols (:class:`~hermes_core.config.ApiMode`):
- ``openai_client``: OpenAI Chat Completions & stateless OpenAI Responses API.
- ``anthropic_adapter``: Native Anthropic Messages API (lazy ``anthropic`` SDK).
- ``google_genai_adapter``: Google GenAI SDK protocol (lazy ``google-genai`` SDK).

Plus protocol-agnostic primitives:
- ``base``: Unified :class:`LLMClient`, :class:`LLMResponse`, :class:`ToolCall`,
  :class:`UsageInfo`, :class:`StreamCallbacks`, exceptions, and pure wire helpers.
- ``client_factory``: :class:`ClientFactory` and :func:`create_llm_client`.
- ``error_classifier``: Battle-tested API error classification & failover policy.
- ``metadata``: Static model context-length & capability registry with caller overrides.

Zero ambient ``os.environ`` reads, zero disk persistence, zero network metadata fetches,
and zero mutable process-global state.
"""

from __future__ import annotations

from hermes_core.providers.anthropic_adapter import (
    AnthropicClient,
    RejectedThinkingTracker,
    apply_anthropic_prompt_caching,
    build_anthropic_client,
    convert_messages_to_anthropic,
    convert_tools_to_anthropic,
    evict_excess_anthropic_images,
    normalize_anthropic_response,
    require_anthropic_sdk,
    resolve_anthropic_thinking,
    strip_anthropic_cache_control,
)
from hermes_core.providers.base import (
    EmptyStreamError,
    InvalidProviderResponseError,
    LLMClient,
    LLMError,
    LLMResponse,
    ProviderStreamError,
    RedirectRefusedError,
    StreamCallbacks,
    StreamStallError,
    ToolCall,
    UsageInfo,
    build_httpx_client,
    make_same_origin_redirect_hook,
    normalize_finish_reason,
    repair_tool_call_arguments,
    repair_tool_call_arguments_with_flag,
    sanitize_structure_surrogates,
    sanitize_surrogates,
    strip_nullable_unions,
    strip_pattern_and_format,
    strip_slash_enum,
    tool_history_for_request,
)
from hermes_core.providers.client_factory import (
    ClientBuilder,
    ClientFactory,
    create_llm_client,
)
from hermes_core.providers.error_classifier import (
    ClassifiedError,
    ErrorClassifier,
    FailoverReason,
    classify_api_error,
    names_missing_model,
    names_quota_exhaustion,
    parse_retry_after_seconds,
    provider_retry_after_seconds,
    reset_delay_from_message,
)
from hermes_core.providers.google_genai_adapter import (
    GOOGLE_GENAI_DEFAULT_BASE_URL,
    GoogleGenAIClient,
    build_google_genai_client,
    build_google_tool_config,
    convert_messages_to_google_genai,
    convert_tools_to_google_genai,
    normalize_google_genai_response,
    require_google_genai_sdk,
    resolve_google_thinking_config,
    stream_google_genai_with_callbacks,
)
from hermes_core.providers.metadata import (
    DEFAULT_CONTEXT_LENGTHS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    ModelMetadata,
    ModelMetadataRegistry,
    estimate_messages_tokens_rough,
    estimate_request_tokens_rough,
    estimate_tokens_rough,
    estimate_tools_tokens_rough,
    get_context_length_from_provider_error,
    get_model_context_length,
    get_model_max_output_tokens,
    is_output_cap_error,
    is_reasoning_model,
    parse_available_output_tokens_from_error,
    parse_context_limit_from_error,
)
from hermes_core.providers.openai_client import (
    OPENAI_DEFAULT_BASE_URL,
    OpenAIClient,
    build_prompt_cache_key,
    convert_messages_to_responses_input,
    convert_tools_to_responses,
    normalize_chat_completion_response,
    normalize_responses_response,
    sanitize_chat_messages,
    sanitize_chat_tools,
)

__all__ = [
    # Core contract & errors
    "EmptyStreamError",
    "InvalidProviderResponseError",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "ProviderStreamError",
    "RedirectRefusedError",
    "StreamCallbacks",
    "StreamStallError",
    "ToolCall",
    "UsageInfo",
    # Factory
    "ClientBuilder",
    "ClientFactory",
    "create_llm_client",
    # Error classifier
    "ClassifiedError",
    "ErrorClassifier",
    "FailoverReason",
    "classify_api_error",
    "names_missing_model",
    "names_quota_exhaustion",
    "parse_retry_after_seconds",
    "provider_retry_after_seconds",
    "reset_delay_from_message",
    # Metadata
    "DEFAULT_CONTEXT_LENGTHS",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "ModelMetadata",
    "ModelMetadataRegistry",
    "estimate_messages_tokens_rough",
    "estimate_request_tokens_rough",
    "estimate_tokens_rough",
    "estimate_tools_tokens_rough",
    "get_context_length_from_provider_error",
    "get_model_context_length",
    "get_model_max_output_tokens",
    "is_output_cap_error",
    "is_reasoning_model",
    "parse_available_output_tokens_from_error",
    "parse_context_limit_from_error",
    # Adapters
    "AnthropicClient",
    "GOOGLE_GENAI_DEFAULT_BASE_URL",
    "GoogleGenAIClient",
    "OPENAI_DEFAULT_BASE_URL",
    "OpenAIClient",
    "RejectedThinkingTracker",
    # Adapter helpers & lazy SDK guards
    "apply_anthropic_prompt_caching",
    "build_anthropic_client",
    "build_google_genai_client",
    "build_google_tool_config",
    "build_httpx_client",
    "build_prompt_cache_key",
    "convert_messages_to_anthropic",
    "convert_messages_to_google_genai",
    "convert_messages_to_responses_input",
    "convert_tools_to_anthropic",
    "convert_tools_to_google_genai",
    "convert_tools_to_responses",
    "evict_excess_anthropic_images",
    "make_same_origin_redirect_hook",
    "normalize_anthropic_response",
    "normalize_chat_completion_response",
    "normalize_finish_reason",
    "normalize_google_genai_response",
    "normalize_responses_response",
    "repair_tool_call_arguments",
    "repair_tool_call_arguments_with_flag",
    "require_anthropic_sdk",
    "require_google_genai_sdk",
    "resolve_anthropic_thinking",
    "resolve_google_thinking_config",
    "sanitize_chat_messages",
    "sanitize_chat_tools",
    "sanitize_structure_surrogates",
    "sanitize_surrogates",
    "stream_google_genai_with_callbacks",
    "strip_anthropic_cache_control",
    "strip_nullable_unions",
    "strip_pattern_and_format",
    "strip_slash_enum",
    "tool_history_for_request",
]
