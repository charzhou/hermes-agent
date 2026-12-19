"""Headless, dependency-injected enterprise approval and clarify engine for ``hermes-core``."""

from __future__ import annotations

from hermes_core.approval.clarify import (
    MAX_CHOICE_CHARS,
    MAX_CHOICES,
    MAX_QUESTIONS,
    RECOMMENDED_LABEL,
    ClarifyCallable,
    ClarifyGate,
    ClarifyOutcome,
    ClarifyResult,
    mark_recommended,
    strip_recommended,
)
from hermes_core.approval.detection import (
    DANGEROUS_ENV_KEYS,
    DANGEROUS_ENV_KEYS_CRITICAL,
    DANGEROUS_ENV_KEYS_HIGH,
    DANGEROUS_PATTERNS,
    HARDLINE_PATTERNS,
    INVISIBLE_CHARS,
    SCAN_INCOMPLETE_DESCRIPTION,
    CommandAnalysis,
    CommandFinding,
    analyze_command,
    analyze_env_overrides,
    detect_dangerous_command,
    detect_hardline_command,
    first_threat_message,
    has_allowlist_shell_operator,
    match_allow_patterns,
    match_deny_patterns,
    match_text_deny_patterns,
    match_write_allow_patterns,
    scan_for_threats,
)
from hermes_core.approval.gate import ApprovalCallable, ApprovalGate, GateResult, preapproval_note
from hermes_core.approval.smart import (
    SmartApprovalEvaluator,
    SmartLLMCallable,
    SmartOutcome,
    SmartVerdict,
    build_smart_approval_messages,
    strip_shell_comments,
)
from hermes_core.approval.write_approval import (
    HOME_CREDENTIAL_DIRS,
    HOME_CREDENTIAL_FILES,
    SHELL_RC_FILES,
    WriteCategory,
    WriteCheckResult,
    classify_file_read,
    classify_file_write,
    deny_key,
    deny_path_under,
    get_nt_namespace_error,
    is_blocked_device_path,
    is_credential_name,
    is_nt_namespace_path,
    is_path_within,
    is_project_env_basename,
    is_pseudo_filesystem_write_path,
)

__all__ = [
    "ApprovalCallable", "ApprovalGate", "ClarifyCallable", "ClarifyGate", "ClarifyOutcome",
    "ClarifyResult", "CommandAnalysis", "CommandFinding", "DANGEROUS_ENV_KEYS",
    "DANGEROUS_ENV_KEYS_CRITICAL", "DANGEROUS_ENV_KEYS_HIGH", "DANGEROUS_PATTERNS", "GateResult",
    "HARDLINE_PATTERNS", "HOME_CREDENTIAL_DIRS", "HOME_CREDENTIAL_FILES", "INVISIBLE_CHARS",
    "MAX_CHOICES", "MAX_CHOICE_CHARS", "MAX_QUESTIONS", "RECOMMENDED_LABEL",
    "SCAN_INCOMPLETE_DESCRIPTION", "SHELL_RC_FILES", "SmartApprovalEvaluator", "SmartLLMCallable",
    "SmartOutcome", "SmartVerdict", "WriteCategory", "WriteCheckResult", "analyze_command",
    "analyze_env_overrides", "build_smart_approval_messages", "classify_file_read",
    "classify_file_write", "deny_key", "deny_path_under", "detect_dangerous_command",
    "detect_hardline_command", "first_threat_message", "get_nt_namespace_error",
    "has_allowlist_shell_operator", "is_blocked_device_path", "is_credential_name",
    "is_nt_namespace_path", "is_path_within", "is_project_env_basename",
    "is_pseudo_filesystem_write_path", "mark_recommended", "match_allow_patterns",
    "match_deny_patterns", "match_text_deny_patterns", "match_write_allow_patterns",
    "preapproval_note", "scan_for_threats", "strip_recommended", "strip_shell_comments",
]
