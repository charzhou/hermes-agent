"""Per-instance, thread-safe ``ApprovalGate`` for commands, writes, code, and tool escalations."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hermes_core.approval.detection import (
    SCAN_INCOMPLETE_DESCRIPTION,
    CommandAnalysis,
    analyze_command,
    match_allow_patterns,
    match_deny_patterns,
    match_text_deny_patterns,
    match_write_allow_patterns,
)
from hermes_core.approval.smart import SmartApprovalEvaluator, SmartOutcome
from hermes_core.approval.write_approval import WriteCheckResult, classify_file_write
from hermes_core.config import ApprovalConfig
from hermes_core.events import EventCallback, EventType, StreamEvent
from hermes_core.runtime.async_utils import aresolve_maybe_awaitable, resolve_maybe_awaitable
from hermes_core.runtime.protocols import (
    ApprovalAction,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    RiskLevel,
)
from hermes_core.runtime.redaction import SecretRedactor

logger = logging.getLogger(__name__)
_DENIAL_TALLY_MAX = 256
_CONSENT = frozenset({ApprovalAction.ALLOW_ONCE, ApprovalAction.ALLOW_SESSION, ApprovalAction.ALLOW_PATTERN})
_ENV_PREFIXES = ("dangerous_env:", "hardline_env:", "dangerous_env_value:", "env_command_substitution:")
_SCOPES = {
    "allowlist": "configured allow_patterns rule `{rule}`",
    "write_allowlist": "configured write_allow_patterns rule `{rule}`",
    "session_pattern": "a session pattern approval `{rule}` granted earlier in this session",
    "session": "a session approval granted earlier in this session",
}
ApprovalCallable = Callable[[ApprovalRequest], ApprovalDecision | Awaitable[ApprovalDecision]]
_UNSET: Any = object()


def preapproval_note(entries: Iterable[Mapping[str, str]]) -> str:
    items = list(entries)
    if not items:
        return ""
    reasons = list(dict.fromkeys((f"{e.get('description', '')}: " if len(items) > 1 else "") + _SCOPES.get(e.get("scope", "session"), _SCOPES["session"]).format(rule=e.get("rule", "")) for e in items))
    return f"Flagged ({'; '.join(e.get('description', '') for e in items)}) and pre-approved by {'; '.join(reasons)}."


@dataclass(frozen=True, slots=True)
class GateResult:
    approved: bool
    action: ApprovalAction
    reason: str = ""
    message: str | None = None
    risk_level: RiskLevel = RiskLevel.LOW
    pattern_key: str | None = None
    pattern_keys: tuple[str, ...] = ()
    source: str = "safe"
    hardline: bool = False
    smart_approved: bool = False
    smart_denied: bool = False
    pre_approved: tuple[dict[str, str], ...] = ()
    analysis: CommandAnalysis | None = None
    write_check: WriteCheckResult | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"approved": self.approved, "action": self.action.value, "reason": self.reason, "message": self.message, "risk_level": self.risk_level.value, "source": self.source}
        if self.pattern_key:
            out["pattern_key"] = self.pattern_key
        if self.pattern_keys:
            out["pattern_keys"] = list(self.pattern_keys)
        for flag in ("hardline", "smart_approved", "smart_denied"):
            if getattr(self, flag):
                out[flag] = True
        if self.pre_approved:
            out["pre_approved"], out["approval_note"] = [dict(e) for e in self.pre_approved], preapproval_note(self.pre_approved)
        return out


def _deny(reason: str, msg: str, *, risk: RiskLevel, keys: tuple[str, ...] = (), source: str, hardline: bool = False, smart_denied: bool = False, analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> GateResult:
    return GateResult(False, ApprovalAction.DENY, reason, msg, risk, keys[0] if keys else None, keys, source, hardline, False, smart_denied, (), analysis, write_check)


def _allow(action: ApprovalAction, reason: str, *, risk: RiskLevel = RiskLevel.LOW, keys: tuple[str, ...] = (), source: str = "safe", smart_approved: bool = False, pre: tuple[dict[str, str], ...] = (), analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> GateResult:
    return GateResult(True, action, reason, None, risk, keys[0] if keys else None, keys, source, False, smart_approved, False, pre, analysis, write_check)


class ApprovalGate:
    """Thread-safe, per-instance approval engine for commands, writes, code, and tool calls."""

    def __init__(
        self, config: ApprovalConfig | None = None, *, handler: ApprovalHandler | ApprovalCallable | None = None,
        smart_evaluator: SmartApprovalEvaluator | Any | None = None, event_callback: EventCallback | None = None,
        extra_secrets_to_redact: Iterable[str] = (), redactor: SecretRedactor | None = None,
        enforce_hardline: bool = True, denial_breaker_threshold: int = 3, smart_deny_allows_override: bool = False,
        home_dirs: Iterable[str | Path] = (), handler_timeout: float | None = None,
    ) -> None:
        self._config, self._handler = config or ApprovalConfig(), handler
        self._smart_evaluator: SmartApprovalEvaluator | None = smart_evaluator if smart_evaluator is None or isinstance(smart_evaluator, SmartApprovalEvaluator) else SmartApprovalEvaluator(smart_evaluator)
        self._event_callback = event_callback
        self._extra_secrets = tuple(s for s in extra_secrets_to_redact if isinstance(s, str))
        self._redactor = redactor if redactor is not None else SecretRedactor(extra_secrets=self._extra_secrets)
        self._enforce_hardline, self._denial_breaker_threshold, self._smart_deny_allows_override = bool(enforce_hardline), int(denial_breaker_threshold), bool(smart_deny_allows_override)
        self._home_dirs, self._handler_timeout = tuple(str(h) for h in home_dirs if str(h)), handler_timeout
        self._lock = threading.RLock()
        self._session_allowed_keys: dict[str, set[str]] = {}
        self._session_allowed_patterns: dict[str, list[str]] = {}
        self._session_write_allowed_patterns: dict[str, list[str]] = {}
        self._session_denied_keys: dict[str, set[str]] = {}
        self._session_denied_patterns: dict[str, list[str]] = {}
        self._session_yolo: set[str] = set()
        self._denial_tally: dict[str, int] = {}

    @property
    def config(self) -> ApprovalConfig:
        with self._lock:
            return self._config

    @property
    def handler(self) -> ApprovalHandler | ApprovalCallable | None:
        with self._lock:
            return self._handler

    @property
    def smart_evaluator(self) -> SmartApprovalEvaluator | None:
        with self._lock:
            return self._smart_evaluator

    def reconfigure(
        self,
        *,
        config: ApprovalConfig | None = None,
        workspace_roots: Sequence[str | Path] | None = None,
        handler: ApprovalHandler | ApprovalCallable | None = _UNSET,
        smart_evaluator: SmartApprovalEvaluator | Any | None = _UNSET,
        redactor: SecretRedactor | None = None,
        event_callback: EventCallback | None = _UNSET,
        clear_session_grants: bool = False,
    ) -> ApprovalConfig:
        """Atomically hot-reconfigure policy, roots, handler, smart evaluator, and redactor."""
        if config is not None and not isinstance(config, ApprovalConfig):
            raise TypeError(f"config must be ApprovalConfig or None, got {type(config).__name__}")
        if redactor is not None and not isinstance(redactor, SecretRedactor):
            raise TypeError(f"redactor must be SecretRedactor or None, got {type(redactor).__name__}")
        new_smart: SmartApprovalEvaluator | None | Any = _UNSET
        if smart_evaluator is not _UNSET:
            new_smart = (
                smart_evaluator
                if smart_evaluator is None or isinstance(smart_evaluator, SmartApprovalEvaluator)
                else SmartApprovalEvaluator(smart_evaluator)
            )
        roots_tuple = tuple(str(r) for r in workspace_roots if str(r)) if workspace_roots is not None else None

        with self._lock:
            old_mode = self._config.mode
            old_smart = self._smart_evaluator
            next_cfg = config if config is not None else self._config
            if roots_tuple is not None:
                next_cfg = replace(next_cfg, workspace_roots=roots_tuple)
            self._config = next_cfg
            if handler is not _UNSET:
                self._handler = handler
            if new_smart is not _UNSET:
                self._smart_evaluator = new_smart
            if redactor is not None:
                self._redactor = redactor
            if event_callback is not _UNSET:
                self._event_callback = event_callback
            if clear_session_grants:
                for d in (
                    self._session_allowed_keys,
                    self._session_allowed_patterns,
                    self._session_write_allowed_patterns,
                    self._session_denied_keys,
                    self._session_denied_patterns,
                    self._denial_tally,
                ):
                    d.clear()
                self._session_yolo.clear()
            elif self._config.mode != old_mode or self._smart_evaluator is not old_smart:
                self._denial_tally.clear()
            return self._config

    def allow_session(self, pattern_key: str, *, session_id: str = "") -> None:
        if pattern_key and pattern_key != SCAN_INCOMPLETE_DESCRIPTION:
            with self._lock:
                self._session_allowed_keys.setdefault(session_id, set()).add(pattern_key)
                if (d := self._session_denied_keys.get(session_id)) is not None:
                    d.discard(pattern_key)

    def _add_pat(self, store: dict[str, list[str]], pattern: str, session_id: str, *, block_scan: bool = False) -> str:
        c = (pattern or "").strip()
        if not c or (block_scan and c == SCAN_INCOMPLETE_DESCRIPTION):
            return ""
        with self._lock:
            if c not in (pats := store.setdefault(session_id, [])):
                pats.append(c)
        return c

    def allow_pattern(self, pattern: str, *, session_id: str = "") -> None: self._add_pat(self._session_allowed_patterns, pattern, session_id, block_scan=True)
    def allow_write_pattern(self, pattern: str, *, session_id: str = "") -> None: self._add_pat(self._session_write_allowed_patterns, pattern, session_id)

    def deny_pattern(self, pattern: str, *, session_id: str = "") -> None:
        if (c := self._add_pat(self._session_denied_patterns, pattern, session_id)):
            with self._lock:
                self._session_denied_keys.setdefault(session_id, set()).add(c)
                if (a := self._session_allowed_keys.get(session_id)) is not None:
                    a.discard(c)

    def is_session_allowed(self, pattern_key: str, *, session_id: str = "") -> bool:
        with self._lock:
            return bool(pattern_key and pattern_key != SCAN_INCOMPLETE_DESCRIPTION and pattern_key in self._session_allowed_keys.get(session_id, ()))

    def enable_yolo(self, *, session_id: str = "") -> None:
        with self._lock:
            self._session_yolo.add(session_id)

    def disable_yolo(self, *, session_id: str = "") -> None:
        with self._lock:
            self._session_yolo.discard(session_id)

    def is_yolo_enabled(self, *, session_id: str = "") -> bool:
        with self._lock:
            return session_id in self._session_yolo

    def clear_session(self, session_id: str = "") -> None:
        with self._lock:
            for d in (self._session_allowed_keys, self._session_allowed_patterns, self._session_write_allowed_patterns, self._session_denied_keys, self._session_denied_patterns, self._denial_tally):
                d.pop(session_id, None)
            self._session_yolo.discard(session_id)

    def reset(self) -> None:
        with self._lock:
            for d in (self._session_allowed_keys, self._session_allowed_patterns, self._session_write_allowed_patterns, self._session_denied_keys, self._session_denied_patterns, self._denial_tally):
                d.clear()
            self._session_yolo.clear()

    def clone(self) -> ApprovalGate:
        with self._lock:
            return ApprovalGate(self._config, handler=self._handler, smart_evaluator=self._smart_evaluator, event_callback=self._event_callback, extra_secrets_to_redact=self._extra_secrets, redactor=self._redactor, enforce_hardline=self._enforce_hardline, denial_breaker_threshold=self._denial_breaker_threshold, smart_deny_allows_override=self._smart_deny_allows_override, home_dirs=self._home_dirs, handler_timeout=self._handler_timeout)

    def _redact(self, text: str) -> str:
        with self._lock:
            redactor = self._redactor
        return redactor.redact(text, force=True, redact_url_credentials=True) if text else text

    def _redact_obj(self, obj: Mapping[str, Any] | None) -> dict[str, Any]:
        with self._lock:
            redactor = self._redactor
        out = redactor.redact_structured(dict(obj), force=True, redact_url_credentials=True) if obj else {}
        return dict(out) if isinstance(out, Mapping) else {}

    def _record_denial(self, session_id: str) -> int:
        with self._lock:
            c = self._denial_tally.pop(session_id, 0) + 1
            self._denial_tally[session_id] = c
            while len(self._denial_tally) > _DENIAL_TALLY_MAX:
                self._denial_tally.pop(next(iter(self._denial_tally)))
            return c

    def _emit_event(self, req: ApprovalRequest) -> None:
        with self._lock:
            cb = self._event_callback
        if cb is not None:
            try:
                cb(StreamEvent(type=EventType.APPROVAL_REQUIRED, session_id=req.session_id, tool_name=req.tool_name, tool_call_id=req.tool_call_id, data={"action": req.action, "target": self._redact(req.target), "reason": self._redact(req.reason), "risk_level": req.risk_level.value, "pattern_key": req.pattern_key, "details": self._redact_obj(req.details)}))
            except Exception:
                logger.debug("Approval event callback raised; continuing fail-safe", exc_info=True)

    def _call_handler(self, h: ApprovalHandler | ApprovalCallable, req: ApprovalRequest) -> Any:
        if hasattr(h, "approve") and callable(h.approve):
            return h.approve(req)
        if callable(h):
            return h(req)
        raise TypeError(f"ApprovalHandler must expose .approve(request) or be callable, got {type(h).__name__}")

    def _apply_decision(self, dec: Any, *, keys: tuple[str, ...], desc: str, risk: RiskLevel, session_id: str, one_shot: bool, analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> GateResult:
        if not isinstance(dec, ApprovalDecision):
            return _deny("ApprovalHandler returned an unrecognized decision type (fail-closed).", f"BLOCKED: invalid approval decision for '{desc}'.", risk=risk, keys=keys, source="error", analysis=analysis, write_check=write_check)
        if not dec.approved or dec.action not in _CONSENT:
            tail = f' Reason: "{dec.reason}".' if dec.reason else ""
            return _deny(dec.reason or f"Denied by approval handler ({desc}).", f"BLOCKED: Operation denied ({desc}).{tail} Do NOT retry.", risk=risk, keys=keys, source="handler", analysis=analysis, write_check=write_check)
        with self._lock:
            self._denial_tally.pop(session_id, None)
        if not one_shot:
            if dec.action is ApprovalAction.ALLOW_SESSION or (dec.action is ApprovalAction.ALLOW_PATTERN and not dec.pattern):
                for k in keys:
                    self.allow_session(k, session_id=session_id)
            elif dec.action is ApprovalAction.ALLOW_PATTERN and dec.pattern:
                if dec.pattern in keys:
                    self.allow_session(dec.pattern, session_id=session_id)
                elif write_check is not None:
                    self.allow_write_pattern(dec.pattern, session_id=session_id)
                else:
                    self.allow_pattern(dec.pattern, session_id=session_id)
        return _allow(dec.action, dec.reason or f"Approved by handler ({dec.action.value}).", risk=risk, keys=keys, source="handler", analysis=analysis, write_check=write_check)

    def _smart_outcome(self, outcome: SmartOutcome, *, desc: str, risk: RiskLevel, keys: tuple[str, ...], session_id: str, handler_present: bool, analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> tuple[GateResult | None, bool]:
        if outcome is SmartOutcome.APPROVE:
            with self._lock:
                self._denial_tally.pop(session_id, None)
            return _allow(ApprovalAction.ALLOW_ONCE, f"Approved by smart guardian ({desc}).", risk=risk, keys=keys, source="smart", smart_approved=True, analysis=analysis, write_check=write_check), False
        if outcome is SmartOutcome.DENY:
            cnt = self._record_denial(session_id)
            if not self._smart_deny_allows_override or not handler_present:
                brk = f" CIRCUIT BREAKER: {cnt} consecutive operations were blocked by the security reviewer. STOP retrying." if 0 < self._denial_breaker_threshold <= cnt else ""
                return _deny(f"Denied by smart guardian ({desc}).", f"BLOCKED by smart approval: {desc}. Do NOT retry.{brk}", risk=risk, keys=keys, source="smart", smart_denied=True, analysis=analysis, write_check=write_check), True
            return None, True
        return None, False

    def _build_req(self, tool_name: str, action: str, target: str, reason: str, risk: RiskLevel, key: str | None, session_id: str, tool_call_id: str, one_shot: bool, smart_denied: bool, extra_details: Mapping[str, Any] | None = None) -> ApprovalRequest:
        det = dict(extra_details) if extra_details else {}
        det.setdefault("allow_session", not one_shot)
        det.setdefault("allow_pattern", not one_shot)
        if smart_denied:
            det["smart_denied"] = True
        return ApprovalRequest(tool_name, action, self._redact(target), self._redact(reason), risk, key, session_id, tool_call_id, self._redact_obj(det))

    def _finish_sync(self, *, smart_ok: bool, smart_target: str, tool_name: str, action: str, target: str, reason: str, risk: RiskLevel, keys: tuple[str, ...], session_id: str, tool_call_id: str, one_shot: bool, details: Mapping[str, Any] | None = None, analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> GateResult:
        with self._lock:
            mode, smart_eval, h = self._config.mode, self._smart_evaluator, self._handler
        smart_denied = False
        if smart_ok and mode == "smart" and smart_eval is not None:
            res, smart_denied = self._smart_outcome(smart_eval.evaluate(smart_target, self._redact(reason), action=action).outcome, desc=reason, risk=risk, keys=keys, session_id=session_id, handler_present=h is not None, analysis=analysis, write_check=write_check)
            if res is not None:
                return res
            one_shot = one_shot or smart_denied
        req = self._build_req(tool_name, action, target, reason, risk, keys[0] if keys else None, session_id, tool_call_id, one_shot, smart_denied, details)
        if h is None:
            return _deny(f"Approval required ({req.reason}) but no ApprovalHandler is configured.", f"BLOCKED: approval required ({req.reason}), no ApprovalHandler configured (fail-closed).", risk=risk, keys=keys, source="no_handler", analysis=analysis, write_check=write_check)
        self._emit_event(req)
        try:
            dec = resolve_maybe_awaitable(self._call_handler(h, req), timeout=self._handler_timeout)
        except Exception as exc:
            logger.warning("ApprovalHandler raised (%s: %s); failing closed", type(exc).__name__, exc)
            return _deny(f"ApprovalHandler error: {type(exc).__name__}: {exc}", f"BLOCKED: approval handler failed ({type(exc).__name__}: {exc}).", risk=risk, keys=keys, source="error", analysis=analysis, write_check=write_check)
        return self._apply_decision(dec, keys=keys, desc=req.reason, risk=risk, session_id=session_id, one_shot=one_shot, analysis=analysis, write_check=write_check)

    async def _finish_async(self, *, smart_ok: bool, smart_target: str, tool_name: str, action: str, target: str, reason: str, risk: RiskLevel, keys: tuple[str, ...], session_id: str, tool_call_id: str, one_shot: bool, details: Mapping[str, Any] | None = None, analysis: CommandAnalysis | None = None, write_check: WriteCheckResult | None = None) -> GateResult:
        with self._lock:
            mode, smart_eval, h = self._config.mode, self._smart_evaluator, self._handler
        smart_denied = False
        if smart_ok and mode == "smart" and smart_eval is not None:
            v = await smart_eval.aevaluate(smart_target, self._redact(reason), action=action)
            res, smart_denied = self._smart_outcome(v.outcome, desc=reason, risk=risk, keys=keys, session_id=session_id, handler_present=h is not None, analysis=analysis, write_check=write_check)
            if res is not None:
                return res
            one_shot = one_shot or smart_denied
        req = self._build_req(tool_name, action, target, reason, risk, keys[0] if keys else None, session_id, tool_call_id, one_shot, smart_denied, details)
        if h is None:
            return _deny(f"Approval required ({req.reason}) but no ApprovalHandler is configured.", f"BLOCKED: approval required ({req.reason}), no ApprovalHandler configured (fail-closed).", risk=risk, keys=keys, source="no_handler", analysis=analysis, write_check=write_check)
        self._emit_event(req)
        try:
            coro = aresolve_maybe_awaitable(self._call_handler(h, req))
            dec = await asyncio.wait_for(coro, timeout=self._handler_timeout) if self._handler_timeout is not None else await coro
        except Exception as exc:
            logger.warning("ApprovalHandler raised (%s: %s); failing closed", type(exc).__name__, exc)
            return _deny(f"ApprovalHandler error: {type(exc).__name__}: {exc}", f"BLOCKED: approval handler failed ({type(exc).__name__}: {exc}).", risk=risk, keys=keys, source="error", analysis=analysis, write_check=write_check)
        return self._apply_decision(dec, keys=keys, desc=req.reason, risk=risk, session_id=session_id, one_shot=one_shot, analysis=analysis, write_check=write_check)

    def _prepare_command(self, command: str, *, env: Mapping[str, str] | None, session_id: str, is_sandboxed: bool, include_remote_writes: bool, sudo_password_configured: bool) -> tuple[GateResult | None, CommandAnalysis | None, tuple[str, ...], str, bool]:
        with self._lock:
            cfg = self._config
            s_dp, s_dk = tuple(self._session_denied_patterns.get(session_id, ())), set(self._session_denied_keys.get(session_id, ()))
            s_ap, s_ak = tuple(self._session_allowed_patterns.get(session_id, ())), set(self._session_allowed_keys.get(session_id, ()))
            yolo = session_id in self._session_yolo
        all_deny = (*cfg.deny_patterns, *s_dp)
        m_deny = match_deny_patterns(command, all_deny, home_dirs=self._home_dirs)
        if m_deny is None and env and all_deny:
            for rk, rv in env.items():
                ks, vs = str(rk).strip(), "" if rv is None else str(rv)
                if (m_deny := match_text_deny_patterns(ks, all_deny) or match_text_deny_patterns(vs, all_deny) or match_text_deny_patterns(f"{ks}={vs}", all_deny)) is not None:
                    break
        if m_deny is not None:
            return _deny(f"Matched deny rule '{m_deny}'", f"BLOCKED: matches deny rule '{m_deny}'.", risk=RiskLevel.CRITICAL, keys=(m_deny,), source="deny_pattern"), None, (), "", True

        analysis = analyze_command(command, env=env, home_dirs=self._home_dirs, include_remote_writes=include_remote_writes, sudo_password_configured=sudo_password_configured)
        if analysis.is_hardline and self._enforce_hardline and not is_sandboxed:
            d = analysis.hardline_description or "catastrophic command"
            return _deny(d, f"BLOCKED (hardline): {d}.", risk=RiskLevel.CRITICAL, keys=(d,), source="hardline", hardline=True, analysis=analysis), analysis, (), "", True

        findings = [(f.pattern_key, f.description, f.one_shot or f.manual_only) for f in analysis.findings if not f.is_hardline]
        if not findings:
            return _allow(ApprovalAction.ALLOW_ONCE, "Command passed security analysis.", analysis=analysis), analysis, (), "", False

        risk, all_keys = RiskLevel(analysis.risk_level), tuple(k for k, _, _ in findings)
        for k, d, _ in findings:
            if k in s_dk:
                return _deny(f"Pattern '{k}' denied for session.", f"BLOCKED: '{d}' denied for session.", risk=risk, keys=(k,), source="deny_pattern", analysis=analysis), analysis, (), "", True
        if cfg.mode == "auto" or yolo:
            if analysis.scan_incomplete and self._enforce_hardline and not is_sandboxed:
                return _deny(SCAN_INCOMPLETE_DESCRIPTION, "BLOCKED: command too large to scan.", risk=RiskLevel.HIGH, keys=(SCAN_INCOMPLETE_DESCRIPTION,), source="scan_incomplete", analysis=analysis), analysis, (), "", True
            return _allow(ApprovalAction.ALLOW_ONCE, f"Auto-approved ({'yolo' if yolo else 'auto'} mode).", risk=risk, keys=all_keys, source="auto", analysis=analysis), analysis, (), "", False
        if not analysis.scan_incomplete and not any(f.pattern_key.startswith(_ENV_PREFIXES) for f in analysis.findings):
            desc_all = "; ".join(d for _, d, _ in findings)
            if (r := match_allow_patterns(command, cfg.allow_patterns)) is not None:
                return _allow(ApprovalAction.ALLOW_PATTERN, f"Matched allow_patterns '{r}'.", risk=risk, keys=all_keys, source="allowlist", pre=({"description": desc_all, "scope": "allowlist", "rule": r},), analysis=analysis), analysis, (), "", False
            if (r := match_allow_patterns(command, s_ap)) is not None:
                return _allow(ApprovalAction.ALLOW_PATTERN, f"Matched session allow '{r}'.", risk=risk, keys=all_keys, source="session", pre=({"description": desc_all, "scope": "session_pattern", "rule": r},), analysis=analysis), analysis, (), "", False

        pending, pre = [], []
        for k, d, os_flag in findings:
            (pre.append({"description": d, "scope": "session"}) if (not os_flag and k != SCAN_INCOMPLETE_DESCRIPTION and (k in s_ak or k in s_ap)) else pending.append((k, d, os_flag)))
        if not pending:
            return _allow(ApprovalAction.ALLOW_SESSION, "Approved by prior session grant.", risk=risk, keys=all_keys, source="session", pre=tuple(pre), analysis=analysis), analysis, (), "", False
        p_keys, p_desc, one_shot = tuple(k for k, _, _ in pending), "; ".join(d for _, d, _ in pending), analysis.requires_one_shot or any(fl for _, _, fl in pending)
        if cfg.mode == "deny":
            return _deny(f"Blocked by mode 'deny' ({p_desc}).", f"BLOCKED: {p_desc} (mode 'deny').", risk=risk, keys=p_keys, source="deny_mode", analysis=analysis), analysis, p_keys, p_desc, one_shot
        return None, analysis, p_keys, p_desc, one_shot

    def _cmd_ctx(self, command: str, env: Mapping[str, str] | None, analysis: CommandAnalysis, keys: tuple[str, ...]) -> tuple[str, dict[str, Any]]:
        det: dict[str, Any] = {"pattern_keys": list(keys), "scan_incomplete": analysis.scan_incomplete}
        base = self._redact(command)
        if not env:
            return base, det
        raw_env = {str(k): "" if v is None else str(v) for k, v in env.items()}
        det["env"] = raw_env
        return f"{base}\n[env overrides: {', '.join(f'{k}={v}' for k, v in sorted(self._redact_obj(raw_env).items()))}]", det

    def check_command(self, command: str, *, env: Mapping[str, str] | None = None, session_id: str = "", tool_name: str = "terminal", tool_call_id: str = "", is_sandboxed: bool = False, include_remote_writes: bool = False, sudo_password_configured: bool = False) -> GateResult:
        term, analysis, keys, desc, one_shot = self._prepare_command(command, env=env, session_id=session_id, is_sandboxed=is_sandboxed, include_remote_writes=include_remote_writes, sudo_password_configured=sudo_password_configured)
        if term is not None:
            return term
        assert analysis is not None
        smart_target, det = self._cmd_ctx(command, env, analysis, keys)
        return self._finish_sync(smart_ok=not analysis.manual_only and not analysis.scan_incomplete, smart_target=smart_target, tool_name=tool_name, action="execute_command", target=command, reason=desc, risk=RiskLevel(analysis.risk_level), keys=keys, session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot, details=det, analysis=analysis)

    async def acheck_command(self, command: str, *, env: Mapping[str, str] | None = None, session_id: str = "", tool_name: str = "terminal", tool_call_id: str = "", is_sandboxed: bool = False, include_remote_writes: bool = False, sudo_password_configured: bool = False) -> GateResult:
        term, analysis, keys, desc, one_shot = self._prepare_command(command, env=env, session_id=session_id, is_sandboxed=is_sandboxed, include_remote_writes=include_remote_writes, sudo_password_configured=sudo_password_configured)
        if term is not None:
            return term
        assert analysis is not None
        smart_target, det = self._cmd_ctx(command, env, analysis, keys)
        return await self._finish_async(smart_ok=not analysis.manual_only and not analysis.scan_incomplete, smart_target=smart_target, tool_name=tool_name, action="execute_command", target=command, reason=desc, risk=RiskLevel(analysis.risk_level), keys=keys, session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot, details=det, analysis=analysis)

    def _prepare_write(self, path: str | Path, *, content: str | None, cwd: str | Path | None, session_id: str, verb: str, scan_content: bool, check_symlink_entry: bool) -> tuple[GateResult | None, WriteCheckResult]:
        with self._lock:
            cfg = self._config
            yolo, s_ak, s_wp = session_id in self._session_yolo, set(self._session_allowed_keys.get(session_id, ())), tuple(self._session_write_allowed_patterns.get(session_id, ()))
            s_dk, s_dp = set(self._session_denied_keys.get(session_id, ())), tuple(self._session_denied_patterns.get(session_id, ()))
        check = classify_file_write(path, config=cfg, cwd=cwd, home_dirs=self._home_dirs, content=content, scan_content=scan_content, verb=verb, check_symlink_entry=check_symlink_entry)
        if check.hard_denied and self._enforce_hardline:
            return _deny(check.reason, f"BLOCKED (hardline): {check.reason}", risk=check.risk_level, keys=(check.pattern_key,) if check.pattern_key else (), source="write_guard", hardline=True, write_check=check), check
        if (all_deny := (*cfg.deny_patterns, *s_dp)):
            for c in dict.fromkeys((str(path), check.resolved_path)):
                if (m := match_text_deny_patterns(c, all_deny)) is not None:
                    return _deny(f"Write path matched deny rule '{m}'.", f"BLOCKED: write target matches deny rule '{m}'.", risk=RiskLevel.CRITICAL, keys=(m,), source="deny_pattern", write_check=check), check
        if not cfg.check_file_writes:
            return _allow(ApprovalAction.ALLOW_ONCE, "File-write approval disabled.", source="disabled", write_check=check), check
        if check.is_safe:
            return _allow(ApprovalAction.ALLOW_ONCE, "File write is within allowed boundaries.", write_check=check), check
        key = check.pattern_key or "sensitive_write"
        if key in s_dk:
            return _deny(f"Write category '{key}' denied for session.", f"BLOCKED: {check.reason}.", risk=check.risk_level, keys=(key,), source="deny_pattern", write_check=check), check
        if cfg.mode == "auto" or yolo:
            return _allow(ApprovalAction.ALLOW_ONCE, f"Auto-approved file write ({'yolo' if yolo else 'auto'}).", risk=check.risk_level, keys=(key,), source="auto", write_check=check), check
        if check.category != "threat_content":
            if key in s_ak:
                return _allow(ApprovalAction.ALLOW_SESSION, "Approved by prior session write grant.", risk=check.risk_level, keys=(key,), source="session", pre=({"description": check.reason, "scope": "session"},), write_check=check), check
            if (r := match_write_allow_patterns(check.resolved_path, cfg.write_allow_patterns)) is not None:
                return _allow(ApprovalAction.ALLOW_PATTERN, f"Matched write_allow_patterns '{r}'.", risk=check.risk_level, keys=(key,), source="allowlist", pre=({"description": check.reason, "scope": "write_allowlist", "rule": r},), write_check=check), check
            if (r := match_write_allow_patterns(check.resolved_path, s_wp)) is not None:
                return _allow(ApprovalAction.ALLOW_PATTERN, f"Matched session write allow '{r}'.", risk=check.risk_level, keys=(key,), source="session", pre=({"description": check.reason, "scope": "session_pattern", "rule": r},), write_check=check), check
        if cfg.mode == "deny":
            return _deny(check.reason, f"BLOCKED: {check.reason} Approval mode is 'deny'.", risk=check.risk_level, keys=(key,), source="deny_mode", write_check=check), check
        return None, check

    def check_write(self, path: str | Path, *, content: str | None = None, cwd: str | Path | None = None, session_id: str = "", tool_name: str = "write_file", tool_call_id: str = "", verb: str = "Write", scan_content: bool = False, check_symlink_entry: bool = False) -> GateResult:
        term, check = self._prepare_write(path, content=content, cwd=cwd, session_id=session_id, verb=verb, scan_content=scan_content, check_symlink_entry=check_symlink_entry)
        return term if term is not None else self._finish_sync(smart_ok=check.category != "threat_content", smart_target=self._redact(str(path)), tool_name=tool_name, action="write_file", target=str(path), reason=check.reason, risk=check.risk_level, keys=(check.pattern_key or "sensitive_write",), session_id=session_id, tool_call_id=tool_call_id, one_shot=check.category == "threat_content", details={"resolved_path": check.resolved_path, "category": check.category}, write_check=check)

    async def acheck_write(self, path: str | Path, *, content: str | None = None, cwd: str | Path | None = None, session_id: str = "", tool_name: str = "write_file", tool_call_id: str = "", verb: str = "Write", scan_content: bool = False, check_symlink_entry: bool = False) -> GateResult:
        term, check = self._prepare_write(path, content=content, cwd=cwd, session_id=session_id, verb=verb, scan_content=scan_content, check_symlink_entry=check_symlink_entry)
        return term if term is not None else await self._finish_async(smart_ok=check.category != "threat_content", smart_target=self._redact(str(path)), tool_name=tool_name, action="write_file", target=str(path), reason=check.reason, risk=check.risk_level, keys=(check.pattern_key or "sensitive_write",), session_id=session_id, tool_call_id=tool_call_id, one_shot=check.category == "threat_content", details={"resolved_path": check.resolved_path, "category": check.category}, write_check=check)

    def _prepare_exec_code(self, code: str, *, session_id: str, is_sandboxed: bool) -> tuple[GateResult | None, str]:
        with self._lock:
            cfg = self._config
            s_dp, s_dk = tuple(self._session_denied_patterns.get(session_id, ())), set(self._session_denied_keys.get(session_id, ()))
        if (all_deny := (*cfg.deny_patterns, *s_dp)) and (m := match_text_deny_patterns(code, all_deny)) is not None:
            return _deny(f"execute_code matched deny rule '{m}'.", f"BLOCKED: execute_code matches deny rule '{m}'.", risk=RiskLevel.CRITICAL, keys=(m,), source="deny_pattern"), ""
        if "execute_code" in s_dk:
            return _deny("execute_code denied for session.", "BLOCKED: execute_code denied for session.", risk=RiskLevel.HIGH, keys=("execute_code",), source="deny_pattern"), ""
        return (_allow(ApprovalAction.ALLOW_ONCE, "Sandboxed execute_code backend."), "") if is_sandboxed else (None, f"execute_code:{hashlib.sha256(code.encode('utf-8', errors='replace')).hexdigest()[:16]}")

    def check_execute_code(self, code: str, *, session_id: str = "", tool_name: str = "execute_code", tool_call_id: str = "", is_sandboxed: bool = False, one_shot: bool = True) -> GateResult:
        term, key = self._prepare_exec_code(code, session_id=session_id, is_sandboxed=is_sandboxed)
        return term if term is not None else self.request_approval(tool_name, "execute_code", code, "execute_code script execution outside terminal guards.", risk_level=RiskLevel.HIGH, pattern_key=key, session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot)

    async def acheck_execute_code(self, code: str, *, session_id: str = "", tool_name: str = "execute_code", tool_call_id: str = "", is_sandboxed: bool = False, one_shot: bool = True) -> GateResult:
        term, key = self._prepare_exec_code(code, session_id=session_id, is_sandboxed=is_sandboxed)
        return term if term is not None else await self.arequest_approval(tool_name, "execute_code", code, "execute_code script execution outside terminal guards.", risk_level=RiskLevel.HIGH, pattern_key=key, session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot)

    def _prepare_generic(self, *, key: str, reason: str, risk: RiskLevel, session_id: str, one_shot: bool) -> GateResult | None:
        with self._lock:
            mode = self._config.mode
            yolo, dk, ak = session_id in self._session_yolo, set(self._session_denied_keys.get(session_id, ())), set(self._session_allowed_keys.get(session_id, ()))
        if key in dk:
            return _deny(f"Action '{key}' denied for session.", f"BLOCKED: {reason} (denied for session).", risk=risk, keys=(key,), source="deny_pattern")
        if mode == "auto" or yolo:
            return _allow(ApprovalAction.ALLOW_ONCE, f"Auto-approved ({'yolo' if yolo else 'auto'}).", risk=risk, keys=(key,), source="auto")
        if not one_shot and key in ak:
            return _allow(ApprovalAction.ALLOW_SESSION, "Approved by prior session grant.", risk=risk, keys=(key,), source="session", pre=({"description": reason, "scope": "session"},))
        if mode == "deny":
            return _deny(f"Blocked by mode 'deny' ({reason}).", f"BLOCKED: {reason} Approval mode is 'deny'.", risk=risk, keys=(key,), source="deny_mode")
        return None

    def request_approval(self, tool_name: str, action: str, target: str, reason: str, *, risk_level: RiskLevel = RiskLevel.HIGH, pattern_key: str | None = None, session_id: str = "", tool_call_id: str = "", details: Mapping[str, Any] | None = None, one_shot: bool = False) -> GateResult:
        key = pattern_key or f"{tool_name}:{action}"
        term = self._prepare_generic(key=key, reason=reason, risk=risk_level, session_id=session_id, one_shot=one_shot)
        return term if term is not None else self._finish_sync(smart_ok=not one_shot, smart_target=self._redact(target), tool_name=tool_name, action=action, target=target, reason=reason, risk=risk_level, keys=(key,), session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot, details=details)

    async def arequest_approval(self, tool_name: str, action: str, target: str, reason: str, *, risk_level: RiskLevel = RiskLevel.HIGH, pattern_key: str | None = None, session_id: str = "", tool_call_id: str = "", details: Mapping[str, Any] | None = None, one_shot: bool = False) -> GateResult:
        key = pattern_key or f"{tool_name}:{action}"
        term = self._prepare_generic(key=key, reason=reason, risk=risk_level, session_id=session_id, one_shot=one_shot)
        return term if term is not None else await self._finish_async(smart_ok=not one_shot, smart_target=self._redact(target), tool_name=tool_name, action=action, target=target, reason=reason, risk=risk_level, keys=(key,), session_id=session_id, tool_call_id=tool_call_id, one_shot=one_shot, details=details)


__all__ = ["ApprovalCallable", "ApprovalGate", "GateResult", "preapproval_note"]
