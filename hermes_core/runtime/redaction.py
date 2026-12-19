"""Enterprise secret redaction for tool output, logs, and egress boundaries.

Pure, dependency-free, thread-safe, and free of environment reads or global
mutable state. Short tokens (< 18 chars) mask to ``***``; longer tokens keep
6 head + 4 tail characters (or ``«redacted:...»`` when ``file_read=True``).
"""

from __future__ import annotations

import base64
import json
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, quote_plus, unquote_plus

from hermes_core._accel import NATIVE as _NATIVE

__all__ = [
    "REDACTION_UNAVAILABLE", "REDACT_WALK_DEPTH_MARKER", "REDACT_WALK_MAX_DEPTH",
    "SecretRedactor", "is_secret_field_name", "mask_secret",
    "redact_for_egress", "redact_structured", "redact_terminal_output", "redact_text",
]

REDACT_WALK_MAX_DEPTH = 320
REDACT_WALK_DEPTH_MARKER = "[redacted: nesting limit]"
REDACTION_UNAVAILABLE = "[redaction-unavailable]"

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\x80-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2064]")
_PREFIX_SUBSTRINGS = ("sk-ant-", "sk-", "AKIA", "ASIA", "AIza", "ghp_", "gho_", "ghs_", "github_pat_")
_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}|"
    r"AKIA[A-Z0-9]{16}|ASIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{30,}|"
    r"gh[pos]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}"
    r")(?![A-Za-z0-9_-])"
)
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN[A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z0-9 ]*PRIVATE KEY-----")
_JWT_RE = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_=-]{4,})?")
_AUTH_HEADER_RE = re.compile(r"((?:Proxy-)?Authorization\s*:\s*)(Bearer\s+|Basic\s+|Token\s+)?([^\s\"',;]+)", re.IGNORECASE)
_SECRET_HEADER_RE = re.compile(
    r"((?:x-api-key|x-goog-api-key|api-key|apikey|x-api-token|x-auth-token|x-access-token|set-cookie|cookie)\s*:\s*)([^\r\n;\"']+)",
    re.IGNORECASE,
)
_BEARER_RESIDUE_RE = re.compile(r"(?<![A-Za-z0-9_])Bearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{20,}=*)", re.IGNORECASE)
_BASIC_RESIDUE_RE = re.compile(r"(?<![A-Za-z0-9_])Basic\s+[A-Za-z0-9+/]{16,}={0,2}", re.IGNORECASE)
_URL_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>`]+")
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^/\s?#@\":]+:)([^@\s/\"']+)(@)")
_STRICT_URL_PARAM_RE = re.compile(r"([?#&;])([A-Za-z0-9_.~+%\-]+)=([^#&;\s\"'<>]+)")
_STRICT_URL_USERINFO_RE = re.compile(r"//[^/\s?#@\"]+@")
_CLI_FLAG_RE = re.compile(
    r"(?P<flag>(?:^|[\s;|&])-{1,2}(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey|"
    r"client[-_]?secret|access[-_]?key|auth[-_]?token|session[-_]?token|secret|bearer|credential)s?)"
    r"(?P<sep>\s*=|\s+)(?P<value>\"(?:\\.|[^\"\\]){1,512}\"|'(?:\\.|[^'\\]){1,512}'|[^\s;|&\"']+)",
    re.IGNORECASE,
)
_ENV_ASSIGN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_.\-]{1,127})\s*=\s*(['\"]?)([^\s&'\";]+)\2")
_YAML_ASSIGN_RE = re.compile(
    r"(^[ \t]*[A-Za-z_][A-Za-z0-9_.\-]{1,127})(:[ \t]*)(\"(?:\\[^\r\n]|[^\"\\\r\n])*\"|'(?:''|[^'\r\n])*'|[^\s&#]+)",
    re.MULTILINE,
)
_JSON_FIELD_RE = re.compile(r'("([A-Za-z0-9_.\-]{1,128})")\s*:\s*"((?:[^"\\\n]|\\.)+)"')
_REPR_FIELD_RE = re.compile(
    r"'(?P<key>[A-Za-z_][A-Za-z0-9_.\-]*)'(?P<sep>\s*:\s*)"
    r"(?:(?P<sp>[bB]?)'(?P<sv>(?:\\.|[^'\\])+)'|(?P<dp>[bB]?)\"(?P<dv>(?:\\.|[^\"\\])+)\")"
)
_REF_VAL_RE = re.compile(
    r"^(?:\$\{(?:env:)?[A-Za-z_$][\w$.]*\}|\$[A-Z_][A-Z0-9_]*|\$env:[A-Za-z_]\w*|\{[A-Za-z_][\w.]*\}|"
    r"%(?:\([A-Za-z_]\w*\))?s|%[A-Z_][A-Z0-9_]*%|(?:process\.env|import\.meta\.env)\.[A-Za-z_]\w*|"
    r"\{\{\s*\.?[A-Za-z_][\w.|\s'\[\]-]*\}\}|<[A-Za-z][\w.-]*>)[`)\]},;]*$"
)
_ENV_LOOKUP_RE = re.compile(r"^(?:os\.(?:getenv|environ)|process\.env|\$ENV\{)")
_LITERAL_VALS = frozenset({"true", "false", "yes", "no", "on", "off", "null", "none"})
_USERINFO_PLACEHOLDERS = frozenset({"password", "passwd", "pass", "pw", "pwd", "secret", "token"})
_SECRET_FIELDS = frozenset({
    "access_token", "refresh_token", "id_token", "auth_token", "session_token", "token",
    "api_key", "apikey", "client_secret", "secret", "password", "passwd", "private_key",
    "credential", "credentials", "authorization", "bearer", "secret_key", "signing_key",
    "master_key", "encryption_key", "aws_secret_access_key", "aws_session_token",
    "x-api-key", "x-goog-api-key", "x-auth-token", "x-access-token", "cookie", "set-cookie",
})
_SECRET_SUFFIXES = (
    "apikey", "api_key", "token", "secret", "password", "passwd", "credential", "credentials",
    "private_key", "secret_key", "signing_key", "master_key", "encryption_key", "access_key",
)
_NON_SECRET_TOKEN_PREFIXES = ("max_", "min_", "num_", "total_", "input_", "output_", "prompt_", "completion_", "cache_", "cached_", "reasoning_")
_SENSITIVE_QUERY_PARAMS = frozenset({
    "access_token", "refresh_token", "id_token", "token", "api_key", "apikey",
    "client_secret", "password", "auth", "jwt", "session", "secret", "key", "sig", "signature",
})
_ENV_DUMP_CMDS = frozenset({"env", "printenv", "set", "export", "declare"})
_ENV_BASENAMES = frozenset({
    ".env", ".env.local", ".env.development", ".env.production", ".env.staging", ".env.test",
    ".netrc", "_netrc", ".pgpass", ".my.cnf", ".npmrc", ".pypirc", ".git-credentials",
})
_FILE_READ_CMDS = frozenset({"cat", "head", "tail", "type", "bat", "less", "more", "nl", "grep", "awk", "sed"})


def mask_secret(
    value: str, *, head: int = 4, tail: int = 4, floor: int = 12, placeholder: str = "***", empty: str = "",
) -> str:
    """Mask a secret for display: ``sk-p...7890``; short values -> ``placeholder``."""
    cleaned = _CTRL_RE.sub("", value) if value else value
    if not cleaned:
        return empty
    return placeholder if len(cleaned) < floor else f"{cleaned[:head]}...{cleaned[-tail:]}"


def _mask_token(token: str) -> str:
    return "***" if not token else mask_secret(token, head=6, tail=4, floor=18)


def _mask_nonreusable(token: str) -> str:
    label = next((sub for sub in _PREFIX_SUBSTRINGS if token.startswith(sub)), "") if token else ""
    return f"«redacted:{label}…»" if label else "«redacted-secret»"


def _is_secret_field_name_py(key: object) -> bool:
    if not isinstance(key, str):
        return False
    folded = key.casefold().strip()
    norm = folded.replace("-", "_").replace(".", "_")
    if folded in _SECRET_FIELDS or norm in _SECRET_FIELDS:
        return True
    if norm.endswith("tokens") and norm.startswith(_NON_SECRET_TOKEN_PREFIXES):
        return False
    return norm.endswith(_SECRET_SUFFIXES)


def is_secret_field_name(key: object) -> bool:
    """Return ``True`` when a mapping field named ``key`` holds a credential."""
    if not isinstance(key, str):
        return False
    if _NATIVE is not None:
        return bool(_NATIVE.is_secret_field_name_fast(key))
    return _is_secret_field_name_py(key)


def _is_ref(value: str) -> bool:
    cleaned = value.strip().strip("\"'")
    return bool(cleaned and _REF_VAL_RE.fullmatch(cleaned))


def _skip_val(value: str) -> bool:
    return (
        not value or value == "***" or value.startswith("«redacted")
        or bool(_ENV_LOOKUP_RE.match(value)) or _is_ref(value) or value.lower() in _LITERAL_VALS
    )


def _in_spans(m: re.Match[str], spans: Sequence[tuple[int, int]]) -> bool:
    s, e = m.start(), m.end()
    return any(us <= s and e <= ue for us, ue in spans)


def _redact_extra_secrets(text: str, extra_secrets: Sequence[str], mask: Callable[[str], str]) -> str:
    for secret in sorted({s for s in extra_secrets if isinstance(s, str) and len(s) >= 6}, key=len, reverse=True):
        repl = mask(secret)
        b64 = base64.b64encode(secret.encode("utf-8")).decode("ascii")
        seen: set[str] = set()
        for variant in (secret, b64, b64.rstrip("="), quote(secret, safe=""), quote_plus(secret)):
            if len(variant) >= 6 and variant not in seen:
                seen.add(variant)
                if variant in text:
                    text = text.replace(variant, repl)
    return text


def _redact_assignments(text: str, mask: Callable[[str], str]) -> str:
    if ":" in text and '"' in text:
        text = _JSON_FIELD_RE.sub(
            lambda m: m.group(0) if (not is_secret_field_name(m.group(2)) or "://" in m.group(3) or _skip_val(m.group(3))) else f'{m.group(1)}: "{json.dumps(mask(m.group(3)), ensure_ascii=False)[1:-1]}"',
            text,
        )
    if ":" in text and "'" in text:
        def _repr_sub(m: re.Match[str]) -> str:
            key = m.group("key")
            sv = m.group("sv")
            prefix, q, val = (m.group("sp") or "", "'", sv) if sv is not None else (m.group("dp") or "", '"', m.group("dv"))
            if not is_secret_field_name(key) or "://" in val or _skip_val(val):
                return m.group(0)
            return f"'{key}'{m.group('sep')}{prefix}{q}***{q}"

        text = _REPR_FIELD_RE.sub(_repr_sub, text)

    if "=" in text or ":" in text:
        out_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            spans = [(u.start(), u.end()) for u in _URL_SPAN_RE.finditer(line)] if "://" in line else []
            if "=" in line:
                def _env_sub(m: re.Match[str], s: list[tuple[int, int]] = spans) -> str:
                    key, q, val = m.group(1), m.group(2), m.group(3)
                    if (s and _in_spans(m, s)) or not is_secret_field_name(key) or "://" in val or _skip_val(val):
                        return m.group(0)
                    return f"{key}={q}{mask(val)}{q}"

                line = _ENV_ASSIGN_RE.sub(_env_sub, line)
                if "://" in line:
                    spans = [(u.start(), u.end()) for u in _URL_SPAN_RE.finditer(line)]
            if ":" in line:
                def _yaml_sub(m: re.Match[str], s: list[tuple[int, int]] = spans) -> str:
                    key = m.group(1).strip()
                    if (s and _in_spans(m, s)) or key.casefold() in ("authorization", "proxy-authorization") or not is_secret_field_name(key):
                        return m.group(0)
                    raw = m.group(3)
                    q = raw[0] if len(raw) >= 2 and raw[0] in "\"'" and raw[-1] == raw[0] else ""
                    inner = raw[1:-1] if q else raw
                    return m.group(0) if ("://" in inner or _skip_val(inner)) else f"{m.group(1)}{m.group(2)}{q}{mask(inner)}{q}"

                line = _YAML_ASSIGN_RE.sub(_yaml_sub, line)
            out_lines.append(line)
        text = "".join(out_lines)
    return text


def _is_sensitive_url_param(name: str) -> bool:
    decoded = name
    for _ in range(3):
        nxt = unquote_plus(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    folded = decoded.casefold().replace("-", "_")
    return folded in _SENSITIVE_QUERY_PARAMS or is_secret_field_name(folded)


def _redact_cli_flags(text: str, mask: Callable[[str], str]) -> str:
    def _sub(m: re.Match[str]) -> str:
        val = m.group("value").strip("'\"")
        if _skip_val(val) or val.isdigit():
            return m.group(0)
        return f"{m.group('flag')}{m.group('sep')}{mask(val)}"

    return _CLI_FLAG_RE.sub(_sub, text)


def _redact_text_py(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    extra_patterns: Sequence[re.Pattern[str]] = (),
    code_file: bool = False,
    file_read: bool = False,
    secret_file: bool = False,
    redact_url_credentials: bool = False,
    keep_phone_numbers: bool = True,
) -> str:
    del keep_phone_numbers
    if not text:
        return text
    if not isinstance(text, str):
        text = str(text)

    mask = _mask_nonreusable if file_read else _mask_token
    if extra_secrets:
        text = _redact_extra_secrets(text, extra_secrets, mask)
    if "-----BEGIN" in text and "PRIVATE KEY-----" in text:
        text = _PRIVATE_KEY_RE.sub("[REDACTED PRIVATE KEY]", text)
    if any(sub in text for sub in _PREFIX_SUBSTRINGS):
        text = _PREFIX_RE.sub(lambda m: mask(m.group(1)), text)
    for pattern in extra_patterns:
        text = pattern.sub(lambda m: mask(m.group(0)), text)
    if "authorization" in text.lower():
        text = _AUTH_HEADER_RE.sub(
            lambda m: m.group(0) if _skip_val(m.group(3)) else f"{m.group(1)}{m.group(2) or ''}{_mask_token(m.group(3))}",
            text,
        )
    if not (code_file and not secret_file):
        text = _redact_assignments(text, mask)
    if "-" in text:
        text = _redact_cli_flags(text, mask)
    if ":" in text:
        text = _SECRET_HEADER_RE.sub(lambda m: m.group(0) if _skip_val(m.group(2).strip()) else f"{m.group(1)}***", text)
    if "://" in text:
        text = _URL_USERINFO_RE.sub(
            lambda m: m.group(0) if (m.group(2).casefold() in _USERINFO_PLACEHOLDERS or _is_ref(m.group(2))) else f"{m.group(1)}***{m.group(3)}",
            text,
        )
    if redact_url_credentials:
        text = _STRICT_URL_PARAM_RE.sub(
            lambda m: f"{m.group(1)}{m.group(2)}=***" if _is_sensitive_url_param(m.group(2)) else m.group(0),
            text,
        )
        text = _STRICT_URL_USERINFO_RE.sub("//***:***@", text)
    if "eyJ" in text:
        text = _JWT_RE.sub(lambda m: _mask_token(m.group(0)), text)
    return text


def redact_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    extra_patterns: Sequence[re.Pattern[str]] = (),
    code_file: bool = False,
    file_read: bool = False,
    secret_file: bool = False,
    redact_url_credentials: bool = False,
    keep_phone_numbers: bool = True,
) -> str:
    """Redact credentials, private keys, tokens, and caller-supplied ``extra_secrets``."""
    del keep_phone_numbers
    if not text:
        return text
    if not isinstance(text, str):
        text = str(text)
    if _NATIVE is not None and not extra_patterns:
        secrets_list = (
            extra_secrets
            if isinstance(extra_secrets, list)
            else [s for s in extra_secrets if isinstance(s, str)]
        )
        updated = _NATIVE.redact_text_fast(
            text,
            secrets_list,
            bool(code_file),
            bool(file_read),
            bool(secret_file),
            bool(redact_url_credentials),
        )
        return text if updated is None else updated
    return _redact_text_py(
        text,
        extra_secrets=extra_secrets,
        extra_patterns=extra_patterns,
        code_file=code_file,
        file_read=file_read,
        secret_file=secret_file,
        redact_url_credentials=redact_url_credentials,
    )


def redact_structured(
    obj: Any, *, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[re.Pattern[str]] = (),
    max_depth: int = REDACT_WALK_MAX_DEPTH, **kwargs: Any,
) -> Any:
    """Recursively redact strings and secret-named mapping values with a depth bound."""

    def _walk(value: Any, depth: int) -> Any:
        if depth > max_depth:
            return REDACT_WALK_DEPTH_MARKER
        if isinstance(value, str):
            return redact_text(value, extra_secrets=extra_secrets, extra_patterns=extra_patterns, **kwargs)
        if isinstance(value, Mapping):
            return {
                k: (_mask_token(v) if is_secret_field_name(k) and isinstance(v, str) and v and not _is_ref(v) else _walk(v, depth + 1))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [_walk(item, depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(_walk(item, depth + 1) for item in value)
        return value

    return _walk(obj, 0)


def redact_terminal_output(
    output: str, command: str | None = None, *, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[re.Pattern[str]] = (),
) -> str:
    """Redact terminal output while preserving source snippets unless dumping env/secret files."""
    if not output:
        return output
    is_env, is_secret = False, False
    for seg in re.split(r"[|;&\n]+", command or ""):
        seg = seg.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        cmd = tokens[0].rsplit("/", 1)[-1].lower()
        is_env = is_env or cmd in _ENV_DUMP_CMDS
        if cmd in _FILE_READ_CMDS:
            for arg in tokens[1:]:
                if not arg.startswith("-") and arg.strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower() in _ENV_BASENAMES:
                    is_secret = True
    return redact_text(output, extra_secrets=extra_secrets, extra_patterns=extra_patterns, code_file=not (is_env or is_secret), secret_file=is_secret)


def _redact_for_egress_py(
    text: str, *, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[re.Pattern[str]] = (), urls: bool = False,
) -> str:
    try:
        scrubbed = _redact_text_py(str(text or ""), extra_secrets=extra_secrets, extra_patterns=extra_patterns, redact_url_credentials=urls)
        low = scrubbed.lower()
        if "bearer " in low:
            scrubbed = _BEARER_RESIDUE_RE.sub("Bearer [redacted]", scrubbed)
        if "basic " in low:
            scrubbed = _BASIC_RESIDUE_RE.sub("Basic [redacted]", scrubbed)
        return scrubbed
    except Exception:
        return REDACTION_UNAVAILABLE


def redact_for_egress(
    text: str, *, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[re.Pattern[str]] = (), urls: bool = False,
) -> str:
    """Fail-closed egress scrubber for logs, summaries, and remote boundaries."""
    if _NATIVE is not None and not extra_patterns:
        try:
            raw_text = str(text or "")
            secrets_list = (
                extra_secrets
                if isinstance(extra_secrets, list)
                else [s for s in extra_secrets if isinstance(s, str)]
            )
            updated = _NATIVE.redact_for_egress_fast(raw_text, secrets_list, bool(urls))
            return raw_text if updated is None else updated
        except Exception:
            return REDACTION_UNAVAILABLE
    return _redact_for_egress_py(text, extra_secrets=extra_secrets, extra_patterns=extra_patterns, urls=urls)


class SecretRedactor:
    """Per-instance redactor configured from ``AgentConfig`` (zero global state)."""

    def __init__(
        self, *, enabled: bool = True, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[str | re.Pattern[str]] = (),
    ) -> None:
        self.enabled = bool(enabled)
        self._extra_secrets: tuple[str, ...] = tuple(s for s in extra_secrets if isinstance(s, str) and s)
        self._extra_secrets_list: list[str] = list(self._extra_secrets)
        self._extra_patterns: tuple[re.Pattern[str], ...] = tuple(
            p if isinstance(p, re.Pattern) else re.compile(p) for p in extra_patterns
        )

    def redact(
        self, text: str, *, force: bool = False, code_file: bool = False,
        file_read: bool = False, secret_file: bool = False, redact_url_credentials: bool = False,
    ) -> str:
        if not text or not (self.enabled or force):
            return text
        return redact_text(
            text, extra_secrets=self._extra_secrets_list, extra_patterns=self._extra_patterns,
            code_file=code_file, file_read=file_read, secret_file=secret_file, redact_url_credentials=redact_url_credentials,
        )

    def redact_terminal(self, output: str, command: str | None = None, *, force: bool = False) -> str:
        if not output or not (self.enabled or force):
            return output
        return redact_terminal_output(output, command=command, extra_secrets=self._extra_secrets, extra_patterns=self._extra_patterns)

    def redact_structured(self, obj: Any, *, force: bool = False, **kwargs: Any) -> Any:
        if not (self.enabled or force):
            return obj
        return redact_structured(obj, extra_secrets=self._extra_secrets, extra_patterns=self._extra_patterns, **kwargs)

    def redact_egress(self, text: str, *, urls: bool = False) -> str:
        return redact_for_egress(text, extra_secrets=self._extra_secrets, extra_patterns=self._extra_patterns, urls=urls)
