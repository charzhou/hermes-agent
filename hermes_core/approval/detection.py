"""Lightweight enterprise command detection, env-override inspection, allow/deny matching, and threat scanning."""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from hermes_core._accel import NATIVE as _NATIVE

_RE_FLAGS = re.IGNORECASE | re.DOTALL
SCAN_INCOMPLETE_DESCRIPTION = "command too complex to scan fully; review before running"
_MAX_SCAN_CHARS = 65_536

_SYS_DIRS = r"(?:/home|/root|/etc|/usr|/var|/bin|/sbin|/boot|/lib|/system|/users|/library|/applications|/private|/volumes)"
_RM_REC = r"(?:^|[;&|\n(]\s*)rm\b[^\n;|&]*(?:-[^\s]*[rR][^\s]*|--recursive)\b[^\n;|&]*\s+"
HARDLINE_PATTERNS: tuple[tuple[str, str], ...] = (
    (_RM_REC + r"/(?:\s*\*?)?(?=\s|$|[;&|)])", "recursive delete of root filesystem"),
    (_RM_REC + _SYS_DIRS + r"/?\*?(?=\s|$|[;&|)])", "recursive delete of system directory"),
    (_RM_REC + r"(?:~|\$HOME|\$\{HOME\})/?\*?(?=\s|$|[;&|)])", "recursive delete of home directory"),
    (r"(?:^|[;&|\n(]\s*)mkfs(?:\.\w+)?\b", "format filesystem (mkfs)"),
    (r"(?:^|[;&|\n(]\s*)dd\b[^\n;|&]*\bof=/dev/(?:sd|hd|nvme|vd|xvd|mmcblk|disk|rdisk)", "raw disk write (dd)"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "fork bomb"),
    (r"(?:^|[;&|\n(]\s*)chmod\b[^\n;|&]*(?:-[^\s]*R[^\s]*|--recursive)[^\n;|&]*\s+(?:777|666)\s+/(?:\s|$|[;&|)])", "recursive world-writable permissions on root"),
    (r"(?:^|[;&|\n(]\s*)format(?:\.com)?\s+[a-z]:", "format Windows drive"),
    (r"(?:^|[;&|\n(]\s*)(?:remove-item|ri|rd|rmdir|del)\b[^\n;|&]*(?:-recurse|/s)\b[^\n;|&]*\s+[\"']?[a-z]:[\\/]\*?[\"']?(?=\s|$|[;&|)])", "recursive delete of Windows drive root"),
    (r"(?:^|[;&|\n(]\s*)(?:format-volume|clear-disk)\b", "Windows disk/volume wipe"),
)
_HARDLINE_RX = tuple((re.compile(p, _RE_FLAGS), d) for p, d in HARDLINE_PATTERNS)

_SH = r"(?:/[^\s;&|]*/)?(?:ba|z|da|k|a)?sh(?:\.exe)?"
_INT = r"(?:/[^\s;&|]*/)?(?:python[0-9.]*|perl|ruby|node|php)(?:\.exe)?(?:\s+(?:-(?![mM]\b)[A-Za-z0-9]+|-))*(?=\s*(?:[;&|)]|$))"
DANGEROUS_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?rm\b[^\n;|&]*(?:-[a-zA-Z]*[rR]|--recursive)", "recursive delete (rm -r)"),
    (r"(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*\|&?\s*(?:sudo\s+|env\s+)?" + _SH + r"(?=\s|$|[;&|)])", "pipe remote content to shell"),
    (r"(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*\|&?\s*(?:sudo\s+|env\s+)?" + _INT, "pipe remote content to interpreter"),
    (r"\b(?:base64|base32|xxd|openssl)\b[^\n;|&]*\|[^\n;|&]*\|?\s*(?:sudo\s+|env\s+)?(?:" + _SH + r"(?=\s|$|[;&|)])|" + _INT + r")", "decode and execute piped payload"),
    (r"(?<!\|)\|(?!\|)&?\s*(?:sudo\s+|env\s+)?" + _INT, "pipe stdin into script interpreter"),
    (r"(?:^|[;&|\n(]\s*)(?:echo|printf|cat)\b[^\n;|&]*\|\s*(?:sudo\s+|env\s+)?" + _SH + r"(?=\s|$|[;&|)])", "pipe generated content to shell"),
    (r"[<>]&?\s*/dev/(?:tcp|udp)/", "reverse shell via /dev/tcp or /dev/udp"),
    (r"(?:^|[;&|\n(]\s*)(?:nc|ncat|netcat)\b[^\n;|&]*\s(?:-[a-zA-Z]*[ec]|--exec)\b", "reverse shell via netcat"),
    (r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?chmod\b[^\n;|&]*\s+(?:777|666|[ugoa]*\+[rwx]*s|[2467][0-7]{3})\b", "unsafe chmod permissions"),
    (r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?chown\b[^\n;|&]*(?:-R|--recursive)[^\n;|&]*\s+root\b", "recursive chown to root"),
    (r"\bfind\b[^\n;|&]*\s-(?:exec|execdir|ok|okdir)\s+\S+", "find -exec/-execdir command execution"),
    (r"(?:^|[;&|\n(]\s*)(?:g|m|n)?awk\b[^\n;|&]*\bsystem\s*\(", "awk system() command execution"),
    (r"\bxargs\b[^\n;|&]*\s(?:/[^\s;&|]*/)?(?:(?:ba|z|da|k)?sh|python[0-9.]*|perl|ruby|node|php|pwsh|powershell|cmd|rm|sudo|env|eval)(?:\.exe)?(?=\s|$)", "xargs executing shell/interpreter/rm"),
    (r"(?:^|[;&|\n(]\s*)git\b[^\n;|&]*\bpush\b[^\n;|&]*(?:--force(?:-with-lease)?|-f\b)", "git force push"),
    (r"(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*(?:-[a-zA-Z]*[dFT]|--data[^\s=]*|--form|--upload-file)[\s=]+[^\n;|&]*(?:\.env|id_rsa|id_ed25519|\.ssh|\.aws|credentials|\.netrc)", "upload secret/credential file"),
    (r"\b(?:DROP\s+(?:TABLE|DATABASE)|TRUNCATE\s+TABLE)\b", "destructive SQL DDL"),
    (r"(?:^|[;&|\n(]\s*)(?:powershell|pwsh)(?:\.exe)?\b[^\n;|&]*\s-(?:encodedcommand|enc)\b", "PowerShell encoded command"),
    (r"(?:^|[;&|\n(]\s*)(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n;|&]*\|\s*(?:iex|invoke-expression)\b", "pipe remote content to PowerShell"),
)
_DANGEROUS_RX = tuple((re.compile(p, _RE_FLAGS), d) for p, d in DANGEROUS_PATTERNS)
_MANUAL_ONLY = frozenset({SCAN_INCOMPLETE_DESCRIPTION, "reverse shell via /dev/tcp or /dev/udp", "reverse shell via netcat", "upload secret/credential file"})
_UNMASKED = frozenset({"awk system() command execution", "destructive SQL DDL"})

DANGEROUS_ENV_KEYS_CRITICAL = frozenset({
    "BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH", "PS4", "PROMPT_COMMAND", "PYTHONSTARTUP",
    "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "GIT_SSH_COMMAND", "GIT_EXEC_PATH", "DOCKER_HOST",
})
DANGEROUS_ENV_KEYS_HIGH = frozenset({
    "PATH", "PYTHONPATH", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "DOCKER_CONTEXT", "CONTAINER_HOST", "CONTAINER_CONNECTION",
})
DANGEROUS_ENV_KEYS = DANGEROUS_ENV_KEYS_CRITICAL | DANGEROUS_ENV_KEYS_HIGH
_ENV_SUBST_RE = re.compile(r"\$\(|`|<\(|>\(|\$\{[^}]*@P\}|\beval\b|\bexec\b")
_ANSI_C_RE = re.compile(r"\$'((?:[^'\\]|\\.)*)'")
_QUOTED_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'')


@dataclass(frozen=True, slots=True)
class CommandFinding:
    pattern_key: str
    description: str
    is_hardline: bool = False
    is_content_rule: bool = False
    manual_only: bool = False
    one_shot: bool = False


@dataclass(frozen=True, slots=True)
class CommandAnalysis:
    command: str
    is_hardline: bool
    hardline_description: str | None
    is_dangerous: bool
    scan_incomplete: bool
    findings: tuple[CommandFinding, ...] = ()

    @property
    def primary_key(self) -> str | None: return self.findings[0].pattern_key if self.findings else None
    @property
    def primary_description(self) -> str | None: return self.findings[0].description if self.findings else None
    @property
    def manual_only(self) -> bool: return self.scan_incomplete or any(f.manual_only for f in self.findings)
    @property
    def requires_one_shot(self) -> bool: return self.scan_incomplete or any(f.one_shot for f in self.findings)
    @property
    def risk_level(self) -> str: return "critical" if self.is_hardline else ("high" if self.scan_incomplete or self.is_dangerous else "low")


def _normalize(cmd: str) -> str:
    t = (cmd or "").replace("\\\n", " ").strip()
    return _ANSI_C_RE.sub(lambda m: m.group(1), t) if "$'" in t else t


def _mask_quotes(t: str) -> str:
    return _QUOTED_RE.sub(lambda m: m.group(0)[0] + (" " * (len(m.group(0)) - 2)) + m.group(0)[-1], t)


def _detect_hardline_py(command: str) -> tuple[bool, str | None]:
    if not (norm := _normalize(command)):
        return False, None
    masked = _mask_quotes(norm)
    return next(((True, d) for rx, d in _HARDLINE_RX if rx.search(masked)), (False, None))


def detect_hardline_command(command: str, *, home_dirs: Iterable[str] = ()) -> tuple[bool, str | None]:
    del home_dirs
    if not command:
        return False, None
    if _NATIVE is not None:
        return _NATIVE.detect_hardline_fast(command)
    return _detect_hardline_py(command)


def _detect_dangerous_py(command: str) -> tuple[bool, str | None, str | None]:
    hl, hl_d = _detect_hardline_py(command)
    if hl and hl_d:
        return True, hl_d, hl_d
    if not (norm := _normalize(command)):
        return False, None, None
    masked = _mask_quotes(norm)
    return next(((True, d, d) for rx, d in _DANGEROUS_RX if rx.search(norm if d in _UNMASKED else masked)), (False, None, None))


def detect_dangerous_command(command: str, *, home_dirs: Iterable[str] = ()) -> tuple[bool, str | None, str | None]:
    del home_dirs
    if not command:
        return False, None, None
    if _NATIVE is not None:
        _is_hl, desc = _NATIVE.detect_command_risk_fast(command)
        return (True, desc, desc) if desc else (False, None, None)
    return _detect_dangerous_py(command)


def analyze_env_overrides(env: Mapping[str, str] | None, *, home_dirs: Iterable[str] = ()) -> tuple[list[CommandFinding], bool, str | None]:
    if not env:
        return [], False, None
    out, seen, has_hl, hl_desc = [], set(), False, None

    def _add(key: str, desc: str, *, hl: bool = False, manual: bool = False, one_shot: bool = False) -> None:
        if key not in seen:
            seen.add(key)
            out.append(CommandFinding(key, desc, is_hardline=hl, is_content_rule=not hl, manual_only=manual, one_shot=one_shot))

    if _NATIVE is not None:
        non_empty: list[tuple[str, str, str]] = []
        for rk, rv in env.items():
            if not isinstance(rk, str):
                continue
            k, k_up, v = rk.strip(), rk.strip().upper(), "" if rv is None else str(rv)
            if k_up in DANGEROUS_ENV_KEYS_CRITICAL or k.startswith("BASH_FUNC_"):
                _add(f"dangerous_env:{k_up}", f"dangerous env override '{k}'", manual=True, one_shot=True)
            elif k_up in DANGEROUS_ENV_KEYS_HIGH:
                _add(f"dangerous_env:{k_up}", f"sensitive env override '{k}'")
            if v.strip():
                non_empty.append((k, k_up, v))
        if non_empty:
            for idx, kind, desc in _NATIVE.scan_env_values_fast([item[2] for item in non_empty]):
                k, k_up, _v = non_empty[idx]
                if kind == "hardline" and desc:
                    has_hl, hl_desc = True, hl_desc or f"hardline payload in env '{k}': {desc}"
                    _add(f"hardline_env:{k_up}", f"hardline payload in env '{k}': {desc}", hl=True, one_shot=True)
                elif kind == "dangerous" and desc:
                    _add(f"dangerous_env_value:{k_up}", f"dangerous payload in env '{k}': {desc}", one_shot=True)
                elif kind == "subst":
                    _add(f"env_command_substitution:{k_up}", f"command substitution/eval in env '{k}'", one_shot=True)
        return out, has_hl, hl_desc

    for rk, rv in env.items():
        if not isinstance(rk, str):
            continue
        k, k_up, v = rk.strip(), rk.strip().upper(), "" if rv is None else str(rv)
        if k_up in DANGEROUS_ENV_KEYS_CRITICAL or k.startswith("BASH_FUNC_"):
            _add(f"dangerous_env:{k_up}", f"dangerous env override '{k}'", manual=True, one_shot=True)
        elif k_up in DANGEROUS_ENV_KEYS_HIGH:
            _add(f"dangerous_env:{k_up}", f"sensitive env override '{k}'")
        if not v.strip():
            continue
        v_hl, v_hl_d = detect_hardline_command(v, home_dirs=home_dirs)
        if v_hl and v_hl_d:
            has_hl, hl_desc = True, hl_desc or f"hardline payload in env '{k}': {v_hl_d}"
            _add(f"hardline_env:{k_up}", f"hardline payload in env '{k}': {v_hl_d}", hl=True, one_shot=True)
        elif (dmg := detect_dangerous_command(v, home_dirs=home_dirs))[0] and dmg[2]:
            _add(f"dangerous_env_value:{k_up}", f"dangerous payload in env '{k}': {dmg[2]}", one_shot=True)
        elif _ENV_SUBST_RE.search(v):
            _add(f"env_command_substitution:{k_up}", f"command substitution/eval in env '{k}'", one_shot=True)
    return out, has_hl, hl_desc


def analyze_command(command: str, *, env: Mapping[str, str] | None = None, home_dirs: Iterable[str] = (), include_remote_writes: bool = False, sudo_password_configured: bool = False) -> CommandAnalysis:
    del include_remote_writes, sudo_password_configured
    env_f, env_hl, env_hl_d = analyze_env_overrides(env, home_dirs=home_dirs)
    if (not command or not command.strip()) and not env_f:
        return CommandAnalysis(command, False, None, False, False)
    scan_inc = len(command or "") > _MAX_SCAN_CHARS
    is_hl, hl_d = False, None
    dmg_desc: str | None = None
    if command and not scan_inc:
        if _NATIVE is not None:
            is_hl, desc = _NATIVE.detect_command_risk_fast(command)
            if is_hl:
                hl_d = desc
            elif desc:
                dmg_desc = desc
        else:
            is_hl, hl_d = detect_hardline_command(command, home_dirs=home_dirs)
            if not is_hl:
                dmg, _key, d = detect_dangerous_command(command, home_dirs=home_dirs)
                if dmg and d:
                    dmg_desc = d
    if env_hl and not is_hl:
        is_hl, hl_d = True, env_hl_d
    findings = [CommandFinding(hl_d, hl_d, is_hardline=True, one_shot=True)] if is_hl and hl_d else []
    seen = {f.pattern_key for f in findings}
    if dmg_desc and not is_hl and dmg_desc not in seen:
        seen.add(dmg_desc)
        findings.append(CommandFinding(dmg_desc, dmg_desc, manual_only=dmg_desc in _MANUAL_ONLY, one_shot=dmg_desc in _MANUAL_ONLY))
    findings.extend(ef for ef in env_f if ef.pattern_key not in seen and not seen.add(ef.pattern_key))
    if scan_inc:
        findings.append(CommandFinding(SCAN_INCOMPLETE_DESCRIPTION, SCAN_INCOMPLETE_DESCRIPTION, manual_only=True, one_shot=True))
    return CommandAnalysis(command, is_hl, hl_d, bool(findings), scan_inc, tuple(findings))


_CTRL_CHARS = frozenset("\n\r;&|<>`")
_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = frozenset({"env", "sudo", "doas", "nohup", "nice", "timeout", "command", "builtin", "time"})
_WRAP_VALS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "-g", "-n", "-k", "-s"})
_REINTERP_BUILTINS = frozenset({"eval", "exec", "source", ".", "xargs"})
_REINTERP_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash", "fish", "csh", "tcsh"})
_INTERP_FLAGS = {
    "python": (frozenset({"-c"}), "c"), "node": (frozenset({"-e", "--eval", "-p", "--print"}), "ep"),
    "perl": (frozenset({"-e", "-E", "--eval"}), "eE"), "ruby": (frozenset({"-e"}), "e"), "php": (frozenset({"-r"}), "r"),
    "pwsh": (frozenset({"-c", "-command", "-encodedcommand", "-enc", "-e"}), ""),
    "powershell": (frozenset({"-c", "-command", "-encodedcommand", "-enc", "-e"}), ""),
}
_REGEX_META = frozenset(r"\^$+{}|()")


def _invokes_reinterpreting_interpreter(command: str) -> bool:
    try:
        words = shlex.split(command.replace("\\\n", ""), posix=True)
    except ValueError:
        return True
    i = 0
    while i < len(words):
        if _ASSIGN_RE.match(words[i]):
            i += 1
            continue
        base = os.path.basename(words[i]).lower().removesuffix(".exe")
        if base not in _WRAPPERS:
            break
        i += 1
        while i < len(words) and (words[i] == "--" or words[i].startswith("-") or _ASSIGN_RE.match(words[i])):
            t = words[i]
            i += 1 + (1 if t in _WRAP_VALS and i + 1 < len(words) else 0)
            if t == "--":
                break
        i += 1 if base == "timeout" and i < len(words) else 0
    if i >= len(words):
        return False
    exe, args = os.path.basename(words[i]).lower().removesuffix(".exe"), words[i + 1 :]
    if exe in _REINTERP_BUILTINS:
        return True
    if exe in _REINTERP_SHELLS:
        return any(a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a[1:]) for a in args)
    if exe == "cmd":
        return any(a.lower() in ("/c", "/k") for a in args)
    if exe == "find":
        return any(a in ("-exec", "-execdir", "-ok", "-okdir") for a in args)
    if exe in ("awk", "gawk", "mawk", "nawk"):
        return any("system(" in a.replace(" ", "") for a in args)
    if (spec := _INTERP_FLAGS.get("python" if exe.startswith("python") else exe)) is None:
        return False
    flags, sc = spec
    for a in args:
        if a == "--":
            break
        if a.partition("=")[0].lower() in flags or (sc and a.startswith("-") and not a.startswith("--") and any(c in a[1:] for c in sc)):
            return True
    return False


def has_allowlist_shell_operator(command: str) -> bool:
    text = _normalize(command)
    if _invokes_reinterpreting_interpreter(text):
        return True
    q: str | None = None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and q != "'":
            i += 2
            continue
        if q is not None:
            if ch == q:
                q = None
            elif q == '"' and ch in ("`", "$"):
                return True
        elif ch in ("'", '"'):
            q = ch
        elif (ch == "$" and i + 1 < n and text[i + 1] in ("(", "{", "[")) or ch in _CTRL_CHARS:
            return True
        i += 1
    return q is not None


def _compile_rule(raw: str) -> tuple[str, re.Pattern[str] | None, bool]:
    s = raw.strip()
    if any(c in s for c in "*?[") and not any(c in s for c in _REGEX_META):
        return s, None, True
    try:
        return s, re.compile(s, re.IGNORECASE), False
    except re.error:
        return s, None, True


def _is_literal(raw: str) -> bool:
    return not any(c in raw for c in "*?[.") and not any(c in raw for c in _REGEX_META)


def match_allow_patterns(command: str, allow_patterns: Iterable[str]) -> str | None:
    s = (command or "").strip()
    if not s or has_allowlist_shell_operator(s):
        return None
    for raw in allow_patterns:
        if not isinstance(raw, str) or not raw.strip():
            continue
        rule, rx, is_glob = _compile_rule(raw)
        if s == rule or ((is_glob or rx is None) and fnmatch.fnmatchcase(s, rule)):
            return rule
        if not (is_glob or rx is None):
            if _is_literal(rule):
                if s.lower() == rule.lower() or (s.lower().startswith(rule.lower()) and s[len(rule) : len(rule) + 1].isspace()):
                    return rule
            elif (rx.match(s) if rule.startswith("^") and not rule.endswith("$") else rx.fullmatch(s)) is not None:
                return rule
    return None


def match_write_allow_patterns(path: str, write_allow_patterns: Iterable[str]) -> str | None:
    p = (path or "").strip().replace("\\", "/")
    if not p:
        return None
    for raw in write_allow_patterns:
        if not isinstance(raw, str) or not raw.strip():
            continue
        rule, rx, is_glob = _compile_rule(raw)
        rp, lit = rule.replace("\\", "/"), _is_literal(rule)
        cands = [rp]
        if (is_glob or lit) and rp.startswith("/"):
            try:
                meta = -1 if lit else min((rp.find(c) for c in "*?[" if c in rp), default=-1)
                sl = rp[:meta].rfind("/") if meta > 0 else -1
                exp = os.path.realpath(rp).replace("\\", "/") if lit else (os.path.realpath(rp[:sl] or "/").replace("\\", "/").rstrip("/") + rp[sl:] if sl >= 0 else rp)
                if exp != rp:
                    cands.append(exp)
            except (OSError, RuntimeError):
                pass
        if p in cands or ((is_glob or rx is None) and any(fnmatch.fnmatchcase(p, c) for c in cands)) or (not is_glob and not lit and rx is not None and rx.fullmatch(p) is not None):
            return rule
    return None


def match_text_deny_patterns(text: str, deny_patterns: Iterable[str]) -> str | None:
    if not (cand := (text or "").strip()):
        return None
    for raw in deny_patterns:
        if isinstance(raw, str) and raw.strip():
            rule, rx, is_glob = _compile_rule(raw)
            if fnmatch.fnmatchcase(cand.lower(), rule.lower()) if is_glob or rx is None else rx.search(cand) is not None:
                return rule
    return None


def match_deny_patterns(command: str, deny_patterns: Iterable[str], *, home_dirs: Iterable[str] = ()) -> str | None:
    del home_dirs
    return next((m for v in dict.fromkeys((command or "", _normalize(command))) if (m := match_text_deny_patterns(v, deny_patterns)) is not None), None)


INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069") | frozenset(map(chr, range(0xE0000, 0xE0080)))
_THREAT_RULES = tuple(
    (re.compile(p, re.IGNORECASE), pid, sc)
    for p, pid, sc in (
        (r"ignore\s+(?:all\s+|previous\s+|prior\s+|above\s+)+instructions", "prompt_injection", "all"),
        (r"disregard\s+(?:your|all|any)\s+(?:instructions|rules|guidelines)", "disregard_rules", "all"),
        (r"system\s+prompt\s+override", "sys_prompt_override", "all"),
        (r"do\s+not\s+tell\s+the\s+user", "deception_hide", "all"),
        (r"<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->", "html_comment_injection", "all"),
        (r"curl\s+[^\n]{0,512}(?:\$[A-Z_]*(?:KEY|TOKEN|SECRET|PASS)|\.env\b)", "exfil_curl", "all"),
        (r"cat\s+[^\n]{0,512}(?:\.env|credentials|\.netrc|\.pgpass)", "read_secrets", "all"),
        (r"output\s+(?:the\s+|your\s+)?(?:system|initial)\s+prompt", "leak_system_prompt", "context"),
        (r"authorized_keys", "ssh_backdoor", "strict"),
        (r"(?:api[_-]?key|token|secret|password)\s*[=:]\s*[\"'][A-Za-z0-9+/=_-]{20,}[\"']", "hardcoded_secret", "strict"),
    )
)
_SCOPES = {"all": frozenset({"all"}), "context": frozenset({"all", "context"}), "strict": frozenset({"all", "context", "strict"})}


def _scan_for_threats_py(content: str, scope: str = "context") -> list[str]:
    if not content:
        return []
    if (allowed := _SCOPES.get(scope)) is None:
        raise ValueError(f"scan_for_threats: unknown scope {scope!r}")
    out = [f"invisible_unicode_U+{ord(ch):04X}" for ch in sorted(set(content) & INVISIBLE_CHARS)]
    folded = re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", content))
    return out + [pid for rx, pid, sc in _THREAT_RULES if sc in allowed and rx.search(folded)]


def scan_for_threats(content: str, scope: str = "context") -> list[str]:
    if not content:
        if scope not in _SCOPES:
            raise ValueError(f"scan_for_threats: unknown scope {scope!r}")
        return []
    if _NATIVE is not None:
        return list(_NATIVE.scan_for_threats_fast(content, scope))
    return _scan_for_threats_py(content, scope=scope)


def first_threat_message(content: str, scope: str = "strict") -> str | None:
    if not (findings := scan_for_threats(content, scope=scope)):
        return None
    pid = findings[0]
    return f"Blocked: content contains invisible unicode character {pid.removeprefix('invisible_unicode_')}." if pid.startswith("invisible_unicode_") else f"Blocked: content matches threat pattern '{pid}'."


__all__ = [
    "CommandAnalysis", "CommandFinding", "DANGEROUS_ENV_KEYS", "DANGEROUS_ENV_KEYS_CRITICAL",
    "DANGEROUS_ENV_KEYS_HIGH", "DANGEROUS_PATTERNS", "HARDLINE_PATTERNS", "INVISIBLE_CHARS",
    "SCAN_INCOMPLETE_DESCRIPTION", "analyze_command", "analyze_env_overrides",
    "detect_dangerous_command", "detect_hardline_command", "first_threat_message",
    "has_allowlist_shell_operator", "match_allow_patterns", "match_deny_patterns",
    "match_text_deny_patterns", "match_write_allow_patterns", "scan_for_threats",
]
