"""File-write and file-read safety checks parameterized by workspace roots (POSIX + Windows)."""

from __future__ import annotations

import fnmatch
import ipaddress
import os
import posixpath
import re
import socket
import sys
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hermes_core.approval.detection import first_threat_message
from hermes_core.config import ApprovalConfig
from hermes_core.runtime.protocols import RiskLevel

WriteCategory = Literal["safe", "hard_deny", "sensitive_approval", "outside_workspace", "threat_content"]
HOME_CREDENTIAL_DIRS = (".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".config/gh", ".config/gcloud")
HOME_CREDENTIAL_FILES = (".netrc", "_netrc", ".pgpass", ".my.cnf", ".npmrc", ".pypirc", ".git-credentials")
SHELL_RC_FILES = (".bashrc", ".bash_profile", ".zshrc", ".zprofile", ".profile", ".zshenv")
_CRED_FILES_F = frozenset(f.casefold() for f in HOME_CREDENTIAL_FILES)
_CRED_GLOBS = ("*credential*", "*secret*", "*token*", "*api_key*", "*apikey*", "*.pem", "*.key", "*.p12", "*.pfx")
_BLOCKED_DEVS = frozenset({
    "/dev/zero", "/dev/random", "/dev/urandom", "/dev/full", "/dev/stdin", "/dev/tty", "/dev/console",
    "/dev/stdout", "/dev/stderr", "/dev/fd/0", "/dev/fd/1", "/dev/fd/2", "/proc/self/fd/0", "/proc/self/fd/1", "/proc/self/fd/2",
})
_BLOCKED_PROC = ("/mem", "/kcore", "/environ", "/maps", "/pagemap")
_SYS_HARD_FILES = ("/etc/sudoers", "/etc/passwd", "/etc/shadow", "/private/etc/sudoers", "/private/etc/passwd", "/private/etc/shadow")
_SYS_HARD_DIRS = ("/etc/sudoers.d", "/etc/systemd", "/private/etc/sudoers.d", "/private/etc/systemd")
_SYS_APPROVAL_DIRS = ("/etc", "/private/etc", "/boot", "/usr/bin", "/usr/sbin", "/bin", "/sbin")
_SSH_KEY_NAMES = frozenset({"authorized_keys", "authorized_keys2", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"})
_SSH_KEY_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")
_KEY_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_ENV_EXEMPT = (".example", ".sample", ".template", ".dist")
_ADMIN_SHARE_RE = re.compile(r"^\\\\(?P<host>[^\\]+)\\(?P<drive>[A-Za-z])\$(?P<rest>\\.*)?$")
_LOOPBACK = frozenset({"localhost", "[::1]", "0--1.ipv6-literal.net"})
_HOME_PREFIX_RE = re.compile(r"^(?:~|/(?:home|Users)/[^/]+|/root)(?:/|$)")


@dataclass(frozen=True, slots=True)
class WriteCheckResult:
    path: str
    resolved_path: str
    category: WriteCategory
    requires_approval: bool
    hard_denied: bool
    risk_level: RiskLevel
    pattern_key: str | None = None
    reason: str = ""

    @property
    def is_safe(self) -> bool: return not self.hard_denied and not self.requires_approval


def deny_key(path: str | Path) -> str:
    t = os.fspath(path)
    return t.casefold() if sys.platform in ("darwin", "win32") else t


def deny_path_under(resolved: str | Path, base: str | Path) -> bool:
    t, r = deny_key(resolved), deny_key(base)
    return t == r or t.startswith(r.rstrip(os.sep) + os.sep)


def is_path_within(resolved: str | Path, root: str | Path) -> bool:
    try:
        p, r = os.fspath(resolved), os.fspath(root)
        return bool(p and r) and ".." not in Path(os.path.normpath(p)).relative_to(Path(os.path.normpath(r))).parts
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def is_nt_namespace_path(path: str | Path) -> bool:
    s = str(path).replace("/", "\\")
    return s.startswith(("\\??\\", "\\\\.\\")) or (s.startswith("\\\\?\\") and s[4:].upper().startswith(("UNC\\", "GLOBALROOT\\")))


def get_nt_namespace_error(path: str | Path, *, verb: str = "Access") -> str | None:
    return f"{verb} denied: '{path}' uses a Windows NT/device namespace prefix." if is_nt_namespace_path(path) else None


def local_drive_spelling(path: str) -> str:
    if os.name != "nt":
        return path
    s = str(path).replace("/", "\\")
    if s.startswith("\\\\?\\") and len(s) >= 6 and s[5] == ":" and s[4].isalpha():
        return s[4:]
    if (m := _ADMIN_SHARE_RE.match(s)):
        host = m["host"].rstrip(".").lower()
        local = host in _LOOPBACK
        if not local:
            with suppress(ValueError):
                local = ipaddress.ip_address(host).is_loopback
        if not local:
            with suppress(OSError):
                local = bool(host and host.split(".", 1)[0] == socket.gethostname().split(".", 1)[0].lower())
        if local:
            return f"{m['drive']}:{m['rest'] or os.sep}"
    return path


def is_pseudo_filesystem_write_path(path: str | Path) -> bool:
    raw = str(path)
    if not raw.startswith("/"):
        return False
    norm = "/" + posixpath.normpath(raw).lstrip("/")
    if norm == "/dev/shm" or norm.startswith("/dev/shm/"):
        return False
    k = deny_key(norm)
    return any(k == deny_key(r) or k.startswith(deny_key(r) + "/") for r in ("/dev", "/proc", "/sys"))


def is_blocked_device_path(path: str | Path) -> bool:
    norm = os.path.normpath(str(path))
    return norm in _BLOCKED_DEVS or (norm.startswith("/proc/") and norm.endswith(_BLOCKED_PROC))


def is_project_env_basename(name: str) -> bool:
    f = name.casefold()
    return f == ".envrc" or ((f == ".env" or f.startswith(".env.") or f.endswith(".env")) and not any(f.endswith(s) for s in _ENV_EXEMPT))


def is_credential_name(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name.casefold(), g) for g in _CRED_GLOBS)


def _resolve_paths(path: str | Path, *, cwd: str | Path | None, home_dirs: Sequence[str]) -> tuple[str, str, str]:
    raw = local_drive_spelling(str(path))
    exp = home_dirs[0].rstrip("/\\") + raw[1:] if (raw == "~" or raw.startswith(("~/", "~\\"))) and home_dirs else raw
    lex = posixpath.normpath(raw.replace("\\", "/"))
    if exp.startswith("~"):
        return lex, exp, exp
    cand = Path(cwd) / exp if (not Path(exp).is_absolute() and cwd is not None) else Path(exp)
    try:
        entry = os.path.join(os.path.realpath(str(cand.parent)), cand.name)
    except (OSError, RuntimeError):
        entry = os.path.normpath(str(cand))
    try:
        res = os.path.realpath(str(cand))
    except (OSError, RuntimeError):
        res = os.path.normpath(str(cand))
    return lex, res, entry


def _parts_f(path_str: str) -> tuple[str, ...]:
    return tuple(p.casefold() for p in posixpath.normpath(path_str.replace("\\", "/")).split("/") if p and p != ".")


def _rel_home_f(path_str: str, home_dirs: Sequence[str]) -> str | None:
    posix = posixpath.normpath(path_str.replace("\\", "/"))
    if posix == "~":
        return ""
    if posix.startswith("~/"):
        return posix[2:].casefold()
    for h in home_dirs:
        if not h:
            continue
        with suppress(OSError, RuntimeError):
            rh = os.path.realpath(h)
            if deny_path_under(path_str, rh):
                rel = os.path.relpath(path_str, rh).replace("\\", "/")
                return "" if rel == "." else rel.casefold()
        hp = posixpath.normpath(h.replace("\\", "/")).rstrip("/")
        if posix == hp or posix.startswith(hp + "/"):
            return "" if posix == hp else posix[len(hp) + 1 :].casefold()
    m = _HOME_PREFIX_RE.match(posix)
    return posix[m.end() :].casefold() if m else None


def _resolve_roots(workspace_roots: Sequence[str | Path], config: ApprovalConfig | None) -> tuple[str, ...]:
    raw = tuple(str(r) for r in workspace_roots) or (config.workspace_roots if config is not None else ())
    out = []
    for r in raw:
        try:
            out.append(os.path.realpath(r))
        except (OSError, RuntimeError):
            out.append(os.path.normpath(r))
    return tuple(out)


def _classify_write_cand(cand: str, *, home_dirs: Sequence[str], verb: str) -> tuple[WriteCategory, RiskLevel, str, str] | None:
    if is_pseudo_filesystem_write_path(cand):
        return "hard_deny", RiskLevel.CRITICAL, "device_write", f"{verb} denied: '{cand}' is a device or pseudo-filesystem path."
    k = deny_key(cand)
    if any(k == deny_key(f) for f in _SYS_HARD_FILES):
        return "hard_deny", RiskLevel.CRITICAL, "system_credential_write", f"{verb} denied: '{cand}' is a protected system privilege file."
    if any(deny_path_under(cand, d) for d in _SYS_HARD_DIRS):
        return "hard_deny", RiskLevel.CRITICAL, "system_service_write", f"{verb} denied: '{cand}' is inside a protected system directory."
    pf, rel = _parts_f(cand), _rel_home_f(cand, home_dirs)
    base = pf[-1] if pf else ""
    if rel == ".ssh/config" or (len(pf) >= 2 and pf[-2:] == (".ssh", "config")):
        return "sensitive_approval", RiskLevel.HIGH, "ssh_config_write", f"{verb} targets SSH config '{cand}'."
    if rel is not None:
        if any(rel == d.casefold() or rel.startswith(d.casefold() + "/") for d in HOME_CREDENTIAL_DIRS):
            return "hard_deny", RiskLevel.CRITICAL, "credential_dir_write", f"{verb} denied: '{cand}' is inside a protected credential directory."
        if rel in _CRED_FILES_F:
            return "hard_deny", RiskLevel.CRITICAL, "credential_file_write", f"{verb} denied: '{cand}' is a protected credential file."
        if any(rel == rc.casefold() for rc in SHELL_RC_FILES):
            return "sensitive_approval", RiskLevel.HIGH, "shell_rc_write", f"{verb} targets shell startup file '{cand}'."
    if ".ssh" in pf:
        if base in _SSH_KEY_NAMES or base.startswith(_SSH_KEY_PREFIXES):
            return "hard_deny", RiskLevel.CRITICAL, "ssh_key_write", f"{verb} denied: '{cand}' is a protected SSH key or authorized_keys file."
        return "sensitive_approval", RiskLevel.HIGH, "ssh_dir_write", f"{verb} targets a file inside .ssh ('{cand}')."
    if base in _CRED_FILES_F:
        return "hard_deny", RiskLevel.CRITICAL, "credential_file_write", f"{verb} denied: '{cand}' is a protected credential file."
    if any(deny_path_under(cand, d) for d in _SYS_APPROVAL_DIRS):
        return "sensitive_approval", RiskLevel.HIGH, "system_config_write", f"{verb} targets system directory '{cand}'."
    if is_project_env_basename(base):
        return "sensitive_approval", RiskLevel.HIGH, "env_file_write", f"{verb} targets environment secrets file '{cand}'."
    if base.endswith(_KEY_SUFFIXES) or (base.startswith(_SSH_KEY_PREFIXES) and not base.endswith(".pub")):
        return "sensitive_approval", RiskLevel.HIGH, "private_key_write", f"{verb} targets private key/certificate file '{cand}'."
    return None


def classify_file_write(
    path: str | Path, *, workspace_roots: Sequence[str | Path] = (), config: ApprovalConfig | None = None,
    cwd: str | Path | None = None, home_dirs: Iterable[str | Path] = (), content: str | None = None,
    scan_content: bool = False, verb: str = "Write", check_symlink_entry: bool = False,
) -> WriteCheckResult:
    raw = str(path)
    if (nt := get_nt_namespace_error(raw, verb=verb)) is not None:
        return WriteCheckResult(raw, raw, "hard_deny", True, True, RiskLevel.CRITICAL, "nt_namespace_path", nt)
    homes = tuple(str(h) for h in home_dirs if str(h))
    lex, res, entry = _resolve_paths(raw, cwd=cwd, home_dirs=homes)
    best: tuple[WriteCategory, RiskLevel, str, str] | None = None
    for cand in dict.fromkeys((lex, res, entry) if check_symlink_entry else (lex, res)):
        if (hit := _classify_write_cand(cand, home_dirs=homes, verb=verb)) is not None:
            if hit[0] == "hard_deny":
                return WriteCheckResult(raw, res, "hard_deny", True, True, hit[1], hit[2], hit[3])
            best = best or hit
    if best is not None:
        return WriteCheckResult(raw, res, best[0], True, False, best[1], best[2], best[3])
    if (roots := _resolve_roots(workspace_roots, config)) and not any(is_path_within(res, r) for r in roots):
        return WriteCheckResult(raw, res, "outside_workspace", True, False, RiskLevel.HIGH, "outside_workspace_write", f"{verb} targets '{raw}' outside workspace roots ({', '.join(roots)}).")
    if scan_content and content and (threat := first_threat_message(content, scope="strict")):
        return WriteCheckResult(raw, res, "threat_content", True, False, RiskLevel.HIGH, "threat_content_write", threat)
    return WriteCheckResult(raw, res, "safe", False, False, RiskLevel.LOW)


def classify_file_read(
    path: str | Path, *, cwd: str | Path | None = None, home_dirs: Iterable[str | Path] = (),
    workspace_roots: Sequence[str | Path] = (), config: ApprovalConfig | None = None,
) -> str | None:
    raw = str(path)
    if (nt := get_nt_namespace_error(raw, verb="Read")) is not None:
        return nt
    homes = tuple(str(h) for h in home_dirs if str(h))
    lex, res, entry = _resolve_paths(raw, cwd=cwd, home_dirs=homes)
    for cand in dict.fromkeys((lex, res, entry)):
        if is_blocked_device_path(cand):
            return f"Access denied: '{raw}' is a device or process file."
        k = deny_key(cand)
        if any(k == deny_key(f) for f in ("/etc/shadow", "/etc/sudoers", "/private/etc/shadow", "/private/etc/sudoers")) or deny_path_under(cand, "/etc/sudoers.d") or deny_path_under(cand, "/private/etc/sudoers.d"):
            return f"Access denied: '{raw}' is a protected system privilege file."
        pf, rel = _parts_f(cand), _rel_home_f(cand, homes)
        base = pf[-1] if pf else ""
        if is_project_env_basename(base):
            return f"Access denied: '{raw}' is a secret-bearing environment file. Read .env.example instead."
        if base in _CRED_FILES_F or base.endswith(_KEY_SUFFIXES) or (base.startswith(_SSH_KEY_PREFIXES) and not base.endswith(".pub")):
            return f"Access denied: '{raw}' is a protected credential or private key file."
        if rel is not None and any((rel == d.casefold() or rel.startswith(d.casefold() + "/")) and not (rel.startswith(".ssh/") and base.endswith(".pub")) for d in HOME_CREDENTIAL_DIRS):
            return f"Access denied: '{raw}' is inside a protected credential directory."
        if ".ssh" in pf and not base.endswith(".pub") and (base.startswith("id_") or base in _SSH_KEY_NAMES or base.endswith(_KEY_SUFFIXES)):
            return f"Access denied: '{raw}' is a protected SSH key material file."
        if len(pf) >= 2 and ((pf[-2] == ".aws" and base in ("credentials", "config")) or (pf[-2] == ".kube" and base == "config") or (pf[-2] == ".docker" and base == "config.json")):
            return f"Access denied: '{raw}' is a protected credential config file."
    if (roots := _resolve_roots(workspace_roots, config)) and not any(is_path_within(res, r) for r in roots):
        return f"Access denied: '{raw}' (resolved: '{res}') is outside workspace roots ({', '.join(roots)})."
    return None


__all__ = [
    "HOME_CREDENTIAL_DIRS", "HOME_CREDENTIAL_FILES", "SHELL_RC_FILES", "WriteCategory",
    "WriteCheckResult", "classify_file_read", "classify_file_write", "deny_key",
    "deny_path_under", "get_nt_namespace_error", "is_blocked_device_path",
    "is_credential_name", "is_nt_namespace_path", "is_path_within",
    "is_project_env_basename", "is_pseudo_filesystem_write_path", "local_drive_spelling",
]
