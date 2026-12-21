"""Thread-safe in-memory stores and explicit-directory skill source for ``hermes-core``.

None of these classes touch any implicit home directory, environment variable,
or global mutable state. ``DirectorySkillSource`` scans ONLY the directories
explicitly passed by the caller.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from hermes_core.persistence.base import (
    MemoryEntry,
    MemoryStore,
    MessageRecord,
    ScopedSessionStore,
    SearchHit,
    SessionRecord,
    SessionStore,
    SkillDocument,
    SkillSource,
    _preview_prefix,
    extract_searchable_text,
    make_snippet,
    normalize_message_dict,
    parse_skill_frontmatter,
    parse_tags,
    render_skill_markdown,
)

__all__ = [
    "DirectorySkillSource",
    "EXCLUDED_SKILL_DIRS",
    "InMemoryMemoryStore",
    "InMemorySessionStore",
    "InMemorySkillSource",
    "SKILL_SUPPORT_DIRS",
    "ScopedSessionStore",
]

EXCLUDED_SKILL_DIRS: frozenset[str] = frozenset({
    ".git",
    ".github",
    ".hub",
    ".archive",
    ".locks",
    ".venv",
    "venv",
    "node_modules",
    "site-packages",
    "__pycache__",
    ".tox",
    ".nox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
})

SKILL_SUPPORT_DIRS: frozenset[str] = frozenset({"references", "templates", "assets", "scripts"})
_SKILL_SUPPORT_EXTS: frozenset[str] = frozenset({".md", ".py", ".yaml", ".yml", ".json", ".tex", ".sh", ".txt"})
_VALID_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _count_tool_calls(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for msg in messages:
        tc = msg.get("tool_calls")
        if isinstance(tc, list):
            total += len(tc)
    return total


def _score_query_match(text: str, terms: Sequence[str], raw_query: str) -> float:
    if not text or not terms:
        return 0.0
    lowered = text.lower()
    matched = 0
    occurrences = 0
    for term in terms:
        cnt = lowered.count(term)
        if cnt > 0:
            matched += 1
            occurrences += cnt
    if matched == 0:
        return 0.0
    coverage = matched / len(terms)
    phrase_bonus = 1.0 if raw_query.lower() in lowered else 0.0
    return coverage * 10.0 + min(occurrences, 20) * 0.25 + phrase_bonus


# ---------------------------------------------------------------------------
# InMemorySessionStore
# ---------------------------------------------------------------------------


class InMemorySessionStore(SessionStore):
    """Thread-safe in-memory ``SessionStore`` with native multi-tenant isolation."""

    _supports_tenant_scoping: bool = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[tuple[str, str], SessionRecord] = {}

    def create_session(
        self,
        session_id: str | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        tenant_id: str = "",
    ) -> SessionRecord:
        sid = session_id or uuid.uuid4().hex
        now = time.time()
        key = (tenant_id, sid)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                if model is not None:
                    existing.model = model
                if system_prompt is not None:
                    existing.system_prompt = system_prompt
                if parent_session_id is not None:
                    existing.parent_session_id = parent_session_id
                if title is not None:
                    existing.title = title
                if metadata:
                    existing.metadata = copy.deepcopy(dict(metadata))
                existing.updated_at = now
                return copy.deepcopy(existing)
            record = SessionRecord(
                session_id=sid,
                message_revision=0,
                tenant_id=tenant_id,
                messages=[],
                system_prompt=system_prompt,
                model=model,
                parent_session_id=parent_session_id,
                title=title,
                created_at=now,
                updated_at=now,
                metadata=copy.deepcopy(dict(metadata)) if metadata else {},
            )
            self._sessions[key] = record
            return copy.deepcopy(record)

    def get_session(self, session_id: str, *, tenant_id: str = "") -> SessionRecord | None:
        with self._lock:
            rec = self._sessions.get((tenant_id, session_id))
            return copy.deepcopy(rec) if rec is not None else None

    def save_session(self, record: SessionRecord, *, tenant_id: str | None = None) -> None:
        effective_tenant = record.tenant_id if tenant_id is None else tenant_id
        cloned = copy.deepcopy(record)
        cloned.tenant_id = effective_tenant
        cloned.updated_at = time.time()
        if cloned.tool_call_count == 0 and cloned.messages:
            cloned.tool_call_count = _count_tool_calls(cloned.messages)
        with self._lock:
            current = self._sessions.get((effective_tenant, cloned.session_id))
            revision = (current.message_revision or 0) if current else 0
            if cloned.message_revision is not None and cloned.message_revision != revision:
                raise RuntimeError("Stale message revision")
            cloned.message_revision = revision + 1
            record.message_revision = cloned.message_revision
            self._sessions[(effective_tenant, cloned.session_id)] = cloned

    def add_usage(self, session_id: str, usage: Mapping[str, int], *, tenant_id: str = "") -> None:
        with self._lock:
            rec = self._sessions[(tenant_id, session_id)]
            rec.add_usage(usage)
            rec.updated_at = time.time()

    def update_prompt(
        self,
        session_id: str,
        system_prompt: str,
        *,
        system_message: str | None = None,
        tenant_id: str = "",
    ) -> None:
        with self._lock:
            rec = self._sessions[(tenant_id, session_id)]
            rec.system_prompt = system_prompt
            if system_message is None:
                rec.metadata.pop("_hermes_system_message", None)
            else:
                rec.metadata["_hermes_system_message"] = system_message
            rec.updated_at = time.time()

    def append_message(
        self,
        session_id: str,
        message: Mapping[str, Any] | MessageRecord,
        *,
        tenant_id: str = "",
    ) -> None:
        msg = normalize_message_dict(message)
        now = time.time()
        key = (tenant_id, session_id)
        with self._lock:
            rec = self._sessions.get(key)
            if rec is None:
                rec = SessionRecord(session_id=session_id, tenant_id=tenant_id, created_at=now, updated_at=now, message_revision=0)
                self._sessions[key] = rec
            rec.messages.append(msg)
            rec.message_revision = (rec.message_revision or 0) + 1
            tc = msg.get("tool_calls")
            if isinstance(tc, list):
                rec.tool_call_count += len(tc)
            rec.updated_at = now

    def update_messages(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
        *,
        tenant_id: str = "",
        expected_revision: int | None = None,
    ) -> None:
        normalized = [normalize_message_dict(m) for m in messages]
        now = time.time()
        key = (tenant_id, session_id)
        with self._lock:
            rec = self._sessions.get(key)
            if expected_revision is not None and (rec is None or rec.message_revision != expected_revision):
                raise RuntimeError("Stale message revision")
            if rec is None:
                rec = SessionRecord(session_id=session_id, tenant_id=tenant_id, created_at=now, updated_at=now, message_revision=0)
                self._sessions[key] = rec
            rec.messages = normalized
            rec.message_revision = (rec.message_revision or 0) + 1
            rec.tool_call_count = _count_tool_calls(normalized)
            rec.updated_at = now

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        parent_session_id: str | None = None,
        tenant_id: str = "",
    ) -> list[SessionRecord]:
        with self._lock:
            return [copy.deepcopy(s) for s in self._page(tenant_id, limit, offset, parent_session_id)]

    def _page(
        self, tenant_id: str, limit: int, offset: int = 0, parent_session_id: str | None = None,
    ) -> list[SessionRecord]:
        """Return live records for use under the store lock only."""
        items = [s for (tid, _sid), s in self._sessions.items() if tid == tenant_id]
        if parent_session_id is not None:
            items = [s for s in items if s.parent_session_id == parent_session_id]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items[max(0, offset) : max(0, offset) + max(0, limit)]

    def _list_session_previews(self, limit: int, tenant_id: str) -> list[tuple[SessionRecord, int]]:
        with self._lock:
            results = []
            for record in self._page(tenant_id, limit):
                # Detach the preview and metadata without copying the unused tail.
                messages = copy.deepcopy(_preview_prefix(record.messages))
                preview = copy.deepcopy(record, {id(record.messages): messages})
                results.append((preview, len(record.messages)))
            return results

    def delete_session(self, session_id: str, *, tenant_id: str = "") -> bool:
        with self._lock:
            return self._sessions.pop((tenant_id, session_id), None) is not None

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 20,
        session_id: str | None = None,
        roles: Sequence[str] | None = None,
        tenant_id: str = "",
    ) -> list[SearchHit]:
        cleaned = (query or "").replace("\x00", " ").strip()
        if not cleaned or limit <= 0:
            return []
        terms = [t.lower() for t in re.findall(r"\w+", cleaned) if t]
        if not terms:
            terms = [cleaned.lower()]
        allowed_roles = frozenset(roles) if roles is not None else None

        hits: list[SearchHit] = []
        with self._lock:
            if session_id is not None:
                rec = self._sessions.get((tenant_id, session_id))
                sessions = [rec] if rec is not None else []
            else:
                sessions = [s for (tid, _sid), s in self._sessions.items() if tid == tenant_id]

            for rec in sessions:
                for idx, msg in enumerate(rec.messages):
                    role = str(msg.get("role", ""))
                    if allowed_roles is not None and role not in allowed_roles:
                        continue
                    text = extract_searchable_text(msg.get("content"))
                    tool_name = str(msg.get("tool_name") or msg.get("name") or "")
                    combined = f"{text}\n{tool_name}" if tool_name else text
                    score = _score_query_match(combined, terms, cleaned)
                    if score <= 0.0:
                        continue
                    raw_ts = msg.get("timestamp")
                    ts = rec.updated_at if raw_ts is None else float(raw_ts)
                    hits.append(
                        SearchHit(
                            session_id=rec.session_id,
                            message_index=idx,
                            role=role,
                            snippet=make_snippet(text or tool_name, cleaned),
                            score=score,
                            timestamp=ts,
                            session_title=rec.title,
                            metadata={"tool_name": tool_name} if tool_name else {},
                        )
                    )

        hits.sort(key=lambda h: (h.score, h.timestamp), reverse=True)
        return hits[:limit]


# ---------------------------------------------------------------------------
# InMemoryMemoryStore
# ---------------------------------------------------------------------------


class InMemoryMemoryStore(MemoryStore):
    """Thread-safe in-memory ``MemoryStore`` with optional initial seed entries."""

    def __init__(
        self,
        initial_entries: Mapping[str, str] | Sequence[MemoryEntry] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], MemoryEntry] = {}
        if isinstance(initial_entries, Mapping):
            for key, content in initial_entries.items():
                self.write(str(key), str(content))
        elif initial_entries is not None:
            for entry in initial_entries:
                self._entries[(entry.namespace, entry.key)] = copy.deepcopy(entry)

    def read(self, key: str, *, namespace: str = "memory") -> MemoryEntry | None:
        with self._lock:
            entry = self._entries.get((namespace, key))
            return copy.deepcopy(entry) if entry is not None else None

    def write(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryEntry:
        now = time.time()
        with self._lock:
            existing = self._entries.get((namespace, key))
            created = existing.created_at if existing is not None else now
            meta = copy.deepcopy(dict(metadata)) if metadata is not None else (
                copy.deepcopy(existing.metadata) if existing is not None else {}
            )
            entry = MemoryEntry(
                key=key,
                content=content,
                namespace=namespace,
                created_at=created,
                updated_at=now,
                metadata=meta,
            )
            self._entries[(namespace, key)] = entry
            return copy.deepcopy(entry)

    def append(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        separator: str = "\n",
    ) -> MemoryEntry:
        now = time.time()
        with self._lock:
            existing = self._entries.get((namespace, key))
            if existing is None:
                entry = MemoryEntry(
                    key=key,
                    content=content,
                    namespace=namespace,
                    created_at=now,
                    updated_at=now,
                )
            else:
                joined = f"{existing.content}{separator}{content}" if existing.content else content
                entry = MemoryEntry(
                    key=key,
                    content=joined,
                    namespace=namespace,
                    created_at=existing.created_at,
                    updated_at=now,
                    metadata=copy.deepcopy(existing.metadata),
                )
            self._entries[(namespace, key)] = entry
            return copy.deepcopy(entry)

    def delete(self, key: str, *, namespace: str = "memory") -> bool:
        with self._lock:
            return self._entries.pop((namespace, key), None) is not None

    def list_entries(self, *, namespace: str | None = None) -> list[MemoryEntry]:
        with self._lock:
            entries = [
                copy.deepcopy(e)
                for (ns, _), e in self._entries.items()
                if namespace is None or ns == namespace
            ]
        entries.sort(key=lambda e: (e.namespace, e.key))
        return entries

    def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        cleaned = (query or "").strip()
        if not cleaned or limit <= 0:
            return []
        terms = [t.lower() for t in re.findall(r"\w+", cleaned) if t]
        if not terms:
            terms = [cleaned.lower()]

        scored: list[tuple[float, MemoryEntry]] = []
        with self._lock:
            for (ns, _), entry in self._entries.items():
                if namespace is not None and ns != namespace:
                    continue
                score = _score_query_match(f"{entry.key}\n{entry.content}", terms, cleaned)
                if score > 0.0:
                    scored.append((score, copy.deepcopy(entry)))
        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
        return [entry for _, entry in scored[:limit]]


# ---------------------------------------------------------------------------
# InMemorySkillSource & DirectorySkillSource
# ---------------------------------------------------------------------------


class InMemorySkillSource(SkillSource):
    """Thread-safe in-memory ``SkillSource``."""

    def __init__(self, skills: Sequence[SkillDocument] | None = None) -> None:
        self._lock = threading.RLock()
        self._skills: dict[str, SkillDocument] = {}
        if skills:
            for skill in skills:
                self._skills[skill.name] = copy.deepcopy(skill)

    def list_skills(self, *, category: str | None = None) -> list[SkillDocument]:
        with self._lock:
            docs = [
                copy.deepcopy(doc)
                for doc in self._skills.values()
                if category is None or doc.category == category
            ]
        docs.sort(key=lambda d: (d.category, d.name))
        return docs

    def get_skill(self, name: str) -> SkillDocument | None:
        with self._lock:
            doc = self._skills.get(name)
            return copy.deepcopy(doc) if doc is not None else None

    def save_skill(self, skill: SkillDocument) -> None:
        if not skill.name or not skill.name.strip():
            raise ValueError("SkillDocument.name must be a non-empty string")
        with self._lock:
            self._skills[skill.name] = copy.deepcopy(skill)

    def delete_skill(self, name: str) -> bool:
        with self._lock:
            return self._skills.pop(name, None) is not None


def _has_path_traversal(rel_path: str) -> bool:
    if not rel_path or "\x00" in rel_path:
        return True
    win = PureWindowsPath(rel_path)
    posix = PurePosixPath(rel_path.replace("\\", "/"))
    if posix.is_absolute() or win.is_absolute() or win.drive:
        return True
    return any(part == ".." for part in posix.parts)


def _is_within_dir(target: Path, root: Path) -> bool:
    try:
        real_target = os.path.realpath(target)
        real_root = os.path.realpath(root)
        return os.path.commonpath([real_target, real_root]) == real_root
    except (ValueError, OSError):
        return False


def _has_symlink_component(target: Path, root: Path) -> bool:
    """Return True if *target* or any path segment below *root* is a symlink."""
    try:
        rel_parts = target.relative_to(root).parts
    except ValueError:
        return True
    cur = root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _assert_safe_write_target(target: Path, root: Path) -> None:
    """Fail closed if *target* traverses or lands on any symlink or escapes *root*."""
    if _has_symlink_component(target, root):
        raise ValueError(f"Refusing to traverse or write through symlink: {target}")
    if not _is_within_dir(target, root):
        raise ValueError(f"Destination escapes root directory: {target}")


def _atomic_write_text(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file + ``os.replace``."""
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {dest}")
    mode = None
    if dest.exists():
        # Support files are exposed as normalized UTF-8 text. Leave unchanged
        # bytes, line endings, BOM, executable bits and mtimes intact.
        mode = stat.S_IMODE(dest.stat().st_mode)
        if dest.read_text(encoding="utf-8-sig") == content:
            return
    fd, tmp_name = tempfile.mkstemp(prefix=".skill-tmp-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_skill_segment(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned or not _VALID_SKILL_NAME_RE.fullmatch(cleaned) or cleaned in (".", ".."):
        raise ValueError(
            f"Invalid {field_name} {value!r}: must match {_VALID_SKILL_NAME_RE.pattern}"
        )
    return cleaned


class DirectorySkillSource(SkillSource):
    """Filesystem-backed ``SkillSource`` scanning ONLY caller-supplied directories.

    Discovers ``SKILL.md`` files recursively under ``directories`` (skipping
    VCS/dependency/cache directories and avoiding descending into skill support
    subdirectories ``references/``, ``templates/``, ``assets/``, ``scripts/``).
    Earlier directories take precedence when duplicate skill names exist.

    Writes (``save_skill`` / ``delete_skill``) are permitted ONLY when
    ``writable_dir`` is explicitly provided by the caller.
    """

    def __init__(
        self,
        directories: Sequence[str | Path],
        *,
        writable_dir: str | Path | None = None,
        max_depth: int = 6,
    ) -> None:
        self._lock = threading.RLock()
        self._directories: tuple[Path, ...] = tuple(Path(d).expanduser() for d in directories)
        self._writable_dir: Path | None = Path(writable_dir).expanduser() if writable_dir is not None else None
        self._max_depth = max(1, int(max_depth))

    @property
    def directories(self) -> tuple[Path, ...]:
        return self._directories

    @property
    def writable_dir(self) -> Path | None:
        return self._writable_dir

    def _scan_roots(self) -> list[Path]:
        roots: list[Path] = []
        seen: set[Path] = set()
        # Writable dir first so newly saved/updated skills take precedence cleanly
        ordered = (self._writable_dir, *self._directories) if self._writable_dir is not None else self._directories
        for root in ordered:
            if root is None:
                continue
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            if resolved not in seen:
                seen.add(resolved)
                roots.append(root)
        return roots

    def _walk_skill_files(self, root: Path) -> list[Path]:
        found: list[Path] = []
        if not root.is_dir():
            return found
        root_resolved = Path(os.path.realpath(root))

        def _walk(current: Path, depth: int, ancestors: frozenset[tuple[int, int]]) -> None:
            try:
                st = os.lstat(current)
                inode = (st.st_dev, st.st_ino)
                if inode in ancestors:
                    return
                with os.scandir(current) as it:
                    entries = list(it)
            except OSError:
                return

            has_skill_md = False
            subdirs: list[Path] = []
            for entry in entries:
                name = entry.name
                if name in EXCLUDED_SKILL_DIRS:
                    continue
                try:
                    # Never follow symlinks during skill discovery (SEC-H5).
                    if entry.is_symlink():
                        continue
                    entry_path = Path(entry.path)
                    if not _is_within_dir(entry_path, root_resolved):
                        continue
                    if name == "SKILL.md":
                        if entry.is_file(follow_symlinks=False):
                            found.append(entry_path)
                            has_skill_md = True
                    elif entry.is_dir(follow_symlinks=False):
                        subdirs.append(entry_path)
                except OSError:
                    continue

            if depth <= 0:
                return
            next_ancestors = ancestors | {inode}
            subdirs.sort(key=lambda p: p.name)
            for subdir in subdirs:
                if has_skill_md and subdir.name in SKILL_SUPPORT_DIRS:
                    continue
                _walk(subdir, depth - 1, next_ancestors)

        _walk(root, self._max_depth, frozenset())
        return found

    def _load_support_files(self, skill_dir: Path) -> dict[str, str]:
        files: dict[str, str] = {}
        try:
            root_resolved = Path(os.path.realpath(skill_dir))
        except OSError:
            return files

        collected: list[Path] = []

        def _scan(current: Path, ancestors: frozenset[tuple[int, int]]) -> None:
            if current != skill_dir and (current / "SKILL.md").is_file():
                return
            try:
                st = os.lstat(current)
                inode = (st.st_dev, st.st_ino)
                if inode in ancestors:
                    return
                with os.scandir(current) as it:
                    entries = list(it)
            except OSError:
                return
            next_ancestors = ancestors | {inode}
            for entry in entries:
                if entry.name in EXCLUDED_SKILL_DIRS:
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    entry_path = Path(entry.path)
                    if not _is_within_dir(entry_path, root_resolved):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        _scan(entry_path, next_ancestors)
                    elif entry.is_file(follow_symlinks=False) and entry.name != "SKILL.md":
                        collected.append(entry_path)
                except OSError:
                    continue

        _scan(skill_dir, frozenset())
        for path in sorted(collected):
            rel = path.relative_to(skill_dir).as_posix()
            top = rel.split("/", 1)[0] if "/" in rel else ""
            if top not in SKILL_SUPPORT_DIRS and path.suffix.lower() not in _SKILL_SUPPORT_EXTS:
                continue
            try:
                text = path.read_text(encoding="utf-8-sig")
                if "\x00" not in text:
                    files[rel] = text
            except OSError, UnicodeDecodeError:
                continue
        return files

    def _load_skill_file(self, skill_md: Path, root: Path, *, load_files: bool) -> SkillDocument | None:
        if _has_symlink_component(skill_md, root) or not _is_within_dir(skill_md, root):
            return None
        try:
            raw = skill_md.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return None
        frontmatter, body = parse_skill_frontmatter(raw)
        skill_dir = skill_md.parent

        name = str(frontmatter.get("name") or "").strip() or skill_dir.name
        description = str(frontmatter.get("description") or "").strip()
        if not description:
            for line in body.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    description = stripped
                    break

        category = str(frontmatter.get("category") or "").strip()
        if not category:
            try:
                rel_parts = skill_md.relative_to(root).parts
                if len(rel_parts) >= 3:
                    category = rel_parts[0]
            except ValueError:
                pass

        tags = parse_tags(frontmatter.get("tags"))
        version = str(frontmatter.get("version") or "").strip()
        files = self._load_support_files(skill_dir) if load_files else {}

        doc = SkillDocument(
            name=name,
            description=description,
            content=body,
            category=category,
            tags=tags,
            version=version,
            frontmatter=frontmatter,
            files=files,
            source_path=str(skill_md),
        )
        doc._loaded_files = files.copy()
        return doc

    def _discover_index(self) -> dict[str, tuple[Path, Path]]:
        """Map skill name -> ``(skill_md_path, root_dir)`` in root precedence order."""
        index: dict[str, tuple[Path, Path]] = {}
        for root in self._scan_roots():
            for skill_md in self._walk_skill_files(root):
                try:
                    raw = skill_md.read_text(encoding="utf-8-sig", errors="replace")
                except OSError:
                    continue
                fm, _ = parse_skill_frontmatter(raw)
                name = str(fm.get("name") or "").strip() or skill_md.parent.name
                if name not in index:
                    index[name] = (skill_md, root)
        return index

    def list_skills(self, *, category: str | None = None) -> list[SkillDocument]:
        with self._lock:
            docs: list[SkillDocument] = []
            seen: set[str] = set()
            for root in self._scan_roots():
                for skill_md in self._walk_skill_files(root):
                    doc = self._load_skill_file(skill_md, root, load_files=False)
                    if doc is None or doc.name in seen:
                        continue
                    seen.add(doc.name)
                    if category is not None and doc.category != category:
                        continue
                    docs.append(doc)
        docs.sort(key=lambda d: (d.category, d.name))
        return docs

    def get_skill(self, name: str) -> SkillDocument | None:
        if not name or _has_path_traversal(name):
            return None
        with self._lock:
            index = self._discover_index()
            hit = index.get(name)
            if hit is None:
                return None
            skill_md, root = hit
            return self._load_skill_file(skill_md, root, load_files=True)

    def get_skill_file(self, name: str, rel_path: str) -> str | None:
        if not name or _has_path_traversal(name) or _has_path_traversal(rel_path):
            return None
        with self._lock:
            index = self._discover_index()
            hit = index.get(name)
            if hit is None:
                return None
            skill_dir = hit[0].parent
            target = skill_dir / rel_path.replace("\\", "/").lstrip("/")
            if _has_symlink_component(target, skill_dir) or not _is_within_dir(target, skill_dir):
                return None
            if not target.is_file():
                return None
            try:
                return target.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                return None

    def remove_skill_file(self, name: str, rel_path: str) -> bool:
        """Explicitly remove one writable attachment, never infer deletions from a partial document."""
        if self._writable_dir is None:
            raise PermissionError("DirectorySkillSource has no writable_dir configured")
        if _has_path_traversal(rel_path):
            raise ValueError("Invalid skill support path")
        relative = Path(rel_path.replace("\\", "/"))
        if (
            len(relative.parts) < 2
            or relative.parts[0] not in SKILL_SUPPORT_DIRS
            or relative.name.casefold() == "skill.md"
        ):
            raise ValueError("Expected a supporting file path")
        with self._lock:
            hit = self._discover_index().get(name)
            if not hit or hit[1] != self._writable_dir:
                return False
            skill_dir = hit[0].parent
            dest = skill_dir / relative
            _assert_safe_write_target(dest, self._writable_dir)
            if not dest.is_file():
                return False
            for parent in dest.parents:
                if parent == skill_dir:
                    break
                if (parent / "SKILL.md").exists():
                    raise ValueError("Refusing to modify a nested skill")
            dest.unlink()
            return True

    def save_skill(self, skill: SkillDocument) -> None:
        if self._writable_dir is None:
            raise PermissionError("DirectorySkillSource has no writable_dir configured")
        safe_name = _validate_skill_segment(skill.name, field_name="skill.name")
        target_dir = self._writable_dir
        if skill.category:
            safe_cat = _validate_skill_segment(skill.category, field_name="skill.category")
            target_dir = target_dir / safe_cat
        skill_dir = target_dir / safe_name

        with self._lock:
            self._writable_dir.mkdir(parents=True, exist_ok=True)
            _assert_safe_write_target(skill_dir, self._writable_dir)
            if skill.category and (target_dir / "SKILL.md").exists():
                raise ValueError("A skill directory cannot also be a category")
            if skill_dir.exists() and any(p.parent != skill_dir for p in skill_dir.rglob("SKILL.md")):
                raise ValueError("A directory containing nested skills cannot be overwritten as a skill")
            skill_dir.mkdir(parents=True, exist_ok=True)
            skill_md = skill_dir / "SKILL.md"
            _assert_safe_write_target(skill_md, self._writable_dir)
            attachments: list[tuple[Path, str]] = []
            for rel_path, file_content in skill.files.items():
                if _has_path_traversal(rel_path):
                    raise ValueError(f"Unsafe relative path in skill.files: {rel_path!r}")
                dest = skill_dir / rel_path.replace("\\", "/").lstrip("/")
                _assert_safe_write_target(dest, skill_dir)
                if dest.name.casefold() == "skill.md":
                    raise ValueError("A supporting file cannot be a skill manifest")
                if skill.source_path == str(skill_md) and skill._loaded_files.get(rel_path) == file_content:
                    continue
                attachments.append((dest, file_content))

            _atomic_write_text(skill_md, render_skill_markdown(skill))
            for dest, file_content in attachments:
                dest.parent.mkdir(parents=True, exist_ok=True)
                _assert_safe_write_target(dest, skill_dir)
                _atomic_write_text(dest, file_content)
            if skill.source_path == str(skill_md):
                skill._loaded_files = skill.files.copy()

    def delete_skill(self, name: str) -> bool:
        if self._writable_dir is None:
            raise PermissionError("DirectorySkillSource has no writable_dir configured")
        if not name or _has_path_traversal(name):
            return False
        with self._lock:
            if not self._writable_dir.is_dir():
                return False
            writable_resolved = Path(os.path.realpath(self._writable_dir))
            for skill_md in self._walk_skill_files(self._writable_dir):
                if _has_symlink_component(skill_md, self._writable_dir):
                    continue
                try:
                    raw = skill_md.read_text(encoding="utf-8-sig", errors="replace")
                except OSError:
                    continue
                fm, _ = parse_skill_frontmatter(raw)
                declared = str(fm.get("name") or "").strip() or skill_md.parent.name
                if declared == name:
                    skill_dir = skill_md.parent
                    if Path(os.path.realpath(skill_dir)) == writable_resolved or any(
                        p.parent != skill_dir for p in skill_dir.rglob("SKILL.md")
                    ):
                        # Legacy directories can double as a category. Never
                        # recursively remove another skill or its attachments.
                        skill_md.unlink(missing_ok=True)
                    elif not _has_symlink_component(skill_dir, self._writable_dir) and _is_within_dir(
                        skill_dir, writable_resolved
                    ):
                        shutil.rmtree(skill_dir)
                    return True
            return False
