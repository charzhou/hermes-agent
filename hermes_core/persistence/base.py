"""Persistence base interfaces, data models, and shared serialization helpers.

Re-exports the canonical storage ABCs and data models from
``hermes_core.runtime.protocols`` alongside pure helper functions for message
normalization, snippet rendering, and ``SKILL.md`` YAML frontmatter parsing.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from hermes_core.runtime.protocols import (
    MemoryEntry,
    MemoryStore,
    MessageRecord,
    SearchHit,
    SessionRecord,
    SessionStore,
    SkillDocument,
    SkillSource,
)

__all__ = [
    "MemoryEntry",
    "MemoryStore",
    "MessageRecord",
    "ScopedSessionStore",
    "SearchHit",
    "SessionRecord",
    "SessionStore",
    "SkillDocument",
    "SkillSource",
    "extract_searchable_text",
    "make_snippet",
    "normalize_message_dict",
    "parse_skill_frontmatter",
    "parse_tags",
    "render_skill_markdown",
]

_FRONTMATTER_END_RE = re.compile(r"\r?\n---[ \t]*(?:\r?\n|\Z)")


def normalize_message_dict(message: Mapping[str, Any] | MessageRecord) -> dict[str, Any]:
    """Convert a ``MessageRecord`` or mapping into a detached message dictionary."""
    if isinstance(message, MessageRecord):
        row = message.to_api_message()
        row["timestamp"] = message.timestamp
        if message.token_count is not None:
            row["token_count"] = message.token_count
        if message.metadata:
            row["metadata"] = message.metadata
        if message.id is not None:
            row["id"] = message.id
        return copy.deepcopy(row)
    return copy.deepcopy(dict(message))


def _preview_prefix(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep all preview candidates up to a guaranteed nonempty user message.

    The tool handles multimodal content and redaction outside the store lock. A
    prior multipart message may still win, so don't assume the first string wins.
    """
    prefix = []
    for msg in messages:
        # Don't invoke custom equality/string methods under the store lock.
        if type(msg) is not dict or type(msg.get("role")) is not str:
            prefix.append(msg)
            continue
        if msg["role"] != "user":
            continue
        prefix.append(msg)
        content = msg.get("content")
        if type(content) is str and content.strip():
            break
    return prefix


def extract_searchable_text(content: Any) -> str:
    """Extract plain searchable text from string or multimodal content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
                elif isinstance(item.get("content"), str):
                    parts.append(str(item["content"]))
        return "\n".join(parts)
    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return str(content)


def make_snippet(text: str, query: str, *, radius: int = 80, max_len: int = 240) -> str:
    """Extract a centered snippet around the first query term match in ``text``."""
    clean = " ".join(text.split())
    if not clean:
        return ""
    if len(clean) <= max_len:
        return clean
    lowered = clean.lower()
    terms = [t.lower() for t in re.findall(r"\w+", query) if t]
    pos = -1
    for term in terms:
        idx = lowered.find(term)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return clean[: max_len - 3] + "..."
    start = max(0, pos - radius)
    end = min(len(clean), start + max_len)
    if end - start < max_len and start > 0:
        start = max(0, end - max_len)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


def _safe_yaml_load(raw_yaml: str) -> Any:
    try:
        import yaml  # type: ignore[import-untyped]

        return yaml.safe_load(raw_yaml)
    except ImportError:
        return None


def parse_tags(value: Any) -> tuple[str, ...]:
    """Normalize frontmatter ``tags`` (list, comma string, or bracket string) to a tuple."""
    if not value:
        return ()
    if isinstance(value, (list, tuple, set)):
        return tuple(str(t).strip() for t in value if str(t).strip())
    raw = str(value).strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    return tuple(item.strip().strip("\"'") for item in raw.split(",") if item.strip().strip("\"'"))


def parse_skill_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter from ``SKILL.md`` text; returns ``(frontmatter, body)``.

    Strips a leading UTF-8 BOM and falls back cleanly to ``key: value`` line
    parsing if PyYAML is unavailable or encounters malformed YAML.
    """
    text = content.removeprefix("\ufeff")
    if not (text.startswith("---\n") or text.startswith("---\r\n")):
        return {}, text

    first_nl = text.find("\n")
    rest = text[first_nl + 1 :]
    end_match = _FRONTMATTER_END_RE.search(rest)
    if end_match is None:
        if rest.startswith("---\n") or rest.startswith("---\r\n") or rest.strip() == "---":
            # Empty frontmatter block
            after = rest[3:].lstrip("\r\n")
            return {}, after
        return {}, text

    yaml_block = rest[: end_match.start()]
    body = rest[end_match.end() :]
    frontmatter: dict[str, Any] = {}
    parsed = None
    try:
        parsed = _safe_yaml_load(yaml_block)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        frontmatter = dict(parsed)
    else:
        for line in yaml_block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, value = stripped.split(":", 1)
            val = value.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            frontmatter[key.strip()] = val

    return frontmatter, body


def render_skill_markdown(skill: SkillDocument) -> str:
    """Serialize a ``SkillDocument`` back into ``SKILL.md`` markdown with YAML frontmatter."""
    fm: dict[str, Any] = dict(skill.frontmatter)
    fm["name"] = skill.name
    fm["description"] = skill.description
    if skill.category:
        fm["category"] = skill.category
    if skill.version:
        fm["version"] = skill.version
    if skill.tags:
        fm["tags"] = list(skill.tags)

    try:
        import yaml  # type: ignore[import-untyped]

        yaml_text = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    except ImportError:
        lines: list[str] = []
        for k, v in fm.items():
            if isinstance(v, (list, tuple)):
                joined = ", ".join(str(item) for item in v)
                lines.append(f"{k}: [{joined}]")
            else:
                lines.append(f"{k}: {v}")
        yaml_text = "\n".join(lines)

    body = skill.content.lstrip("\r\n")
    return f"---\n{yaml_text}\n---\n\n{body}"


class ScopedSessionStore(SessionStore):
    """Tenant-scoped wrapper enforcing strict ``tenant_id`` isolation over any ``SessionStore``.

    Delegates natively when the underlying store supports ``tenant_id`` parameters
    (``SQLiteSessionStore``, ``InMemorySessionStore``); for custom third-party
    stores without native tenant columns, namespaces session IDs transparently
    using ``f"{tenant_id}::{session_id}"`` and filters all reads/searches so no
    tenant can ever observe, resume, mutate, or search another tenant's data.
    """

    def __init__(self, inner: SessionStore, tenant_id: str) -> None:
        if not tenant_id or not isinstance(tenant_id, str):
            raise ValueError("ScopedSessionStore requires a non-empty tenant_id")
        self._inner = inner
        self._tenant_id = tenant_id
        self._native = bool(getattr(inner, "_supports_tenant_scoping", False))

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def inner(self) -> SessionStore:
        return self._inner

    def _prefix(self) -> str:
        return f"{len(self._tenant_id)}:{self._tenant_id}:"

    def _ns(self, session_id: str | None) -> str | None:
        if session_id is None:
            return None
        return f"{self._prefix()}{session_id}"

    def _unns(self, raw_id: str) -> str:
        prefix = self._prefix()
        return raw_id[len(prefix) :] if raw_id.startswith(prefix) else raw_id

    def _strip_record(self, rec: SessionRecord | None) -> SessionRecord | None:
        if rec is None:
            return None
        cloned = copy.deepcopy(rec)
        cloned.session_id = self._unns(cloned.session_id)
        if cloned.parent_session_id:
            cloned.parent_session_id = self._unns(cloned.parent_session_id)
        cloned.tenant_id = self._tenant_id
        return cloned

    def create_session(
        self,
        session_id: str | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SessionRecord:
        if self._native:
            return self._inner.create_session(  # type: ignore[call-arg]
                session_id,
                model=model,
                system_prompt=system_prompt,
                parent_session_id=parent_session_id,
                title=title,
                metadata=metadata,
                tenant_id=self._tenant_id,
            )
        import uuid

        sid = session_id or uuid.uuid4().hex
        rec = self._inner.create_session(
            self._ns(sid),
            model=model,
            system_prompt=system_prompt,
            parent_session_id=self._ns(parent_session_id) if parent_session_id else None,
            title=title,
            metadata=metadata,
        )
        return self._strip_record(rec)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> SessionRecord | None:
        if self._native:
            return self._inner.get_session(session_id, tenant_id=self._tenant_id)  # type: ignore[call-arg]
        return self._strip_record(self._inner.get_session(self._ns(session_id) or ""))

    def save_session(self, record: SessionRecord) -> None:
        cloned = copy.deepcopy(record)
        if self._native:
            cloned.tenant_id = self._tenant_id
            self._inner.save_session(cloned, tenant_id=self._tenant_id)  # type: ignore[call-arg]
        else:
            cloned.session_id = self._ns(cloned.session_id) or ""
            if cloned.parent_session_id:
                cloned.parent_session_id = self._ns(cloned.parent_session_id)
            cloned.tenant_id = ""
            self._inner.save_session(cloned)
        record.message_revision = cloned.message_revision

    def add_usage(self, session_id: str, usage: Mapping[str, int]) -> None:
        method = getattr(type(self._inner), "add_usage", None)
        if method is None or method is SessionStore.add_usage:
            super().add_usage(session_id, usage)
        elif self._native:
            self._inner.add_usage(session_id, usage, tenant_id=self._tenant_id)
        else:
            self._inner.add_usage(self._ns(session_id) or "", usage)

    def update_prompt(self, session_id: str, system_prompt: str, *, system_message: str | None = None) -> None:
        method = getattr(type(self._inner), "update_prompt", None)
        if method is None or method is SessionStore.update_prompt:
            super().update_prompt(session_id, system_prompt, system_message=system_message)
        elif self._native:
            self._inner.update_prompt(
                session_id, system_prompt, system_message=system_message, tenant_id=self._tenant_id
            )
        else:
            self._inner.update_prompt(self._ns(session_id) or "", system_prompt, system_message=system_message)

    def append_message(self, session_id: str, message: Mapping[str, Any] | MessageRecord) -> None:
        if self._native:
            self._inner.append_message(session_id, message, tenant_id=self._tenant_id)  # type: ignore[call-arg]
            return
        self._inner.append_message(self._ns(session_id) or "", message)

    def update_messages(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
        *,
        expected_revision: int | None = None,
    ) -> None:
        kwargs = {} if expected_revision is None else {"expected_revision": expected_revision}
        if self._native:
            self._inner.update_messages(session_id, messages, tenant_id=self._tenant_id, **kwargs)
        else:
            self._inner.update_messages(self._ns(session_id) or "", messages, **kwargs)

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        parent_session_id: str | None = None,
    ) -> list[SessionRecord]:
        if self._native:
            return self._inner.list_sessions(  # type: ignore[call-arg]
                limit=limit,
                offset=offset,
                parent_session_id=parent_session_id,
                tenant_id=self._tenant_id,
            )
        prefix = self._prefix()
        if limit <= 0:
            return []
        offset = max(0, offset)
        matches: list[SessionRecord] = []
        cursor = 0
        parent = self._ns(parent_session_id) if parent_session_id else None
        previous = None
        while len(matches) < offset + limit:
            page = self._inner.list_sessions(limit=256, offset=cursor, parent_session_id=parent)
            if not page:
                break
            if page[0].session_id == previous:
                raise RuntimeError("SessionStore.list_sessions did not advance its offset")
            previous = page[0].session_id
            matches.extend(s for s in page if s.session_id.startswith(prefix))
            cursor += len(page)
        return [self._strip_record(s) for s in matches[offset : offset + limit]]

    def delete_session(self, session_id: str) -> bool:
        if self._native:
            return self._inner.delete_session(session_id, tenant_id=self._tenant_id)  # type: ignore[call-arg]
        return self._inner.delete_session(self._ns(session_id) or "")

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 20,
        session_id: str | None = None,
        roles: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if self._native:
            return self._inner.search_messages(  # type: ignore[call-arg]
                query,
                limit=limit,
                session_id=session_id,
                roles=roles,
                tenant_id=self._tenant_id,
            )
        prefix = self._prefix()
        if limit <= 0:
            return []
        # The legacy search API has no offset. Expand the ranked prefix until
        # enough tenant hits are visible or there are no more candidates.
        fetch = max(100, limit)
        while True:
            raw_hits = self._inner.search_messages(
                query,
                limit=fetch,
                session_id=self._ns(session_id) if session_id is not None else None,
                roles=roles,
            )
            if len(raw_hits) < fetch or sum(h.session_id.startswith(prefix) for h in raw_hits) >= limit:
                break
            fetch *= 2
        out: list[SearchHit] = []
        for hit in raw_hits:
            if not hit.session_id.startswith(prefix):
                continue
            out.append(
                SearchHit(
                    session_id=self._unns(hit.session_id),
                    message_index=hit.message_index,
                    role=hit.role,
                    snippet=hit.snippet,
                    score=hit.score,
                    timestamp=hit.timestamp,
                    session_title=hit.session_title,
                    metadata=dict(hit.metadata),
                )
            )
            if len(out) >= limit:
                break
        return out

    def close(self) -> None:
        # Scoped view never closes the shared underlying store
        return
