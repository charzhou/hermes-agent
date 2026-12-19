"""Persistence interfaces and default store implementations for ``hermes-core``.

Modules:
- ``base``: Re-exported storage ABCs, data models, and serialization/frontmatter helpers.
- ``memory_store``: Thread-safe ``InMemorySessionStore``, ``InMemoryMemoryStore``,
  ``InMemorySkillSource``, and explicit-directory ``DirectorySkillSource``.
- ``sqlite_store``: Thread-safe, WAL-enabled ``SQLiteSessionStore`` with FTS5 search.
"""

from __future__ import annotations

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
    extract_searchable_text,
    make_snippet,
    normalize_message_dict,
    parse_skill_frontmatter,
    parse_tags,
    render_skill_markdown,
)
from hermes_core.persistence.memory_store import (
    EXCLUDED_SKILL_DIRS,
    SKILL_SUPPORT_DIRS,
    DirectorySkillSource,
    InMemoryMemoryStore,
    InMemorySessionStore,
    InMemorySkillSource,
)
from hermes_core.persistence.sqlite_store import SQLiteSessionStore

__all__ = [
    "DirectorySkillSource",
    "EXCLUDED_SKILL_DIRS",
    "InMemoryMemoryStore",
    "InMemorySessionStore",
    "InMemorySkillSource",
    "MemoryEntry",
    "MemoryStore",
    "MessageRecord",
    "SKILL_SUPPORT_DIRS",
    "SQLiteSessionStore",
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
