"""Internal projection for browsing sessions without loading full transcripts."""

from __future__ import annotations

from hermes_core.persistence.base import ScopedSessionStore, SessionRecord, SessionStore
from hermes_core.persistence.memory_store import InMemorySessionStore
from hermes_core.persistence.sqlite_store import SQLiteSessionStore

_SCOPED_LIST = ScopedSessionStore.list_sessions
_MEMORY_LIST = InMemorySessionStore.list_sessions
_SQLITE_LIST = SQLiteSessionStore.list_sessions


def session_previews(store: SessionStore, limit: int) -> list[tuple[SessionRecord, int | None]]:
    """Return preview candidates and full counts, or full records with deferred counts.

    Only optimize unmodified built-in stores. A user-defined listing may enforce
    additional access control, including within a tenant.
    """
    backend = store
    tenant = ""
    if (
        type(store) is ScopedSessionStore
        and store._native
        and "list_sessions" not in vars(store)
        and ScopedSessionStore.list_sessions is _SCOPED_LIST
    ):
        backend, tenant = store._inner, store._tenant_id
    if (
        (type(backend) is InMemorySessionStore and InMemorySessionStore.list_sessions is _MEMORY_LIST)
        or (type(backend) is SQLiteSessionStore and SQLiteSessionStore.list_sessions is _SQLITE_LIST)
    ) and "list_sessions" not in vars(backend):
        return backend._list_session_previews(limit, tenant)
    return [(record, None) for record in store.list_sessions(limit=limit)]
