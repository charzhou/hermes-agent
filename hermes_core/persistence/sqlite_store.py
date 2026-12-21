"""Thread-safe, WAL-enabled SQLite ``SessionStore`` with FTS5 full-text search.

Strictly initialized ONLY when the caller explicitly instantiates
``SQLiteSessionStore(db_path)``. Never touches any default home directory or
reads environment variables.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from hermes_core.persistence.base import (
    MessageRecord,
    SearchHit,
    SessionRecord,
    SessionStore,
    _preview_prefix,
    extract_searchable_text,
    make_snippet,
    normalize_message_dict,
)
from hermes_core.runtime.fast_json import fast_dumps, fast_loads

__all__ = ["SQLiteSessionStore"]

_FTS_OPERATORS = frozenset({"AND", "OR", "NOT"})
_FTS_SPECIAL_RE = re.compile(r'[+{}():"^@/#&|~<>,;!?$=\'\[\]\\]')

# Message keys stored in dedicated SQLite columns rather than ``extra_json``.
# All other message keys (including provider replay sidecars such as
# ``anthropic_content_blocks``, ``google_content_parts``, ``codex_reasoning_items``,
# ``codex_message_items``, ``extra_content``, ``display_kind``, ``api_content``,
# ``reasoning_content``, and ``is_context_summary``) are preserved losslessly in
# ``extra_json``.
_PRIMARY_MESSAGE_KEYS = frozenset({
    "role",
    "content",
    "tool_call_id",
    "tool_calls",
    "name",
    "reasoning",
    "reasoning_details",
    "finish_reason",
    "token_count",
    "timestamp",
    "metadata",
})

_SCHEMA_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    tenant_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL,
    system_prompt TEXT,
    model TEXT,
    parent_session_id TEXT,
    title TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    tool_call_count INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    message_revision INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, session_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL,
    msg_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content_json TEXT,
    searchable_text TEXT NOT NULL DEFAULT '',
    tool_call_id TEXT,
    tool_calls_json TEXT,
    tool_name TEXT,
    reasoning TEXT,
    reasoning_details_json TEXT,
    finish_reason TEXT,
    token_count INTEGER,
    timestamp REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    extra_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (tenant_id, session_id) REFERENCES sessions(tenant_id, session_id) ON DELETE CASCADE
);
"""

_SCHEMA_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_sessions_tenant_updated ON sessions(tenant_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(tenant_id, parent_session_id);
CREATE INDEX IF NOT EXISTS idx_messages_session_order ON messages(tenant_id, session_id, msg_index, id);
"""

_SCHEMA_FTS5_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    searchable_text,
    tool_name,
    content='messages',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, searchable_text, tool_name)
    VALUES (new.id, new.searchable_text, COALESCE(new.tool_name, ''));
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, searchable_text, tool_name)
    VALUES ('delete', old.id, old.searchable_text, COALESCE(old.tool_name, ''));
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, searchable_text, tool_name)
    VALUES ('delete', old.id, old.searchable_text, COALESCE(old.tool_name, ''));
    INSERT INTO messages_fts(rowid, searchable_text, tool_name)
    VALUES (new.id, new.searchable_text, COALESCE(new.tool_name, ''));
END;
"""


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _sanitize_fts5_query(raw_query: str) -> str:
    """Convert arbitrary user search text into a syntax-safe FTS5 MATCH expression."""
    raw = (raw_query or "").replace("\x00", " ").strip()
    if not raw:
        return ""
    tokens = raw.split()
    out: list[str] = []
    for tok in tokens:
        upper = tok.upper()
        if upper in _FTS_OPERATORS and out and out[-1] not in _FTS_OPERATORS:
            out.append(upper)
            continue
        cleaned = _FTS_SPECIAL_RE.sub(" ", tok).strip()
        if not cleaned:
            continue
        for sub in cleaned.split():
            if sub.endswith("*") and len(sub) > 1:
                prefix = sub.rstrip("*")
                if prefix:
                    out.append('"' + prefix.replace('"', '""') + '"*')
            else:
                out.append('"' + sub.replace('"', '""') + '"')
    while out and out[-1] in _FTS_OPERATORS:
        out.pop()
    return " ".join(out)


def _json_dumps(value: Any) -> str:
    return fast_dumps(value)


def _json_loads(raw: str | None, default: Any) -> Any:
    if raw is None:
        return default
    try:
        return fast_loads(raw)
    except (ValueError, TypeError):
        return default


_INSERT_MESSAGE_SQL = """
INSERT INTO messages (
    tenant_id, session_id, msg_index, role, content_json, searchable_text,
    tool_call_id, tool_calls_json, tool_name, reasoning,
    reasoning_details_json, finish_reason, token_count, timestamp,
    metadata_json, extra_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

# The search index duplicates the message body. Only project replay data, in a
# fixed order independent of whether tenant_id/extra_json were added by migration.
_SELECT_MESSAGES_SQL = """
SELECT role, content_json, timestamp, tool_call_id, tool_calls_json, tool_name,
       reasoning, reasoning_details_json, finish_reason, token_count, metadata_json, extra_json
FROM messages WHERE tenant_id = ? AND session_id = ? ORDER BY msg_index ASC, id ASC
"""

_LIST_SESSIONS_SQL = """
SELECT * FROM sessions WHERE tenant_id = ? ORDER BY updated_at DESC LIMIT ? OFFSET ?
"""


def _as_message_mapping(message: Mapping[str, Any] | MessageRecord) -> Mapping[str, Any]:
    if isinstance(message, MessageRecord):
        return normalize_message_dict(message)
    return message


def _build_message_row_tuple(
    session_id: str,
    msg_index: int,
    raw_msg: Mapping[str, Any] | MessageRecord,
    now: float,
    *,
    tenant_id: str = "",
) -> tuple[Any, ...]:
    msg = _as_message_mapping(raw_msg)
    content = msg.get("content")
    searchable = content if isinstance(content, str) else extract_searchable_text(content)
    tool_calls = msg.get("tool_calls")
    tool_name = msg.get("tool_name") or msg.get("name")
    reasoning = msg.get("reasoning")
    reasoning_details = msg.get("reasoning_details")
    raw_ts = msg.get("timestamp")
    ts = now if raw_ts is None else float(raw_ts)
    metadata = msg.get("metadata")
    meta_json = _json_dumps(dict(metadata)) if isinstance(metadata, Mapping) and metadata else "{}"
    extra_fields = {k: v for k, v in msg.items() if k not in _PRIMARY_MESSAGE_KEYS}
    extra_json = _json_dumps(extra_fields) if extra_fields else "{}"
    return (
        tenant_id,
        session_id,
        msg_index,
        str(msg.get("role", "user")),
        _json_dumps(content) if content is not None else None,
        searchable,
        msg.get("tool_call_id"),
        _json_dumps(tool_calls) if tool_calls is not None else None,
        str(tool_name) if tool_name is not None else None,
        str(reasoning) if reasoning is not None else None,
        _json_dumps(reasoning_details) if reasoning_details is not None else None,
        msg.get("finish_reason"),
        msg.get("token_count"),
        ts,
        meta_json,
        extra_json,
    )


def _count_tool_calls(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for msg in messages:
        tc = msg.get("tool_calls")
        if isinstance(tc, list):
            total += len(tc)
    return total


class SQLiteSessionStore(SessionStore):
    """Thread-safe, WAL-enabled SQLite implementation of ``SessionStore``.

    Supports both filesystem paths (``Path`` / ``str``) and ``":memory:"``,
    native multi-tenant ``tenant_id`` isolation, lossless provider replay
    sidecar persistence, and automatic FTS5 full-text indexing via triggers
    with graceful ``LIKE`` fallback.
    """

    _supports_tenant_scoping: bool = True

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self._lock = threading.RLock()
        self._db_path_str = str(db_path)
        self._is_memory = self._db_path_str == ":memory:" or self._db_path_str.startswith("file::memory:")
        if not self._is_memory:
            path = Path(self._db_path_str).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path_str = str(path)

        self._conn = sqlite3.connect(
            self._db_path_str,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._fts5_enabled = False
        self._composite_pk = True
        self._configure_connection(busy_timeout_ms=busy_timeout_ms)

    def _configure_connection(self, *, busy_timeout_ms: int) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute(f"PRAGMA busy_timeout = {max(0, int(busy_timeout_ms))}")
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(_SCHEMA_TABLES_SQL)
            # Serialize column discovery, migration and backfill across workers.
            self._begin()
            try:
                self._migrate_schema()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.executescript(_SCHEMA_INDEXES_SQL)
            try:
                self._conn.executescript(_SCHEMA_FTS5_SQL)
                self._fts5_enabled = True
            except sqlite3.OperationalError:
                self._fts5_enabled = False

    def _migrate_schema(self) -> None:
        """Apply additive migrations for pre-existing databases lacking newer columns."""
        session_info = self._conn.execute("PRAGMA table_info(sessions)").fetchall()
        session_cols = {str(r["name"]) for r in session_info}
        if "tenant_id" not in session_cols:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''")
        if "total_tokens" not in session_cols:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN total_tokens INTEGER NOT NULL DEFAULT 0")
            self._conn.execute("UPDATE sessions SET total_tokens = input_tokens + output_tokens")
        if "message_revision" not in session_cols:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN message_revision INTEGER NOT NULL DEFAULT 0")
        pk_cols = [str(r["name"]) for r in session_info if int(r["pk"]) > 0]
        self._composite_pk = "tenant_id" in pk_cols and "session_id" in pk_cols

        if not self._composite_pk:
            # SQLite requires an exact unique parent key for the two-column
            # foreign key on new message tables, even if session_id is unique.
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_tenant_sid ON sessions(tenant_id, session_id)"
            )

        msg_info = self._conn.execute("PRAGMA table_info(messages)").fetchall()
        msg_cols = {str(r["name"]) for r in msg_info}
        if "tenant_id" not in msg_cols:
            self._conn.execute("ALTER TABLE messages ADD COLUMN tenant_id TEXT NOT NULL DEFAULT ''")
        if "extra_json" not in msg_cols:
            self._conn.execute("ALTER TABLE messages ADD COLUMN extra_json TEXT NOT NULL DEFAULT '{}'")

    @property
    def db_path(self) -> str:
        return self._db_path_str

    @property
    def fts5_enabled(self) -> bool:
        return self._fts5_enabled

    def __enter__(self) -> SQLiteSessionStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SQLiteSessionStore is closed")

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _check_legacy_pk_ownership(self, session_id: str, tenant_id: str) -> None:
        """Guard legacy single-column PK tables against cross-tenant session hijacking."""
        if self._composite_pk:
            return
        row = self._conn.execute(
            "SELECT tenant_id FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is not None and str(row["tenant_id"]) != tenant_id:
            raise PermissionError(f"Session {session_id!r} belongs to another tenant")

    def _row_to_message(self, row: sqlite3.Row) -> dict[str, Any]:
        # Unpack the projection once instead of scanning column names for each field.
        (
            role, content_json, timestamp, tool_call_id, tool_calls_json, tool_name,
            reasoning, reasoning_details_json, finish_reason, token_count, metadata_json, extra_json,
        ) = row
        msg: dict[str, Any] = {
            "role": role,
            "content": _json_loads(content_json, None),
            "timestamp": float(timestamp),
        }
        if tool_call_id is not None:
            msg["tool_call_id"] = tool_call_id
        if tool_calls_json is not None:
            msg["tool_calls"] = _json_loads(tool_calls_json, [])
        if tool_name is not None:
            msg["name"] = tool_name
        if reasoning is not None:
            msg["reasoning"] = reasoning
        if reasoning_details_json is not None:
            msg["reasoning_details"] = _json_loads(reasoning_details_json, None)
        if finish_reason is not None:
            msg["finish_reason"] = finish_reason
        if token_count is not None:
            msg["token_count"] = int(token_count)
        if metadata_json != "{}":
            meta = _json_loads(metadata_json, {})
            if isinstance(meta, dict) and meta:
                msg["metadata"] = meta
        if extra_json and extra_json != "{}":
            extra = _json_loads(extra_json, {})
            if isinstance(extra, dict):
                msg.update(extra)
        return msg

    def _row_to_session(self, row: sqlite3.Row, messages: list[dict[str, Any]]) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"],
            tenant_id=str(row["tenant_id"]) if "tenant_id" in row.keys() else "",
            messages=messages,
            system_prompt=row["system_prompt"],
            model=row["model"],
            parent_session_id=row["parent_session_id"],
            title=row["title"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            metadata=_json_loads(row["metadata_json"], {}),
            input_tokens=int(row["input_tokens"]),
            total_tokens=int(row["total_tokens"]),
            message_revision=int(row["message_revision"]),
            output_tokens=int(row["output_tokens"]),
            cache_read_tokens=int(row["cache_read_tokens"]),
            cache_write_tokens=int(row["cache_write_tokens"]),
            reasoning_tokens=int(row["reasoning_tokens"]),
            tool_call_count=int(row["tool_call_count"]),
        )

    def _insert_message_row(
        self,
        session_id: str,
        msg_index: int,
        msg: Mapping[str, Any] | MessageRecord,
        now: float,
        *,
        tenant_id: str = "",
    ) -> None:
        self._conn.execute(
            _INSERT_MESSAGE_SQL,
            _build_message_row_tuple(session_id, msg_index, msg, now, tenant_id=tenant_id),
        )

    def _insert_message_rows_batch(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
        now: float,
        *,
        tenant_id: str = "",
    ) -> None:
        if not messages:
            return
        rows = [
            _build_message_row_tuple(session_id, idx, m, now, tenant_id=tenant_id)
            for idx, m in enumerate(messages)
        ]
        self._conn.executemany(_INSERT_MESSAGE_SQL, rows)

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
        meta = dict(metadata) if metadata else {}
        meta_json = _json_dumps(meta)
        conflict_cols = "tenant_id, session_id" if self._composite_pk else "session_id"

        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                self._check_legacy_pk_ownership(sid, tenant_id)
                self._conn.execute(
                    f"""
                    INSERT INTO sessions (
                        tenant_id, session_id, system_prompt, model, parent_session_id, title,
                        created_at, updated_at, metadata_json,
                        input_tokens, output_tokens, cache_read_tokens,
                        cache_write_tokens, reasoning_tokens, tool_call_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0)
                    ON CONFLICT({conflict_cols}) DO UPDATE SET
                        system_prompt = COALESCE(excluded.system_prompt, sessions.system_prompt),
                        model = COALESCE(excluded.model, sessions.model),
                        parent_session_id = COALESCE(excluded.parent_session_id, sessions.parent_session_id),
                        title = COALESCE(excluded.title, sessions.title),
                        updated_at = excluded.updated_at,
                        metadata_json = CASE
                            WHEN excluded.metadata_json != '{{}}' THEN excluded.metadata_json
                            ELSE sessions.metadata_json
                        END
                    """,
                    (tenant_id, sid, system_prompt, model, parent_session_id, title, now, now, meta_json),
                )
                row = self._conn.execute(
                    "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, sid),
                ).fetchone()
                msg_rows = self._conn.execute(_SELECT_MESSAGES_SQL, (tenant_id, sid)).fetchall()
                self._conn.execute("COMMIT")
                return self._row_to_session(row, [self._row_to_message(r) for r in msg_rows])
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_session(self, session_id: str, *, tenant_id: str = "") -> SessionRecord | None:
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE tenant_id = ? AND session_id = ?",
                (tenant_id, session_id),
            ).fetchone()
            if row is None:
                return None
            msg_rows = self._conn.execute(_SELECT_MESSAGES_SQL, (tenant_id, session_id)).fetchall()
            messages = [self._row_to_message(r) for r in msg_rows]
            return self._row_to_session(row, messages)

    def add_usage(self, session_id: str, usage: Mapping[str, int], *, tenant_id: str = "") -> None:
        """Count one received model response without replacing the transcript."""
        delta = SessionRecord(session_id=session_id)
        delta.add_usage(usage)
        with self._lock:
            self._ensure_open()
            updated = self._conn.execute(
                """
                UPDATE sessions SET input_tokens=input_tokens+?, output_tokens=output_tokens+?,
                    total_tokens=total_tokens+?, cache_read_tokens=cache_read_tokens+?,
                    cache_write_tokens=cache_write_tokens+?, reasoning_tokens=reasoning_tokens+?, updated_at=?
                WHERE tenant_id=? AND session_id=?
                """,
                (
                    delta.input_tokens,
                    delta.output_tokens,
                    delta.total_tokens,
                    delta.cache_read_tokens,
                    delta.cache_write_tokens,
                    delta.reasoning_tokens,
                    time.time(),
                    tenant_id,
                    session_id,
                ),
            )
            if not updated.rowcount:
                raise KeyError(session_id)

    def update_prompt(
        self,
        session_id: str,
        system_prompt: str,
        *,
        system_message: str | None = None,
        tenant_id: str = "",
    ) -> None:
        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                row = self._conn.execute(
                    "SELECT metadata_json FROM sessions WHERE tenant_id=? AND session_id=?",
                    (tenant_id, session_id),
                ).fetchone()
                if row is None:
                    raise KeyError(session_id)
                metadata = _json_loads(row["metadata_json"], {})
                if system_message is None:
                    metadata.pop("_hermes_system_message", None)
                else:
                    metadata["_hermes_system_message"] = system_message
                self._conn.execute(
                    "UPDATE sessions SET system_prompt=?, metadata_json=?, updated_at=? WHERE tenant_id=? AND session_id=?",
                    (system_prompt, _json_dumps(metadata), time.time(), tenant_id, session_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def save_session(self, record: SessionRecord, *, tenant_id: str | None = None) -> None:
        effective_tenant = record.tenant_id if tenant_id is None else tenant_id
        now = time.time()
        tc_count = record.tool_call_count or _count_tool_calls(record.messages)
        conflict_cols = "tenant_id, session_id" if self._composite_pk else "session_id"

        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                self._check_legacy_pk_ownership(record.session_id, effective_tenant)
                current = self._conn.execute(
                    "SELECT message_revision FROM sessions WHERE tenant_id=? AND session_id=?",
                    (effective_tenant, record.session_id),
                ).fetchone()
                revision = current["message_revision"] if current else 0
                if record.message_revision is not None and record.message_revision != revision:
                    raise RuntimeError("Stale message revision")
                self._conn.execute(
                    f"""
                    INSERT INTO sessions (
                        tenant_id, session_id, system_prompt, model, parent_session_id, title,
                        created_at, updated_at, metadata_json,
                        input_tokens, output_tokens, cache_read_tokens,
                        cache_write_tokens, reasoning_tokens, tool_call_count, total_tokens, message_revision
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT({conflict_cols}) DO UPDATE SET
                        system_prompt = excluded.system_prompt,
                        model = excluded.model,
                        parent_session_id = excluded.parent_session_id,
                        title = excluded.title,
                        updated_at = excluded.updated_at,
                        metadata_json = excluded.metadata_json,
                        input_tokens = excluded.input_tokens,
                        output_tokens = excluded.output_tokens,
                        cache_read_tokens = excluded.cache_read_tokens,
                        cache_write_tokens = excluded.cache_write_tokens,
                        reasoning_tokens = excluded.reasoning_tokens,
                        total_tokens = excluded.total_tokens,
                        message_revision = excluded.message_revision,
                        tool_call_count = excluded.tool_call_count
                    """,
                    (
                        effective_tenant,
                        record.session_id,
                        record.system_prompt,
                        record.model,
                        record.parent_session_id,
                        record.title,
                        record.created_at,
                        now,
                        _json_dumps(record.metadata),
                        record.input_tokens,
                        record.output_tokens,
                        record.cache_read_tokens,
                        record.cache_write_tokens,
                        record.reasoning_tokens,
                        tc_count,
                        record.total_tokens or record.input_tokens + record.output_tokens,
                        revision + 1,
                    ),
                )
                self._conn.execute(
                    "DELETE FROM messages WHERE tenant_id = ? AND session_id = ?",
                    (effective_tenant, record.session_id),
                )
                self._insert_message_rows_batch(
                    record.session_id,
                    record.messages,
                    now,
                    tenant_id=effective_tenant,
                )
                self._conn.execute("COMMIT")
                record.message_revision = revision + 1
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def append_message(
        self,
        session_id: str,
        message: Mapping[str, Any] | MessageRecord,
        *,
        tenant_id: str = "",
    ) -> None:
        msg = _as_message_mapping(message)
        now = time.time()
        added_tools = len(msg["tool_calls"]) if isinstance(msg.get("tool_calls"), list) else 0
        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                self._check_legacy_pk_ownership(session_id, tenant_id)
                exists = self._conn.execute(
                    "SELECT 1 FROM sessions WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, session_id),
                ).fetchone()
                if exists is None:
                    self._conn.execute(
                        "INSERT INTO sessions (tenant_id, session_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                        (tenant_id, session_id, now, now),
                    )
                next_idx_row = self._conn.execute(
                    "SELECT COALESCE(MAX(msg_index), -1) + 1 AS nxt FROM messages WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, session_id),
                ).fetchone()
                next_idx = int(next_idx_row["nxt"])
                self._insert_message_row(session_id, next_idx, msg, now, tenant_id=tenant_id)
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET updated_at = ?, message_revision = message_revision + 1, tool_call_count = tool_call_count + ?
                    WHERE tenant_id = ? AND session_id = ?
                    """,
                    (now, added_tools, tenant_id, session_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def update_messages(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
        *,
        tenant_id: str = "",
        expected_revision: int | None = None,
    ) -> None:
        msg_mappings = [_as_message_mapping(m) for m in messages]
        now = time.time()
        tc_count = _count_tool_calls(msg_mappings)
        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                self._check_legacy_pk_ownership(session_id, tenant_id)
                exists = self._conn.execute(
                    "SELECT message_revision FROM sessions WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, session_id),
                ).fetchone()
                if expected_revision is not None and (
                    exists is None or exists["message_revision"] != expected_revision
                ):
                    raise RuntimeError("Stale message revision")
                if exists is None:
                    self._conn.execute(
                        "INSERT INTO sessions (tenant_id, session_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                        (tenant_id, session_id, now, now),
                    )
                self._conn.execute(
                    "DELETE FROM messages WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, session_id),
                )
                self._insert_message_rows_batch(session_id, msg_mappings, now, tenant_id=tenant_id)
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ?, message_revision = message_revision + 1, tool_call_count = ? WHERE tenant_id = ? AND session_id = ?",
                    (now, tc_count, tenant_id, session_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        parent_session_id: str | None = None,
        tenant_id: str = "",
    ) -> list[SessionRecord]:
        with self._lock:
            self._ensure_open()
            if parent_session_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM sessions
                    WHERE tenant_id = ? AND parent_session_id = ?
                    ORDER BY updated_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (tenant_id, parent_session_id, max(0, limit), max(0, offset)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    _LIST_SESSIONS_SQL,
                    (tenant_id, max(0, limit), max(0, offset)),
                ).fetchall()

            results: list[SessionRecord] = []
            for row in rows:
                msg_rows = self._conn.execute(_SELECT_MESSAGES_SQL, (tenant_id, row["session_id"])).fetchall()
                results.append(self._row_to_session(row, [self._row_to_message(r) for r in msg_rows]))
            return results

    def _list_session_previews(self, limit: int, tenant_id: str) -> list[tuple[SessionRecord, int]]:
        with self._lock:
            self._ensure_open()
            # The count and the preview must see the same snapshot across writers.
            # Use a read transaction, never reserve the database for writing.
            self._conn.execute("BEGIN")
            try:
                rows = self._conn.execute(_LIST_SESSIONS_SQL, (tenant_id, limit, 0)).fetchall()
                results = []
                for row in rows:
                    key = (tenant_id, row["session_id"])
                    count = self._conn.execute(
                        "SELECT COUNT(*) FROM messages WHERE tenant_id=? AND session_id=?", key,
                    ).fetchone()[0]
                    with closing(self._conn.execute(_SELECT_MESSAGES_SQL, key)) as cursor:
                        prefix = _preview_prefix(self._row_to_message(r) for r in cursor)
                    results.append((self._row_to_session(row, prefix), count))
                self._conn.execute("COMMIT")
                return results
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def delete_session(self, session_id: str, *, tenant_id: str = "") -> bool:
        with self._lock:
            self._ensure_open()
            self._begin()
            try:
                cur = self._conn.execute(
                    "DELETE FROM sessions WHERE tenant_id = ? AND session_id = ?",
                    (tenant_id, session_id),
                )
                self._conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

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

        with self._lock:
            self._ensure_open()
            if self._fts5_enabled:
                fts_expr = _sanitize_fts5_query(cleaned)
                if fts_expr:
                    try:
                        hits = self._search_fts5(
                            fts_expr,
                            cleaned,
                            limit=limit,
                            session_id=session_id,
                            roles=roles,
                            tenant_id=tenant_id,
                        )
                        if hits:
                            return hits
                    except (sqlite3.OperationalError, ValueError):
                        pass
            return self._search_like(
                cleaned,
                limit=limit,
                session_id=session_id,
                roles=roles,
                tenant_id=tenant_id,
            )

    def _search_fts5(
        self,
        fts_expr: str,
        raw_query: str,
        *,
        limit: int,
        session_id: str | None,
        roles: Sequence[str] | None,
        tenant_id: str = "",
    ) -> list[SearchHit]:
        where_clauses = ["messages_fts MATCH ?", "m.tenant_id = ?"]
        params: list[Any] = [fts_expr, tenant_id]
        if session_id is not None:
            where_clauses.append("m.session_id = ?")
            params.append(session_id)
        if roles:
            placeholders = ", ".join("?" for _ in roles)
            where_clauses.append(f"m.role IN ({placeholders})")
            params.extend(roles)
        params.append(max(1, int(limit)))

        sql = f"""
            SELECT
                m.session_id,
                m.msg_index,
                m.role,
                m.searchable_text,
                m.tool_name,
                m.timestamp,
                s.title AS session_title,
                -bm25(messages_fts) AS score,
                snippet(messages_fts, 0, '', '', '...', 32) AS fts_snippet
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            JOIN sessions s ON s.tenant_id = m.tenant_id AND s.session_id = m.session_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY bm25(messages_fts) ASC, m.timestamp DESC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        hits: list[SearchHit] = []
        for row in rows:
            snippet = row["fts_snippet"] or make_snippet(row["searchable_text"] or row["tool_name"] or "", raw_query)
            hits.append(
                SearchHit(
                    session_id=row["session_id"],
                    message_index=int(row["msg_index"]),
                    role=row["role"],
                    snippet=snippet,
                    score=float(row["score"]),
                    timestamp=float(row["timestamp"]),
                    session_title=row["session_title"],
                    metadata={"tool_name": row["tool_name"]} if row["tool_name"] else {},
                )
            )
        return hits

    def _search_like(
        self,
        raw_query: str,
        *,
        limit: int,
        session_id: str | None,
        roles: Sequence[str] | None,
        tenant_id: str = "",
    ) -> list[SearchHit]:
        pattern = f"%{_escape_like(raw_query)}%"
        where_clauses = [
            "m.tenant_id = ?",
            "(m.searchable_text LIKE ? ESCAPE '\\' OR COALESCE(m.tool_name, '') LIKE ? ESCAPE '\\')",
        ]
        params: list[Any] = [tenant_id, pattern, pattern]
        if session_id is not None:
            where_clauses.append("m.session_id = ?")
            params.append(session_id)
        if roles:
            placeholders = ", ".join("?" for _ in roles)
            where_clauses.append(f"m.role IN ({placeholders})")
            params.extend(roles)
        params.append(max(1, int(limit)))

        sql = f"""
            SELECT
                m.session_id,
                m.msg_index,
                m.role,
                m.searchable_text,
                m.tool_name,
                m.timestamp,
                s.title AS session_title
            FROM messages m
            JOIN sessions s ON s.tenant_id = m.tenant_id AND s.session_id = m.session_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY m.timestamp DESC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        return [
            SearchHit(
                session_id=row["session_id"],
                message_index=int(row["msg_index"]),
                role=row["role"],
                snippet=make_snippet(row["searchable_text"] or row["tool_name"] or "", raw_query),
                score=1.0,
                timestamp=float(row["timestamp"]),
                session_title=row["session_title"],
                metadata={"tool_name": row["tool_name"]} if row["tool_name"] else {},
            )
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()
