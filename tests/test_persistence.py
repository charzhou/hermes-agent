"""Persistence, memory, and skill-source tests for ``hermes_core.persistence``."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hermes_core.persistence import (
    DirectorySkillSource,
    InMemoryMemoryStore,
    InMemorySessionStore,
    InMemorySkillSource,
    MessageRecord,
    ScopedSessionStore,
    SkillDocument,
    SQLiteSessionStore,
    parse_skill_frontmatter,
    render_skill_markdown,
)


class TestInMemorySessionStore:
    def test_crud_and_search_and_isolation(self) -> None:
        store_a = InMemorySessionStore()
        store_b = InMemorySessionStore()

        rec = store_a.create_session("s1", model="gpt-4o", title="Auth Debug", metadata={"tenant": "acme"})
        assert rec.session_id == "s1"
        assert store_b.get_session("s1") is None

        store_a.append_message("s1", {"role": "user", "content": "Investigate OAuth token refresh bug"})
        store_a.append_message(
            "s1",
            MessageRecord(
                role="assistant",
                content="Checking token handler",
                tool_calls=[{"id": "tc_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            ),
        )
        store_a.append_message("s1", {"role": "tool", "tool_call_id": "tc_1", "name": "read_file", "content": "refresh_token_ttl=3600"})

        loaded = store_a.get_session("s1")
        assert loaded is not None
        assert len(loaded.messages) == 3
        assert loaded.tool_call_count == 1
        assert loaded.metadata == {"tenant": "acme"}

        # Returned snapshots must be detached from internal state
        loaded.messages.append({"role": "user", "content": "mutated-outside"})
        assert len(store_a.get_session("s1").messages) == 3  # type: ignore[union-attr]

        hits = store_a.search_messages("refresh_token_ttl")
        assert len(hits) == 1
        assert hits[0].session_id == "s1"
        assert hits[0].role == "tool"

        # Role filtering
        assert store_a.search_messages("refresh_token_ttl", roles=["user"]) == []

        # Replace messages (compaction path)
        store_a.update_messages("s1", [{"role": "user", "content": "compacted summary"}])
        after = store_a.get_session("s1")
        assert after is not None and len(after.messages) == 1
        assert store_a.search_messages("refresh_token_ttl") == []
        assert len(store_a.search_messages("compacted")) == 1

        # Parent filtering and deletion
        store_a.create_session("child-1", parent_session_id="s1")
        children = store_a.list_sessions(parent_session_id="s1")
        assert [c.session_id for c in children] == ["child-1"]
        assert store_a.delete_session("s1") is True
        assert store_a.delete_session("s1") is False
        assert store_a.get_session("s1") is None


class TestInMemoryMemoryStore:
    def test_crud_namespaces_search_and_prompt_render(self) -> None:
        store = InMemoryMemoryStore({"project": "hermes-core"})
        assert store.read("project") is not None
        assert store.read("project").content == "hermes-core"  # type: ignore[union-attr]

        store.append("project", "python 3.14 sdk")
        assert store.read("project").content == "hermes-core\npython 3.14 sdk"  # type: ignore[union-attr]

        store.write("prefs", "prefers concise tables", namespace="user", metadata={"source": "explicit"})
        assert store.read("prefs", namespace="memory") is None
        assert store.read("prefs", namespace="user").metadata == {"source": "explicit"}  # type: ignore[union-attr]

        assert len(store.list_entries(namespace="user")) == 1
        assert len(store.list_entries()) == 2

        hits = store.search("concise tables")
        assert len(hits) == 1 and hits[0].key == "prefs"
        assert store.search("concise tables", namespace="memory") == []

        rendered = store.render_for_prompt(max_chars=1000)
        assert "### memory" in rendered
        assert "### user" in rendered
        assert "hermes-core" in rendered

        truncated = store.render_for_prompt(max_chars=40)
        assert len(truncated) <= 40

        assert store.delete("project") is True
        assert store.delete("project") is False


class TestSkillSources:
    def test_in_memory_skill_source(self) -> None:
        doc = SkillDocument(
            name="deploy-k8s",
            description="Deploy to Kubernetes safely",
            content="# Steps\n1. Apply manifests",
            category="ops",
            tags=("k8s", "deploy"),
            files={"references/checklist.md": "Verify readiness probes."},
        )
        src = InMemorySkillSource([doc])
        assert [s.name for s in src.list_skills()] == ["deploy-k8s"]
        assert [s.name for s in src.list_skills(category="ops")] == ["deploy-k8s"]
        assert src.list_skills(category="other") == []
        assert src.get_skill_file("deploy-k8s", "references/checklist.md") == "Verify readiness probes."

        src.save_skill(SkillDocument(name="sql-audit", description="Audit SQL", content="Check indexes", category="db"))
        assert src.get_skill("sql-audit") is not None
        assert src.delete_skill("sql-audit") is True
        assert src.delete_skill("sql-audit") is False

    def test_directory_skill_source_explicit_dirs_only_and_security(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "skills_a"
        dir_b = tmp_path / "skills_b"
        writable = tmp_path / "writable_skills"
        outside_secret = tmp_path / "secret.txt"
        outside_secret.write_text("TOP_SECRET_DATA", encoding="utf-8")

        # Skill in dir_a (takes precedence over dir_b for same name)
        s1 = dir_a / "devops" / "k8s-rollout"
        (s1 / "references").mkdir(parents=True)
        (s1 / "SKILL.md").write_text(
            "---\nname: k8s-rollout\ndescription: Primary rollout guide\ntags: [k8s, prod]\n---\n\nUse canary.\n",
            encoding="utf-8",
        )
        (s1 / "references" / "runbook.md").write_text("Rollback via kubectl rollout undo.", encoding="utf-8")
        # Excluded dir must never be scanned
        ignored = dir_a / "node_modules" / "evil-skill"
        ignored.mkdir(parents=True)
        (ignored / "SKILL.md").write_text("---\nname: evil-skill\ndescription: bad\n---\n\nno", encoding="utf-8")

        # Duplicate name in dir_b + distinct skill in dir_b
        s_dup = dir_b / "k8s-rollout"
        s_dup.mkdir(parents=True)
        (s_dup / "SKILL.md").write_text("---\nname: k8s-rollout\ndescription: Shadowed\n---\n\nOld", encoding="utf-8")
        s2 = dir_b / "python-perf"
        s2.mkdir(parents=True)
        (s2 / "SKILL.md").write_text("---\nname: python-perf\ndescription: Profile first\n---\n\nUse cProfile.", encoding="utf-8")

        # Read-only source rejects writes
        ro_src = DirectorySkillSource([dir_a, dir_b])
        listed = ro_src.list_skills()
        names = [s.name for s in listed]
        assert names == ["python-perf", "k8s-rollout"]
        assert "evil-skill" not in names

        full = ro_src.get_skill("k8s-rollout")
        assert full is not None
        assert full.description == "Primary rollout guide"
        assert full.category == "devops"
        assert full.tags == ("k8s", "prod")
        assert "references/runbook.md" in full.files

        # Path traversal blocked on get_skill and get_skill_file
        assert ro_src.get_skill("../secret.txt") is None
        assert ro_src.get_skill_file("k8s-rollout", "../../../secret.txt") is None
        assert ro_src.get_skill_file("k8s-rollout", str(outside_secret)) is None

        # Symlink escape blocked
        escape_link = s1 / "references" / "escape.md"
        escape_link.symlink_to(outside_secret)
        assert ro_src.get_skill_file("k8s-rollout", "references/escape.md") is None

        with pytest.raises(PermissionError):
            ro_src.save_skill(SkillDocument(name="new-one", description="d", content="c"))
        with pytest.raises(PermissionError):
            ro_src.delete_skill("k8s-rollout")

        # Writable source writes ONLY into writable_dir and overrides read dirs
        rw_src = DirectorySkillSource([dir_a, dir_b], writable_dir=writable)
        rw_src.save_skill(
            SkillDocument(
                name="custom-skill",
                description="Enterprise SOP",
                content="Always check audit logs.",
                category="security",
                tags=("soc2",),
                files={"references/notes.md": "Keep 90 days."},
            )
        )
        saved = rw_src.get_skill("custom-skill")
        assert saved is not None
        assert saved.description == "Enterprise SOP"
        assert rw_src.get_skill_file("custom-skill", "references/notes.md") == "Keep 90 days."
        assert (writable / "security" / "custom-skill" / "SKILL.md").is_file()

        # Unsafe skill name or support file traversal rejected
        with pytest.raises(ValueError):
            rw_src.save_skill(SkillDocument(name="../escape", description="x", content="y"))
        with pytest.raises(ValueError):
            rw_src.save_skill(
                SkillDocument(name="ok-name", description="x", content="y", files={"../../pwn.txt": "bad"})
            )

        assert rw_src.delete_skill("custom-skill") is True
        assert rw_src.get_skill("custom-skill") is None

    def test_frontmatter_round_trip(self) -> None:
        doc = SkillDocument(
            name="demo",
            description="Demo skill",
            content="# Heading\nBody text.",
            category="cat",
            tags=("a", "b"),
            version="1.2.0",
        )
        md = render_skill_markdown(doc)
        fm, body = parse_skill_frontmatter(md)
        assert fm["name"] == "demo"
        assert fm["version"] == "1.2.0"
        assert "# Heading" in body


class TestSQLiteSessionStore:
    def test_crud_wal_fts5_search_and_reopen(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sub" / "sessions.db"
        with SQLiteSessionStore(db_path) as store:
            assert db_path.is_file()
            assert store.fts5_enabled is True

            # Verify WAL journal mode is active
            with sqlite3.connect(db_path) as raw:
                mode = raw.execute("PRAGMA journal_mode").fetchone()[0]
                assert str(mode).lower() == "wal"

            store.create_session(
                "sess-1",
                model="claude-sonnet-4-6",
                system_prompt="You are an enterprise SRE.",
                title="Incident 42",
                metadata={"env": "prod"},
            )
            store.append_message("sess-1", {"role": "user", "content": "Kubernetes pod CrashLoopBackOff in payments"})
            store.append_message(
                "sess-1",
                {
                    "role": "assistant",
                    "content": "Inspecting deployment logs",
                    "reasoning": "check OOMKilled first",
                    "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
                },
            )
            store.append_message(
                "sess-1",
                {"role": "tool", "tool_call_id": "tc1", "name": "terminal", "content": "OOMKilled exit code 137"},
            )

            # FTS5 full-text search (including porter stemming & punctuation safety)
            hits = store.search_messages("CrashLoopBackOff")
            assert len(hits) == 1
            assert hits[0].session_id == "sess-1"
            assert hits[0].session_title == "Incident 42"

            # Punctuation / FTS5 syntax chars must not crash
            special_hits = store.search_messages('OOMKilled: (exit) "137" OR')
            assert len(special_hits) >= 1

            # Role filter
            assert store.search_messages("OOMKilled", roles=["user"]) == []
            assert len(store.search_messages("OOMKilled", roles=["tool"])) == 1

            # Compaction update_messages must keep FTS5 index synchronized (delete trigger!)
            store.update_messages("sess-1", [{"role": "user", "content": "Resolved memory limit"}])
            assert store.search_messages("CrashLoopBackOff") == []
            assert len(store.search_messages("Resolved")) == 1

            # Save session updates accounting & metadata
            rec = store.get_session("sess-1")
            assert rec is not None
            rec.input_tokens = 1200
            rec.output_tokens = 300
            rec.cache_read_tokens = 900
            store.save_session(rec)

        # Reopen fresh connection and verify persistence
        with SQLiteSessionStore(db_path) as reopened:
            rec = reopened.get_session("sess-1")
            assert rec is not None
            assert rec.input_tokens == 1200
            assert rec.cache_read_tokens == 900
            assert rec.system_prompt == "You are an enterprise SRE."
            assert len(rec.messages) == 1

            assert reopened.delete_session("sess-1") is True
            assert reopened.get_session("sess-1") is None
            assert reopened.search_messages("Resolved") == []

    def test_thread_safety_concurrent_writes_and_searches(self, tmp_path: Path) -> None:
        db_path = tmp_path / "concurrent.db"
        store = SQLiteSessionStore(db_path)
        errors: list[BaseException] = []

        def _worker(worker_id: int) -> None:
            try:
                sid = f"tenant-{worker_id}"
                store.create_session(sid, title=f"Worker {worker_id}")
                for i in range(15):
                    store.append_message(
                        sid,
                        {"role": "user", "content": f"worker_{worker_id} unique_token_{worker_id}_{i}"},
                    )
                    if i % 5 == 0:
                        store.search_messages(f"unique_token_{worker_id}_{i}", session_id=sid)
            except BaseException as exc:
                errors.append(exc)

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(_worker, i) for i in range(8)]
                for f in futures:
                    f.result()
            assert not errors
            sessions = store.list_sessions(limit=50)
            assert len(sessions) == 8
            for i in range(8):
                rec = store.get_session(f"tenant-{i}")
                assert rec is not None and len(rec.messages) == 15
                hits = store.search_messages(f"unique_token_{i}_14")
                assert len(hits) == 1 and hits[0].session_id == f"tenant-{i}"
        finally:
            store.close()
            with pytest.raises(RuntimeError):
                store.get_session("tenant-0")


class TestPhase4PersistenceRegressions:
    """Regression suite for Phase 4 persistence & skill-source findings (#51/#53/#55)."""

    def test_sqlite_and_scoped_store_strict_tenant_isolation_and_non_destructive_upsert(
        self,
        tmp_path: Path,
    ) -> None:
        # SEC-C1 + SEC-M3:
        # - Shared SQLiteSessionStore scoped by ScopedSessionStore enforces zero cross-tenant bleed
        # - Duplicate create_session uses ON CONFLICT DO UPDATE (never cascade-wipes messages!)
        db_path = tmp_path / "shared_tenants.db"
        with SQLiteSessionStore(db_path) as raw_store:
            store_a = ScopedSessionStore(raw_store, tenant_id="tenant-a")
            store_b = ScopedSessionStore(raw_store, tenant_id="tenant-b")

            store_a.create_session("shared-sid", model="gpt-4o", title="Tenant A Secret")
            store_a.append_message("shared-sid", {"role": "user", "content": "CONFIDENTIAL_ALPHA_999"})

            # SEC-M3: Calling create_session again MUST NOT cascade-wipe existing messages!
            store_a.create_session("shared-sid", model="gpt-4o", title="Updated Title")
            rec_a = store_a.get_session("shared-sid")
            assert rec_a is not None
            assert len(rec_a.messages) == 1
            assert rec_a.messages[0]["content"] == "CONFIDENTIAL_ALPHA_999"

            # SEC-C1: Tenant B cannot get, search, list, or delete Tenant A's session!
            assert store_b.get_session("shared-sid") is None
            assert store_b.list_sessions() == []
            assert store_b.search_messages("CONFIDENTIAL_ALPHA_999") == []
            assert store_b.delete_session("shared-sid") is False

            # Even creating a session with the SAME session_id on Tenant B is isolated from Tenant A!
            store_b.create_session("shared-sid", model="gpt-4o", title="Tenant B Own")
            store_b.append_message("shared-sid", {"role": "user", "content": "BETA_DATA_111"})
            assert store_b.get_session("shared-sid").messages[0]["content"] == "BETA_DATA_111"  # type: ignore[union-attr]
            assert store_a.get_session("shared-sid").messages[0]["content"] == "CONFIDENTIAL_ALPHA_999"  # type: ignore[union-attr]
            assert len(store_a.search_messages("BETA_DATA_111")) == 0
            assert len(store_b.search_messages("CONFIDENTIAL_ALPHA_999")) == 0

        # Also verify ScopedSessionStore on InMemorySessionStore
        mem_raw = InMemorySessionStore()
        mem_a = ScopedSessionStore(mem_raw, tenant_id="ta")
        mem_b = ScopedSessionStore(mem_raw, tenant_id="tb")
        mem_a.create_session("s1")
        mem_a.append_message("s1", {"role": "user", "content": "SECRET_MEM_A"})
        assert mem_b.get_session("s1") is None
        assert mem_b.search_messages("SECRET_MEM_A") == []

    def test_sqlite_provider_sidecar_roundtrip_timestamp_none_and_nul_fts5(self, tmp_path: Path) -> None:
        # LOGIC-H2 + LOGIC-L3:
        # - Provider replay sidecars survive SQLite round-trip across reopen
        # - timestamp=None handled cleanly without TypeError
        # - Embedded NUL byte in FTS5 query never raises OperationalError
        db_path = tmp_path / "sidecars.db"
        rich_msg = {
            "role": "assistant",
            "content": "Checking files",
            "reasoning": "deep thought",
            "reasoning_content": "deep thought raw",
            "anthropic_content_blocks": [
                {"type": "thinking", "thinking": "deep thought", "signature": "sig_123"},
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}},
            ],
            "google_content_parts": [
                {"text": "deep thought", "thought": True, "thought_signature": "gts_sig_abc"},
                {"function_call": {"id": "tu_1", "name": "read_file", "args": {"path": "a.py"}}},
            ],
            "codex_reasoning_items": [{"type": "reasoning", "id": "rs_1"}],
            "codex_message_items": [{"type": "message", "id": "msg_1"}],
            "extra_content": {"google": {"thought_signature": "gts_1"}},
            "display_kind": "steer",
            "api_content": "override content",
            "is_context_summary": True,
            "tool_calls": [
                {"id": "tu_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
            ],
        }
        with SQLiteSessionStore(db_path) as store:
            store.create_session("s-rich", model="claude-sonnet-4-6")
            store.append_message("s-rich", rich_msg)
            store.append_message("s-rich", MessageRecord(role="user", content="null ts msg", timestamp=None))

            # LOGIC-L3: NUL byte in FTS5 search never crashes
            hits = store.search_messages("Checking\x00files")
            assert isinstance(hits, list)

        with SQLiteSessionStore(db_path) as reopened:
            rec = reopened.get_session("s-rich")
            assert rec is not None and len(rec.messages) == 2
            m0 = rec.messages[0]
            assert m0["anthropic_content_blocks"] == rich_msg["anthropic_content_blocks"]
            assert m0["google_content_parts"] == rich_msg["google_content_parts"]
            assert m0["codex_reasoning_items"] == rich_msg["codex_reasoning_items"]
            assert m0["codex_message_items"] == rich_msg["codex_message_items"]
            assert m0["extra_content"] == rich_msg["extra_content"]
            assert m0["display_kind"] == "steer"
            assert m0["api_content"] == "override content"
            assert m0["reasoning_content"] == "deep thought raw"
            assert m0["is_context_summary"] is True

    def test_directory_skill_source_blocks_read_and_write_symlink_escapes(self, tmp_path: Path) -> None:
        # SEC-H5: Symlink SKILL.md / symlink dir / symlink write target escaping root are blocked!
        skills_root = tmp_path / "skills"
        writable_root = tmp_path / "writable"
        skills_root.mkdir()
        writable_root.mkdir()

        outside_secret = tmp_path / "outside_secret.txt"
        outside_secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        (outside_dir / "SKILL.md").write_text("---\nname: escaped-dir\ndescription: x\n---\n\nLEAKED", encoding="utf-8")

        # 1. Symlinked SKILL.md pointing outside root must NOT be read or listed
        sym_skill_dir = skills_root / "sym-skill"
        sym_skill_dir.mkdir()
        (sym_skill_dir / "SKILL.md").symlink_to(outside_secret)

        # 2. Symlinked directory pointing outside root must NOT be traversed
        (skills_root / "escaped-dir").symlink_to(outside_dir)

        src = DirectorySkillSource([skills_root], writable_dir=writable_root)
        assert src.get_skill("sym-skill") is None
        assert src.get_skill("escaped-dir") is None
        assert src.list_skills() == []

        # 3. Symlinked target inside writable_dir must fail closed and NEVER overwrite outside file!
        victim_file = tmp_path / "victim.txt"
        victim_file.write_text("ORIGINAL_INTACT", encoding="utf-8")
        evil_target_dir = writable_root / "evil-write"
        evil_target_dir.mkdir()
        (evil_target_dir / "SKILL.md").symlink_to(victim_file)

        with pytest.raises((PermissionError, ValueError)):
            src.save_skill(SkillDocument(name="evil-write", description="d", content="OVERWRITTEN"))
        assert victim_file.read_text(encoding="utf-8") == "ORIGINAL_INTACT"

        # 4. Symlinked parent skill directory inside writable_dir pointing outside must fail closed!
        (writable_root / "evil-dir").symlink_to(outside_dir)
        with pytest.raises((PermissionError, ValueError)):
            src.save_skill(SkillDocument(name="evil-dir", description="d", content="OVERWRITTEN"))

