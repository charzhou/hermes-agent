"""Local office desktop agent harness example for ``hermes-core``.

Demonstrates a complete, self-contained, **offline-runnable** Python 3.14 desktop
agent harness with zero network calls or ambient environment reads:

- Workspace-scoped :class:`LocalTerminalBackend` (isolated ``HOME``, clean minimal
  environment, per-instance :class:`ProcessRegistry`).
- Durable :class:`SQLiteSessionStore` (WAL + FTS5 full-text search) and writable
  :class:`DirectorySkillSource` storing distilled ``SKILL.md`` files on disk.
- :class:`ApprovalConfig` in ``mode="smart"`` backed by
  ``auxiliary_providers={"smart_approval": ...}`` plus a fallback human
  ``approval_handler`` callback (exercising both automatic ``APPROVE`` and
  ``ESCALATE`` -> human review).
- Runtime hot-reconfiguration via :meth:`AIAgent.reconfigure` switching both the
  primary model and approval mode (``smart`` -> ``ask``) mid-session while
  preserving conversation history and keeping the system prompt byte-stable.
- Automatic post-session skill distillation via :class:`SkillCuratorConfig`
  (``enabled=True``, ``auto_on_session_end=True``, ``auto_apply=True``,
  ``min_tool_calls=1``) gated by ``curator_review_handler``, followed by live
  verification that :class:`DirectorySkillSource` loads the saved ``SKILL.md``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ApprovalConfig,
    ApprovalDecision,
    ApprovalRequest,
    DirectorySkillSource,
    HookRegistry,
    InMemoryMemoryStore,
    LLMClient,
    LLMResponse,
    LocalTerminalBackend,
    ProcessRegistry,
    ProviderConfig,
    SkillCurationProposal,
    SkillCuratorConfig,
    SQLiteSessionStore,
    TerminalConfig,
    ToolCall,
    UsageInfo,
)


class _OfficePrimaryClientV1(LLMClient):
    """Deterministic v1 model: runs two workspace cleanup commands during Turn 1."""

    def __init__(self) -> None:
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "office-mock"

    @property
    def model(self) -> str:
        return "office-main-v1"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._step += 1
        if self._step == 1:
            # Flagged as recursive delete; guardian APPROVEs temporary cache cleanup automatically.
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_term_cache_1",
                        name="terminal",
                        arguments=json.dumps({"command": "rm -rf ./stale-cache && mkdir -p ./stale-cache"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=140, completion_tokens=24, total_tokens=164),
                model=self.model,
            )
        if self._step == 2:
            # Flagged as recursive delete on quarterly archive; guardian ESCALATEs to human callback.
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_term_archive_2",
                        name="terminal",
                        arguments=json.dumps({"command": "rm -rf ./q1-draft-export && echo archive-cleaned"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=210, completion_tokens=26, total_tokens=236),
                model=self.model,
            )

        reply = (
            "Turn 1 complete on office-main-v1: refreshed ./stale-cache (smart-approved) "
            "and cleaned ./q1-draft-export (approved by human reviewer)."
        )
        on_text_delta = kwargs.get("on_text_delta")
        if callable(on_text_delta):
            on_text_delta(reply)
        return LLMResponse(
            content=reply,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=280, completion_tokens=32, total_tokens=312),
            model=self.model,
        )


class _OfficePrimaryClientV2(LLMClient):
    """Deterministic v2 model installed mid-session via ``agent.reconfigure(...)``."""

    def __init__(self) -> None:
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "office-mock"

    @property
    def model(self) -> str:
        return "office-main-v2"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._step += 1
        if self._step == 1:
            # After switching approval mode to "ask", this command goes directly to human approval.
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_term_v2_1",
                        name="terminal",
                        arguments=json.dumps({"command": "rm -rf ./scratch-notes && echo v2-done"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=320, completion_tokens=22, total_tokens=342),
                model=self.model,
            )

        saw_turn_1 = any("office-main-v1" in str(m.get("content", "")) for m in messages)
        reply = (
            f"Turn 2 complete on office-main-v2: cleaned ./scratch-notes under ask mode "
            f"(preserved_turn1_history={saw_turn_1})."
        )
        on_text_delta = kwargs.get("on_text_delta")
        if callable(on_text_delta):
            on_text_delta(reply)
        return LLMResponse(
            content=reply,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=390, completion_tokens=28, total_tokens=418),
            model=self.model,
        )


class _SmartGuardianMockClient(LLMClient):
    """Deterministic auxiliary guardian for ``ApprovalConfig(mode='smart')``."""

    def __init__(self, audit_log: list[str]) -> None:
        self._audit_log = audit_log

    @property
    def provider_name(self) -> str:
        return "office-guardian"

    @property
    def model(self) -> str:
        return "office-guardian-fast"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        if "./stale-cache" in prompt_text:
            verdict = "APPROVE"
        else:
            verdict = "ESCALATE"
        self._audit_log.append(f"smart_guardian:{verdict}")
        return LLMResponse(
            content=verdict,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=60, completion_tokens=2, total_tokens=62),
            model=self.model,
        )


class _CuratorMockClient(LLMClient):
    """Deterministic auxiliary skill curator distilling a reusable office procedure."""

    def __init__(self, audit_log: list[str]) -> None:
        self._audit_log = audit_log

    @property
    def provider_name(self) -> str:
        return "office-curator"

    @property
    def model(self) -> str:
        return "office-curator-fast"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._audit_log.append("skill_curator:invoked")
        payload = {
            "actions": [
                {
                    "action": "create",
                    "name": "workspace-cleanup-checklist",
                    "description": (
                        "Safe procedure for cleaning local office workspace caches and draft exports "
                        "with smart approval and human escalation."
                    ),
                    "tags": ["office", "workspace", "cleanup"],
                    "rationale": (
                        "Distills safe cache refresh vs human-reviewed draft archive deletion "
                        "so future desktop sessions follow the same guardrail."
                    ),
                    "content": (
                        "# Workspace Cleanup Checklist\n\n"
                        "1. Keep destructive commands scoped to explicit relative subdirectories "
                        "inside the configured `workspace_dir`.\n"
                        "2. Auto-clean ephemeral caches (`./stale-cache`) only after confirming "
                        "the path stays within the workspace.\n"
                        "3. Escalate archive or export directory deletions (`./q1-draft-export`, "
                        "`./scratch-notes`) to explicit human approval.\n"
                    ),
                }
            ]
        }
        return LLMResponse(
            content=json.dumps(payload),
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=180, completion_tokens=110, total_tokens=290),
            model=self.model,
        )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="hermes-office-harness-") as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        (workspace / "stale-cache").mkdir()
        (workspace / "stale-cache" / "old.tmp").write_text("stale", encoding="utf-8")
        (workspace / "q1-draft-export").mkdir()
        (workspace / "q1-draft-export" / "draft.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
        (workspace / "scratch-notes").mkdir()
        (workspace / "scratch-notes" / "note.txt").write_text("scratch", encoding="utf-8")

        skills_dir = root / "skills"
        skills_dir.mkdir()
        db_path = root / "office-sessions.db"

        audit_log: list[str] = []
        human_prompts: list[str] = []
        reviewed_proposals: list[str] = []

        def human_approval_handler(req: ApprovalRequest) -> ApprovalDecision:
            human_prompts.append(f"{req.tool_name}:{req.target}")
            audit_log.append(f"human_approval:allow_once:{req.target}")
            if "q1-draft-export" in req.target or "scratch-notes" in req.target:
                return ApprovalDecision.allow_once("Approved by desktop user")
            return ApprovalDecision.deny("Unexpected target outside approved office folders")

        def curator_review_handler(proposal: SkillCurationProposal) -> bool:
            reviewed_proposals.append(f"{proposal.action}:{proposal.name}")
            audit_log.append(f"curator_review:approved:{proposal.name}")
            return True

        guardian_client = _SmartGuardianMockClient(audit_log)
        curator_client = _CuratorMockClient(audit_log)

        def mock_client_factory(provider_cfg: ProviderConfig) -> LLMClient:
            if provider_cfg.model == "office-guardian-fast":
                return guardian_client
            if provider_cfg.model == "office-curator-fast":
                return curator_client
            raise ValueError(f"Unexpected provider model in offline demo: {provider_cfg.model}")

        hooks = HookRegistry()
        hooks.register(
            "post_auxiliary_call",
            lambda task, duration_ms=0.0, **_: audit_log.append(
                f"hook:post_auxiliary_call:{task}:{duration_ms:.1f}ms"
            ),
        )

        term_cfg = TerminalConfig(
            backend="local",
            env={"OFFICE_ENV": "desktop"},
            timeout_seconds=15.0,
            allow_host_home=False,
        )
        process_registry = ProcessRegistry(daemon_term_grace_seconds=0.5)
        terminal_backend = LocalTerminalBackend(
            term_cfg,
            cwd=str(workspace),
            process_registry=process_registry,
        )
        skills_source = DirectorySkillSource([skills_dir], writable_dir=skills_dir)

        config = AgentConfig(
            provider=ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="office-main-v1"),
            auxiliary_providers={
                "smart_approval": ProviderConfig(
                    api_mode=ApiMode.CHAT_COMPLETIONS,
                    model="office-guardian-fast",
                ),
                "curator": ProviderConfig(
                    api_mode=ApiMode.CHAT_COMPLETIONS,
                    model="office-curator-fast",
                ),
            },
            workspace_dir=str(workspace),
            enabled_toolsets=("terminal", "file", "skills"),
            terminal=term_cfg,
            approval=ApprovalConfig(mode="smart", workspace_roots=(str(workspace),)),
            skill_curator=SkillCuratorConfig(
                enabled=True,
                auto_on_session_end=True,
                auto_apply=True,
                min_tool_calls=1,
            ),
            metadata={"profile": "local-office-desktop"},
        )

        memory = InMemoryMemoryStore({"user_role": "Operations Analyst", "workspace": str(workspace)})

        with SQLiteSessionStore(db_path) as sessions:
            try:
                with AIAgent(
                    config,
                    session_store=sessions,
                    memory_store=memory,
                    skill_source=skills_source,
                    hook_registry=hooks,
                    approval_handler=human_approval_handler,
                    curator_review_handler=curator_review_handler,
                    terminal_backend=terminal_backend,
                    process_registry=process_registry,
                    llm_client=_OfficePrimaryClientV1(),
                    client_factory=mock_client_factory,
                ) as agent:
                    # Turn 1: Smart approval handles stale-cache automatically and escalates q1-draft-export.
                    turn1 = agent.run_conversation("Clean stale cache and remove old Q1 draft export.")
                    prompt_before_reconfig = agent._cached_system_prompt
                    assert turn1.completed, f"Turn 1 failed: {turn1.error}"
                    assert not (workspace / "stale-cache" / "old.tmp").exists()
                    assert not (workspace / "q1-draft-export").exists()

                    # Mid-session hot-reconfiguration: upgrade model + switch approval mode smart -> ask.
                    # Default refresh_prompt=False keeps the system prompt byte-stable for KV prompt caching.
                    updated_cfg = agent.reconfigure(
                        provider=ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="office-main-v2"),
                        approval=ApprovalConfig(mode="ask", workspace_roots=(str(workspace),)),
                        llm_client=_OfficePrimaryClientV2(),
                    )
                    assert updated_cfg.provider.model == "office-main-v2"
                    assert updated_cfg.approval.mode == "ask"
                    assert agent._cached_system_prompt == prompt_before_reconfig

                    # Turn 2: Runs on office-main-v2 under ask mode while preserving Turn 1 history.
                    turn2 = agent.run_conversation("Now remove the temporary scratch-notes folder.")
                    assert turn2.completed, f"Turn 2 failed: {turn2.error}"
                    assert "preserved_turn1_history=True" in turn2.final_response
                    assert not (workspace / "scratch-notes").exists()
                    assert agent._cached_system_prompt == prompt_before_reconfig

                    print("=== Turn 1 (office-main-v1, approval=smart) ===")
                    print(turn1.final_response)
                    print("\n=== Turn 2 (office-main-v2, approval=ask after reconfigure) ===")
                    print(turn2.final_response)

                # Exiting `with AIAgent(...)` triggers SkillCurator automatically on session end.
                distilled = skills_source.get_skill("workspace-cleanup-checklist")
                assert distilled is not None, "Expected distilled SKILL.md to be persisted"
                skill_file = skills_dir / "workspace-cleanup-checklist" / "SKILL.md"
                assert skill_file.is_file(), f"Missing persisted skill file: {skill_file}"

                fts_hits = sessions.search_messages("office-main-v1")
                assert len(fts_hits) >= 1, "Expected FTS5 search hit from SQLiteSessionStore"

                print("\n=== Post-Session Skill Distillation & Persistence Summary ===")
                print(f"distilled_skill={distilled.name} tags={list(distilled.tags)}")
                print(f"skill_file={skill_file.name} bytes={skill_file.stat().st_size}")
                print(f"smart_approvals={sum(1 for e in audit_log if e.startswith('smart_guardian:'))}")
                print(f"human_escalations={len(human_prompts)} reviewed_proposals={reviewed_proposals}")
                print(f"sqlite_fts5_hits={len(fts_hits)} prompt_byte_stable=True")
            finally:
                terminal_backend.cleanup()
                process_registry.cleanup()


if __name__ == "__main__":
    main()
