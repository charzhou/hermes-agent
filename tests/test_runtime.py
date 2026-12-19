"""Unit tests for ``hermes_core.config``, ``hermes_core.events``, and ``hermes_core.runtime``."""

from __future__ import annotations

import asyncio
import dataclasses
import ssl
import time
from pathlib import Path

import pytest
from hermes_core.config import (
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    CompressionConfig,
    MCPServerConfig,
    ProviderConfig,
    SkillCuratorConfig,
    TerminalConfig,
)
from hermes_core.events import EventType, StreamEvent
from hermes_core.runtime import (
    IS_WINDOWS,
    ApprovalAction,
    ApprovalDecision,
    ApprovalRequest,
    Deadline,
    HookRegistry,
    InterruptToken,
    MessageRecord,
    RiskLevel,
    RunContext,
    SecretRedactor,
    bind_run_context,
    build_ssl_context,
    current_run_context,
    get_reasoning_stale_timeout_floor,
    redact_for_egress,
    redact_structured,
    redact_text,
    resolve_stream_stale_timeout,
    run_async_in_sync,
    spawn_context_thread,
    terminate_process_tree,
    windows_hide_flags,
)


class TestConfigContracts:
    def test_provider_config_hides_secrets_in_repr(self) -> None:
        secret = "sk-super-secret-enterprise-key-1234567890"
        cfg = ProviderConfig(
            api_mode="anthropic",
            model="claude-sonnet-4-6",
            api_key=secret,
            default_headers={"Authorization": "Bearer secret-header-xyz"},
        )
        assert cfg.api_mode is ApiMode.ANTHROPIC
        text = repr(cfg)
        assert secret not in text
        assert "secret-header-xyz" not in text

    def test_provider_config_validation_rules_and_four_canonical_api_modes(self) -> None:
        assert {m.value for m in ApiMode} == {
            "chat_completions",
            "responses",
            "anthropic",
            "google_genai",
        }
        with pytest.raises(ValueError):
            ProviderConfig(model="gpt-4o", request_timeout=0)
        with pytest.raises(ValueError):
            ProviderConfig(model="gpt-4o", max_retries=-1)
        g_cfg = ProviderConfig(
            api_mode=ApiMode.GOOGLE_GENAI,
            model="gemini-2.5-pro",
            api_key="AIza-test",
            base_url="https://gateway.internal/gemini",
            api_version="v1beta",
        )
        g_cfg.validate()
        assert g_cfg.api_mode is ApiMode.GOOGLE_GENAI
        assert g_cfg.api_version == "v1beta"

    def test_agent_config_auxiliary_resolution_order(self) -> None:
        primary = ProviderConfig(model="primary-model")
        default_aux = ProviderConfig(model="default-aux")
        explicit_comp = ProviderConfig(model="explicit-comp")
        smart_aux = ProviderConfig(model="smart-aux")
        curator_aux = ProviderConfig(model="curator-aux")

        cfg = AgentConfig(
            provider=primary,
            auxiliary_providers={
                "default": default_aux,
                "compression": explicit_comp,
                "smart_approval": smart_aux,
                "curator": curator_aux,
            },
            compression=CompressionConfig(),
            approval=ApprovalConfig(mode="smart"),
        )
        assert cfg.resolve_auxiliary_provider("compression") is explicit_comp
        assert cfg.resolve_auxiliary_provider("smart_approval") is smart_aux
        assert cfg.resolve_auxiliary_provider("approval") is smart_aux
        assert cfg.resolve_auxiliary_provider("curator") is curator_aux
        assert cfg.resolve_auxiliary_provider("skill_curator") is curator_aux
        assert cfg.resolve_auxiliary_provider("title") is default_aux

        # Reverse aliases: "approval" -> "smart_approval", "skill_curator" -> "curator"
        cfg_alias = AgentConfig(
            provider=primary,
            auxiliary_providers={"approval": smart_aux, "skill_curator": curator_aux},
        )
        assert cfg_alias.resolve_auxiliary_provider("smart_approval") is smart_aux
        assert cfg_alias.resolve_auxiliary_provider("curator") is curator_aux
        assert cfg_alias.resolve_auxiliary_provider("unknown_task") is primary

    def test_agent_config_workspace_roots_slimmed_fields_and_immutability(self) -> None:
        cfg = AgentConfig(
            provider=ProviderConfig(model="m", ssl_verify="/etc/ssl/custom-ca.pem"),
            workspace_dir="/ws/a",
            approval=ApprovalConfig(workspace_roots=("/ws/b", "/ws/a")),
            terminal=TerminalConfig(),
            system_prompt_append="Extra rules.",
        )
        assert cfg.provider.ssl_verify == "/etc/ssl/custom-ca.pem"
        assert cfg.resolve_workspace_roots() == ("/ws/a", "/ws/b")
        assert cfg.system_prompt_append == "Extra rules."
        # Verify removed redundant Phase 7 config fields are absent
        assert not hasattr(cfg.provider, "ca_bundle")
        assert not hasattr(cfg.provider, "service_tier")
        assert not hasattr(cfg.compression, "auxiliary_provider")
        assert not hasattr(cfg.compression, "protect_first_n")
        assert not hasattr(cfg.terminal, "cwd")
        assert not hasattr(cfg.approval, "smart_provider")
        assert not hasattr(cfg.skill_curator, "auxiliary_provider")
        assert not hasattr(cfg.skill_curator, "min_messages")
        assert not hasattr(cfg, "system_prompt_prefix")
        assert not hasattr(cfg, "system_prompt_suffix")
        assert not hasattr(cfg, "enabled_tools")
        assert not hasattr(cfg, "disabled_tools")
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.max_iterations = 10  # type: ignore[misc]

    def test_mcp_server_config_validation(self) -> None:
        with pytest.raises(ValueError):
            MCPServerConfig(name="srv", transport="stdio", command=None)
        with pytest.raises(ValueError):
            MCPServerConfig(name="srv", transport="streamable_http", url=None)
        srv = MCPServerConfig(name="srv", transport="stdio", command="python", env={"SECRET": "topsecret"})
        assert "topsecret" not in repr(srv)


class TestEventsAndProtocols:
    def test_all_17_event_types_and_serialization(self) -> None:
        expected = {
            "turn_start", "iteration_start", "text_delta", "thinking_delta",
            "tool_call_start", "tool_call_end", "tool_progress",
            "approval_required", "clarify_required",
            "compression_start", "compression_end",
            "subagent_start", "subagent_end",
            "status", "usage", "turn_end", "error",
        }
        assert {e.value for e in EventType} == expected

        ev = StreamEvent(
            type="text_delta",  # type: ignore[arg-type]
            session_id="s1",
            turn_id="t1",
            iteration=2,
            text="hello",
            data={"k": "v"},
        )
        assert ev.type is EventType.TEXT_DELTA
        d = ev.to_dict()
        assert d["type"] == "text_delta"
        assert d["text"] == "hello"
        assert d["data"] == {"k": "v"}

    def test_message_record_round_trip(self) -> None:
        orig = {
            "role": "assistant",
            "content": "thinking...",
            "reasoning": "step 1",
            "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        }
        rec = MessageRecord.from_api_message(orig)
        rt = rec.to_api_message()
        assert rt["role"] == "assistant"
        assert rt["reasoning"] == "step 1"
        assert rt["tool_calls"][0]["id"] == "tc_1"

    def test_approval_decision_normalizes_action_with_approved_flag(self) -> None:
        d1 = ApprovalDecision(approved=True, action=ApprovalAction.DENY)
        assert d1.action is ApprovalAction.ALLOW_ONCE
        d2 = ApprovalDecision(approved=False, action=ApprovalAction.ALLOW_SESSION)
        assert d2.action is ApprovalAction.DENY
        req = ApprovalRequest(tool_name="terminal", action="exec", target="rm -rf /", reason="danger")
        assert req.risk_level is RiskLevel.HIGH


class TestHookRegistry:
    def test_per_instance_isolation_and_priority_order(self) -> None:
        reg_a = HookRegistry()
        reg_b = HookRegistry()
        seen: list[str] = []

        reg_a.register("post_tool_call", lambda **kw: seen.append("late"), priority=200)
        reg_a.register("post_tool_call", lambda tool_name: seen.append(f"early:{tool_name}"), priority=10)
        reg_b.register("post_tool_call", lambda **kw: seen.append("other-agent"))

        reg_a.fire("post_tool_call", tool_name="read_file", extra_field=123)
        assert seen == ["early:read_file", "late"]

    def test_pre_tool_call_fails_closed_on_exception_and_timeout(self) -> None:
        reg = HookRegistry(callback_timeout=0.05)

        def _boom(**_kw):
            raise RuntimeError("policy service down")

        def _slow(**_kw):
            time.sleep(0.3)
            return {"action": "allow"}

        reg.register("pre_tool_call", _boom, owner="policy-a")
        reg.register("pre_tool_call", _slow, owner="policy-b")

        results = reg.fire("pre_tool_call", tool_name="terminal", args={"command": "ls"})
        assert len(results) == 2
        assert all(r.get("action") == "block" for r in results)
        assert "policy-a" in results[0]["message"]
        assert "timed out" in results[1]["message"]

    def test_afire_enforces_callback_timeout_and_fail_closed(self) -> None:
        reg = HookRegistry(callback_timeout=0.05)

        async def _slow_async(**_kw):
            await asyncio.sleep(0.5)
            return {"action": "allow"}

        reg.register("pre_tool_call", _slow_async, owner="async-policy")
        results = asyncio.run(reg.afire("pre_tool_call", tool_name="terminal"))
        assert len(results) == 1
        assert results[0].get("action") == "block"

    def test_clone_and_unregister_owner(self) -> None:
        reg = HookRegistry()
        reg.register("on_event", lambda ev: ev.type.value, owner="obs")
        cloned = reg.clone()
        assert reg.unregister_owner("obs") == 1
        assert not reg.has_hooks("on_event")
        assert cloned.has_hooks("on_event")
        out = cloned.emit_event(StreamEvent(type=EventType.STATUS))
        assert out == ["status"]


class TestInterruptAndContext:
    def test_interrupt_fan_out_and_child_isolation(self) -> None:
        parent = InterruptToken()
        child = parent.create_child()
        detached = parent.create_child()
        parent.detach_child(detached)

        # Cancelling child never cancels parent
        child2 = parent.create_child()
        child2.cancel("child-only")
        assert child2.is_hard_cancel()
        assert not parent.is_set()

        fired: list[str] = []
        child.register_callback(lambda: fired.append("child-cb"))
        parent.cancel("parent-stop")

        assert parent.is_hard_cancel()
        assert child.is_hard_cancel()
        assert fired == ["child-cb"]
        assert not detached.is_set()

        # Registering callback on already-triggered token fires immediately
        late: list[str] = []
        parent.register_callback(lambda: late.append("late"))
        assert late == ["late"]

    def test_context_propagation_across_threads(self) -> None:
        ctx_a = RunContext(session_id="sess-A", turn_id="turn-1")
        ctx_b = RunContext(session_id="sess-B", turn_id="turn-2")
        observed: dict[str, str | None] = {}

        def _worker(tag: str) -> None:
            cur = current_run_context()
            observed[tag] = cur.session_id if cur else None

        with bind_run_context(ctx_a):
            t1 = spawn_context_thread(_worker, name="ctx-a", args=("a",))
        with bind_run_context(ctx_b):
            t2 = spawn_context_thread(_worker, name="ctx-b", args=("b",))

        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert observed == {"a": "sess-A", "b": "sess-B"}
        assert current_run_context() is None


class TestRedactionSslTimeoutsAndAsync:
    def test_redactor_masks_vendor_keys_and_extra_secrets(self) -> None:
        redactor = SecretRedactor(enabled=True, extra_secrets=("corp-custom-secret-987654",))
        sample = (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload123456.sig123456\n"
            "token=sk-proj-abcdef1234567890abcdef1234567890\n"
            "custom=corp-custom-secret-987654\n"
            "placeholder=$API_KEY\n"
            "db=postgresql://admin:hunter2@db.internal:5432/prod"
        )
        scrubbed = redactor.redact(sample)
        assert "abcdef1234567890abcdef" not in scrubbed
        assert "corp-custom-secret-987654" not in scrubbed
        assert "hunter2" not in scrubbed
        assert "payload123456" not in scrubbed
        assert "$API_KEY" in scrubbed

        nested = redact_structured({"api_key": "supersecretvalue123456", "safe": "hello"})
        assert nested["safe"] == "hello"
        assert "supersecretvalue123456" not in nested["api_key"]
        assert "Bearer" in redact_for_egress("Bearer abcdefghijklmnopqrstuvwxyz1234")
        assert "abcdefghijklmnopqrstuvwxyz1234" not in redact_for_egress("Bearer abcdefghijklmnopqrstuvwxyz1234")

    def test_ssl_subprocess_compat_and_timeouts(self, tmp_path: Path) -> None:
        from hermes_core.runtime import subprocess_compat

        assert build_ssl_context(verify=False) is False
        with pytest.raises(FileNotFoundError):
            build_ssl_context(ca_bundle=tmp_path / "missing-ca.pem")
        ctx = build_ssl_context(verify=True)
        assert isinstance(ctx, ssl.SSLContext)

        assert isinstance(IS_WINDOWS, bool)
        assert windows_hide_flags() == (0x08000000 if IS_WINDOWS else 0)
        assert callable(terminate_process_tree)
        assert not hasattr(subprocess_compat, "harden_git_argv")
        assert not hasattr(subprocess_compat, "noninteractive_git_env")

        assert get_reasoning_stale_timeout_floor("deepseek-r1") == 600.0
        assert resolve_stream_stale_timeout("o3-pro", configured_timeout=120.0) == 600.0
        assert resolve_stream_stale_timeout("gpt-4o", configured_timeout=900.0) == 900.0
        d = Deadline.from_seconds(10.0)
        assert not d.expired()
        assert d.remaining() > 0.0

    def test_run_async_in_sync_inside_and_outside_event_loop(self) -> None:
        async def _compute(x: int) -> int:
            await asyncio.sleep(0.01)
            return x * 2

        assert run_async_in_sync(_compute(21)) == 42

        async def _nested() -> int:
            return run_async_in_sync(_compute(10), timeout=2.0)

        assert asyncio.run(_nested()) == 20


class TestPhase4FoundationRuntimeRegressions:
    """Regression suite for Phase 4 foundation config, interrupt, and redaction findings (#52/#53/#55)."""

    def test_config_hides_default_headers_and_terminal_env_and_hardened_defaults(self) -> None:
        # SEC-H4 + SEC-C5 + SEC-C6 + SEC-M4 + Phase 5 slimmed TerminalConfig
        p = ProviderConfig(
            model="gpt-4o",
            default_headers={"Authorization": "Bearer secret-header-token-999"},
        )
        assert "secret-header-token-999" not in repr(p)

        t = TerminalConfig(
            backend="k8s",
            env={"DB_PASS": "super-secret-db-pass-888"},
            backend_options={"namespace": "prod-sandbox", "image": "python:3.14-slim"},
        )
        assert "super-secret-db-pass-888" not in repr(t)
        assert t.backend == "k8s"
        assert t.backend_options["namespace"] == "prod-sandbox"
        assert t.allow_host_home is False
        assert t.allow_host_code_execution is False
        assert not hasattr(t, "docker_persistent")
        assert not hasattr(t, "ssh_host")

        a = ApprovalConfig()
        assert a.write_allow_patterns == ()

    def test_interrupt_token_trigger_fires_callbacks_at_most_once_per_transition(self) -> None:
        # CONC-M4: Repeated trigger() calls do not double-fire callbacks until clear()
        token = InterruptToken()
        fired: list[str] = []
        token.register_callback(lambda: fired.append("hit"))

        token.trigger("first", hard_cancel=False)
        token.trigger("second", hard_cancel=False)
        token.trigger("escalate", hard_cancel=True)
        assert fired == ["hit"]

        token.clear()
        token.trigger("after-clear", hard_cancel=True)
        assert fired == ["hit", "hit"]

    def test_redaction_url_per_line_and_file_read_assignments(self) -> None:
        # SEC-H4: URL on line 1 must NEVER disable secret assignment redaction on line 2+
        text = "endpoint=https://api.example.com/v1\nAPI_SECRET=supersecretvalue9876543210\n"
        scrubbed = redact_text(text)
        assert "supersecretvalue9876543210" not in scrubbed
        assert "https://api.example.com/v1" in scrubbed

        # file_read=True without code_file=True MUST still redact assignments (config/env/yaml/json/unknown)
        cfg_text = "api_token: my_super_secret_yaml_token_12345\n"
        scrubbed_cfg = redact_text(cfg_text, file_read=True)
        assert "my_super_secret_yaml_token_12345" not in scrubbed_cfg

        # Explicitly marked secret_file overrides code_file=True
        scrubbed_secret = redact_text(cfg_text, file_read=True, code_file=True, secret_file=True)
        assert "my_super_secret_yaml_token_12345" not in scrubbed_secret

    def test_phase6_lean_enterprise_redaction_vendors_pem_and_encoded_extra_secrets(self) -> None:
        # Phase 6 lean enterprise SecretRedactor covers PEM, AWS/OpenAI/Anthropic/Google/GitHub,
        # Bearer/JWT, literal + base64 + URL-encoded extra_secrets, and KV/YAML/JSON assignments
        import base64
        from urllib.parse import quote

        custom = "ent-secret-token/with+chars=9988"
        custom_b64 = base64.b64encode(custom.encode("utf-8")).decode("ascii")
        custom_url = quote(custom, safe="")
        aws_key = "AKIAIOSFODNN7EXAMPLE"
        ant_key = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456"
        gcp_key = "AIzaSyD-1234567890abcdefghijklmnopqrstuv"
        gh_key = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAnFakeKeyBody12345\n-----END RSA PRIVATE KEY-----"

        sample = "\n".join(
            [
                f"aws={aws_key}",
                f"anthropic={ant_key}",
                f"google={gcp_key}",
                f"github={gh_key}",
                f"lit={custom}",
                f"b64={custom_b64}",
                f"url={custom_url}",
                pem,
                '{"client_secret": "json-secret-value-99887766"}',
                "auth_enabled=true",
            ]
        )
        redactor = SecretRedactor(enabled=True, extra_secrets=(custom,))
        out = redactor.redact(sample)
        for leak in (aws_key, ant_key, gcp_key, gh_key, custom, custom_b64, custom_url, "MIIEowIBAAKCAQEAnFakeKeyBody12345", "json-secret-value-99887766"):
            assert leak not in out, f"Expected secret to be redacted: {leak!r}"
        # Non-secret boolean flag preserved
        assert "auth_enabled=true" in out

        # ApprovalConfig preserves all 4 modes including smart (#95)
        for mode in ("auto", "ask", "deny", "smart"):
            assert ApprovalConfig(mode=mode).mode == mode  # type: ignore[arg-type]

        # SkillCuratorConfig bounds validation & resolve_auxiliary_provider("curator" / "skill_curator")
        curator_aux = ProviderConfig(model="curator-aux-model")
        cfg = AgentConfig(
            provider=ProviderConfig(model="primary-model"),
            auxiliary_providers={"curator": curator_aux},
            skill_curator=SkillCuratorConfig(enabled=True),
        )
        assert cfg.resolve_auxiliary_provider("curator") is curator_aux
        assert cfg.resolve_auxiliary_provider("skill_curator") is curator_aux
        with pytest.raises(ValueError):
            SkillCuratorConfig(min_tool_calls=-1)
        with pytest.raises(ValueError):
            SkillCuratorConfig(max_skills_per_session=0)


