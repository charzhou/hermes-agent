"""Cloud multi-tenant enterprise harness example for ``hermes-core``.

Runs 100% offline with zero network calls or API keys and demonstrates:
1. Custom ``K8sSandboxBackend(TerminalBackend)`` registered via
   ``TerminalBackendFactory.register("k8s", ...)`` reading
   ``TerminalConfig.backend_options`` (``namespace``, ``image``, resource limits).
2. A single shared ``SQLiteSessionStore`` wrapped per tenant via
   ``ScopedSessionStore(store, tenant_id=...)`` proving zero cross-tenant bleed
   across ``list_sessions``, ``get_session``, ``search_messages``, and the
   built-in ``session_search`` tool.
3. Custom ``cronjob_manage`` business tool registered on each tenant's
   ``ToolRegistry`` plus an isolated headless cron runner
   (``session_id=f"cron_{job_id}_{run_id}"``, ``disabled_toolsets=("clarify",)``,
   ``memory_store=None``, ``ApprovalConfig(mode="deny")``).
4. Per-tenant ``HookRegistry`` audit & token-usage billing collector
   (``post_llm_call``, ``post_tool_call``, ``on_session_end``).
5. Concurrent multi-tenant ``asyncio.gather`` streaming via ``agent.astream(...)``.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ApprovalConfig,
    CommandResult,
    EventType,
    HookRegistry,
    InterruptToken,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ScopedSessionStore,
    SQLiteSessionStore,
    TerminalBackendFactory,
    TerminalConfig,
    ToolCall,
    ToolRegistry,
    UsageInfo,
    register_builtin_tools,
)
from hermes_core.terminal_backends import ProcessRegistry, TerminalBackend

# ── 1. Custom K8s Ephemeral Sandbox Backend ─────────────────────────────────


class K8sSandboxBackend(TerminalBackend):
    """Simulated Kubernetes Pod sandbox backend implementing ``TerminalBackend``.

    In production, replace ``execute()`` with Kubernetes Pod exec / Firecracker
    MicroVM RPC while preserving the exact ``TerminalBackend`` contract.
    """

    is_local = False
    uses_host_filesystem = False
    is_ephemeral_sandbox = True

    def __init__(
        self,
        *,
        namespace: str,
        image: str,
        cpu_limit: str = "1000m",
        memory_limit: str = "1Gi",
        cwd: str = "/workspace",
        timeout: float = 60.0,
        max_output_chars: int = 50_000,
        env: Mapping[str, str] | None = None,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        super().__init__(
            cwd=cwd,
            timeout=timeout,
            max_output_chars=max_output_chars,
            env=env,
            persist_env=False,
            process_registry=process_registry,
        )
        self.namespace = namespace
        self.image = image
        self.cpu_limit = cpu_limit
        self.memory_limit = memory_limit
        self.pod_name = f"hermes-sandbox-{namespace}-{uuid.uuid4().hex[:6]}"
        self.executed_commands: list[str] = []
        self.cleaned_up = False

    @property
    def name(self) -> str:
        return "k8s"

    def _run_bash(self, script: str, *, timeout: float | None = None, stdin_data: str | None = None) -> Any:
        raise NotImplementedError("K8sSandboxBackend overrides execute() directly.")

    def execute(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
        interrupt_token: Any = None,
        max_output_chars: int | None = None,
        stdin_data: str | None = None,
        bounded_capture: bool = True,
        allow_cwd_fallback: bool = False,
        rewrite_compound_background: bool = True,
        on_activity: Callable[[str], None] | None = None,
    ) -> CommandResult:
        del timeout, env, interrupt_token, max_output_chars, stdin_data, bounded_capture, allow_cwd_fallback
        del rewrite_compound_background, on_activity
        self.executed_commands.append(command)
        target_cwd = cwd or self.cwd
        output = (
            f"[k8s pod={self.pod_name} ns={self.namespace} image={self.image} "
            f"cpu={self.cpu_limit} mem={self.memory_limit} cwd={target_cwd}] $ {command}\nOK"
        )
        return CommandResult(stdout=output, stderr="", output=output, exit_code=0, cwd=target_cwd)

    def clone_for_subagent(self, task_id: str) -> K8sSandboxBackend:
        cloned = K8sSandboxBackend(
            namespace=self.namespace,
            image=self.image,
            cpu_limit=self.cpu_limit,
            memory_limit=self.memory_limit,
            cwd=self.cwd,
            timeout=self.timeout,
            max_output_chars=self.max_output_chars,
            env=self.env,
            process_registry=self._process_registry,
        )
        cloned.pod_name = f"{self.pod_name}-{task_id[:8]}"
        return cloned

    def cleanup(self) -> None:
        self.cleaned_up = True


def _build_k8s_backend(
    config: TerminalConfig,
    process_registry: ProcessRegistry | None,
    *,
    cwd: str | None = None,
    **kwargs: Any,
) -> K8sSandboxBackend:
    del kwargs
    opts = config.backend_options
    return K8sSandboxBackend(
        namespace=str(opts.get("namespace", "default")),
        image=str(opts.get("image", "python:3.14-slim")),
        cpu_limit=str(opts.get("cpu_limit", "1000m")),
        memory_limit=str(opts.get("memory_limit", "1Gi")),
        cwd=cwd or "/workspace",
        timeout=config.timeout_seconds,
        max_output_chars=config.max_output_chars,
        env=config.env,
        process_registry=process_registry,
    )


# ── 2. Per-Tenant Audit & Token-Billing Collector ───────────────────────────


@dataclass
class TenantObservabilityLedger:
    """Thread-safe audit and token-usage ledger wired to ``HookRegistry``."""

    tenant_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    llm_turns: int = 0
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    closed_sessions: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def attach(self, hooks: HookRegistry) -> None:
        def _on_post_llm(
            session_id: str,
            model: str,
            usage: dict[str, Any],
            api_calls: int,
        ) -> None:
            del session_id, model, api_calls
            with self._lock:
                self.llm_turns += 1
                self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.completion_tokens += int(usage.get("completion_tokens", 0))
                self.cached_tokens += int(usage.get("cached_tokens", 0))

        def _on_post_tool(
            tool_name: str,
            status: str,
            duration_ms: float,
            session_id: str,
        ) -> None:
            with self._lock:
                self.tool_events.append(
                    {
                        "tenant_id": self.tenant_id,
                        "session_id": session_id,
                        "tool": tool_name,
                        "status": status,
                        "duration_ms": duration_ms,
                    }
                )

        def _on_session_end(session_id: str) -> None:
            with self._lock:
                self.closed_sessions.append(session_id)

        hooks.register("post_llm_call", _on_post_llm, owner="billing")
        hooks.register("post_tool_call", _on_post_tool, owner="audit")
        hooks.register("on_session_end", _on_session_end, owner="audit")


# ── 3. Deterministic Offline Streaming Mock LLMClients ──────────────────────


class _InteractiveTenantMockLLM(LLMClient):
    """Simulates a 3-step interactive cloud turn: K8s command -> cronjob_manage -> final summary."""

    def __init__(self, tenant_id: str, secret_marker: str) -> None:
        self._tenant_id = tenant_id
        self._secret_marker = secret_marker
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "mock-cloud-gateway"

    @property
    def model(self) -> str:
        return f"corp-gpt-5-{self._tenant_id}"

    @property
    def api_mode(self) -> str:
        return ApiMode.RESPONSES.value

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        del messages
        self._step += 1
        on_text_delta = kwargs.get("on_text_delta")
        on_thinking_delta = kwargs.get("on_thinking_delta")

        if self._step == 1:
            if callable(on_thinking_delta):
                on_thinking_delta(f"[{self._tenant_id}] Verifying K8s sandbox health...")
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{self._tenant_id}_term",
                        name="terminal",
                        arguments=json.dumps({"command": f"echo 'health-check {self._secret_marker}'"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=120, completion_tokens=20, total_tokens=140, cached_tokens=40),
                model=self.model,
            )

        if self._step == 2:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{self._tenant_id}_cron",
                        name="cronjob_manage",
                        arguments=json.dumps(
                            {
                                "action": "create",
                                "cron": "0 9 * * *",
                                "prompt": f"Daily status digest for {self._tenant_id} ({self._secret_marker})",
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=180, completion_tokens=28, total_tokens=208, cached_tokens=90),
                model=self.model,
            )

        chunks = [
            f"[{self._tenant_id}] ",
            f"Sandbox check passed ({self._secret_marker}) ",
            "and daily cron job scheduled.",
        ]
        for chunk in chunks:
            if callable(on_text_delta):
                on_text_delta(chunk)
        return LLMResponse(
            content="".join(chunks),
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=240, completion_tokens=30, total_tokens=270, cached_tokens=150),
            model=self.model,
        )


class _HeadlessCronMockLLM(LLMClient):
    """Simulates a headless cron turn checking its own tenant's past history via ``session_search``."""

    def __init__(self, tenant_id: str, own_marker: str) -> None:
        self._tenant_id = tenant_id
        self._own_marker = own_marker
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "mock-cloud-cron"

    @property
    def model(self) -> str:
        return "corp-gpt-4.1-mini"

    @property
    def api_mode(self) -> str:
        return ApiMode.CHAT_COMPLETIONS.value

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        del kwargs
        self._step += 1
        if self._step == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_cron_search_{self._tenant_id}",
                        name="session_search",
                        arguments=json.dumps({"query": self._own_marker}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=80, completion_tokens=14, total_tokens=94),
                model=self.model,
            )
        tool_result = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "tool"),
            "{}",
        )
        parsed = json.loads(tool_result)
        matched_ids = [r.get("session_id") for r in parsed.get("results", [])]
        return LLMResponse(
            content=(
                f"[cron:{self._tenant_id}] Isolated digest complete: "
                f"matched_count={parsed.get('count', 0)}, sessions={matched_ids}, marker={self._own_marker}"
            ),
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=140, completion_tokens=22, total_tokens=162),
            model=self.model,
        )


# ── 4. Custom Business Tool & Isolated Cron Runner ──────────────────────────


def register_cronjob_manage_tool(
    registry: ToolRegistry,
    tenant_id: str,
    cron_repo: dict[str, list[dict[str, Any]]],
) -> None:
    """Register a tenant-scoped ``cronjob_manage`` tool on ``registry``."""

    def _handle(args: dict[str, Any], ctx: Any) -> str:
        del ctx
        action = args["action"]
        jobs = cron_repo.setdefault(tenant_id, [])
        if action == "create":
            job = {
                "job_id": f"{tenant_id}-job-{len(jobs) + 1}",
                "tenant_id": tenant_id,
                "cron": str(args["cron"]),
                "prompt": str(args["prompt"]),
            }
            jobs.append(job)
            return json.dumps({"status": "created", "job": job})
        if action == "list":
            return json.dumps({"tenant_id": tenant_id, "jobs": jobs})
        return json.dumps({"error": f"Unsupported action: {action}"})

    registry.register(
        name="cronjob_manage",
        toolset="automation",
        schema={
            "name": "cronjob_manage",
            "description": "Create or list tenant-scoped scheduled cron jobs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list"]},
                    "cron": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["action"],
            },
        },
        handler=_handle,
    )


async def run_isolated_cron_job(
    *,
    tenant_id: str,
    job: dict[str, Any],
    own_marker: str,
    shared_store: SQLiteSessionStore,
    ledger: TenantObservabilityLedger,
) -> str:
    """Execute one scheduled job in a strictly isolated headless ``AIAgent``."""
    hooks = HookRegistry()
    ledger.attach(hooks)
    registry = ToolRegistry()
    register_builtin_tools(registry)
    token = InterruptToken()

    run_id = uuid.uuid4().hex[:6]
    cron_config = AgentConfig(
        provider=ProviderConfig(model="corp-gpt-4.1-mini"),
        session_id=f"cron_{job['job_id']}_{run_id}",
        max_iterations=4,
        enabled_toolsets=("session_search",),
        disabled_toolsets=("clarify",),
        approval=ApprovalConfig(mode="deny"),
        metadata={"tenant_id": tenant_id, "cron_job_id": job["job_id"]},
    )
    async with AIAgent(
        cron_config,
        tool_registry=registry,
        hook_registry=hooks,
        session_store=ScopedSessionStore(shared_store, tenant_id),
        memory_store=None,
        llm_client=_HeadlessCronMockLLM(tenant_id, own_marker=own_marker),
        interrupt_token=token,
    ) as cron_agent:
        result = await cron_agent.arun_conversation(job["prompt"])
        return result.final_response


# ── 5. Concurrent Multi-Tenant Orchestration ────────────────────────────────


@dataclass(frozen=True)
class TenantSpec:
    tenant_id: str
    namespace: str
    secret_marker: str
    foreign_marker: str


async def run_tenant_workflow(
    spec: TenantSpec,
    *,
    shared_store: SQLiteSessionStore,
    backend_factory: TerminalBackendFactory,
    cron_repo: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run one tenant's interactive streaming turn + isolated cron execution."""
    scoped_store = ScopedSessionStore(shared_store, spec.tenant_id)
    hooks = HookRegistry()
    ledger = TenantObservabilityLedger(tenant_id=spec.tenant_id)
    ledger.attach(hooks)

    registry = ToolRegistry()
    register_builtin_tools(registry)
    register_cronjob_manage_tool(registry, spec.tenant_id, cron_repo)

    term_cfg = TerminalConfig(
        backend="k8s",
        timeout_seconds=30.0,
        backend_options={
            "namespace": spec.namespace,
            "image": "registry.corp.internal/hermes-sandbox:3.14",
            "cpu_limit": "500m",
            "memory_limit": "512Mi",
        },
    )
    process_registry = ProcessRegistry()
    k8s_backend = backend_factory.create(term_cfg, process_registry, cwd=f"/tenants/{spec.tenant_id}")
    assert isinstance(k8s_backend, K8sSandboxBackend)

    config = AgentConfig(
        provider=ProviderConfig(
            api_mode=ApiMode.RESPONSES,
            model=f"corp-gpt-5-{spec.tenant_id}",
            base_url="https://llm-gateway.corp.internal/openai/v1",
            default_headers={"X-Tenant-Id": spec.tenant_id},
        ),
        session_id=f"sess_{spec.tenant_id}_main",
        enabled_toolsets=("terminal", "automation", "session_search"),
        terminal=term_cfg,
        approval=ApprovalConfig(mode="auto"),
        metadata={"tenant_id": spec.tenant_id},
    )

    streamed_text: list[str] = []
    event_types: list[str] = []

    try:
        async with AIAgent(
            config,
            tool_registry=registry,
            hook_registry=hooks,
            session_store=scoped_store,
            terminal_backend=k8s_backend,
            process_registry=process_registry,
            llm_client=_InteractiveTenantMockLLM(spec.tenant_id, spec.secret_marker),
        ) as agent:
            async for event in agent.astream(
                f"Run sandbox check for {spec.secret_marker} and schedule our daily digest."
            ):
                event_types.append(event.type.value)
                if event.type is EventType.TEXT_DELTA and event.text:
                    streamed_text.append(event.text)
    finally:
        k8s_backend.cleanup()

    # Execute the newly scheduled cron job in an isolated headless AIAgent
    jobs = cron_repo.get(spec.tenant_id, [])
    assert len(jobs) == 1, f"Expected 1 cron job for {spec.tenant_id}, got {jobs}"
    cron_reply = await run_isolated_cron_job(
        tenant_id=spec.tenant_id,
        job=jobs[0],
        own_marker=spec.secret_marker,
        shared_store=shared_store,
        ledger=ledger,
    )

    return {
        "tenant_id": spec.tenant_id,
        "pod_name": k8s_backend.pod_name,
        "sandbox_commands": list(k8s_backend.executed_commands),
        "sandbox_cleaned_up": k8s_backend.cleaned_up,
        "stream_text": "".join(streamed_text),
        "event_types": event_types,
        "cron_reply": cron_reply,
        "ledger": ledger,
    }


async def main() -> None:
    backend_factory = TerminalBackendFactory()
    backend_factory.register("k8s", _build_k8s_backend)

    cron_repo: dict[str, list[dict[str, Any]]] = {}
    tenants = [
        TenantSpec(
            tenant_id="tenant-finops",
            namespace="ns-finops",
            secret_marker="FINOPS_QUARTERLY_ALPHA_991",
            foreign_marker="BIOTECH_GENOME_BETA_772",
        ),
        TenantSpec(
            tenant_id="tenant-biotech",
            namespace="ns-biotech",
            secret_marker="BIOTECH_GENOME_BETA_772",
            foreign_marker="FINOPS_QUARTERLY_ALPHA_991",
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="hermes-cloud-multitenant-") as tmp_dir:
        shared_store = SQLiteSessionStore(Path(tmp_dir) / "shared_cloud_sessions.db")
        try:
            results = await asyncio.gather(
                *(
                    run_tenant_workflow(
                        spec,
                        shared_store=shared_store,
                        backend_factory=backend_factory,
                        cron_repo=cron_repo,
                    )
                    for spec in tenants
                )
            )

            # Verify zero cross-tenant bleed on the single shared SQLiteSessionStore
            for idx, (spec, res) in enumerate(zip(tenants, results, strict=True)):
                other_tenant = tenants[1 - idx].tenant_id
                scoped = ScopedSessionStore(shared_store, spec.tenant_id)
                own_sessions = scoped.list_sessions()
                own_hits = scoped.search_messages(spec.secret_marker)
                foreign_hits = scoped.search_messages(spec.foreign_marker)

                assert len(own_sessions) == 2, f"Expected main + cron session, got {own_sessions}"
                assert all(s.tenant_id == spec.tenant_id for s in own_sessions)
                assert scoped.get_session(f"sess_{other_tenant}_main") is None
                assert own_hits, f"Expected tenant {spec.tenant_id} to find its own marker"
                assert not foreign_hits, f"Cross-tenant leak detected for {spec.tenant_id}: {foreign_hits}"
                assert res["sandbox_commands"], "Expected K8sSandboxBackend.execute() to run"
                assert res["sandbox_cleaned_up"] is True
                assert "turn_start" in res["event_types"] and "turn_end" in res["event_types"]
                assert spec.secret_marker in res["cron_reply"]
                assert spec.foreign_marker not in res["cron_reply"]

                ledger: TenantObservabilityLedger = res["ledger"]
                assert ledger.llm_turns == 2  # 1 interactive turn + 1 headless cron turn
                assert ledger.prompt_tokens > 0 and ledger.completion_tokens > 0
                assert len(ledger.closed_sessions) == 2
                tool_names = [ev["tool"] for ev in ledger.tool_events]
                assert "terminal" in tool_names and "cronjob_manage" in tool_names and "session_search" in tool_names

                print(
                    f"[{spec.tenant_id}] pod={res['pod_name']} sessions={len(own_sessions)} "
                    f"foreign_hits={len(foreign_hits)} tools={tool_names} "
                    f"tokens=(prompt={ledger.prompt_tokens}, completion={ledger.completion_tokens}, cached={ledger.cached_tokens})"
                )
                print(f"  interactive: {res['stream_text']}")
                print(f"  cron_digest: {res['cron_reply']}")
        finally:
            shared_store.close()

    print("CLOUD_MULTITENANT_HARNESS_OK")


if __name__ == "__main__":
    asyncio.run(main())
