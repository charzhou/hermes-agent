"""Multi-tenant async streaming enterprise harness example for ``hermes-core``.

Demonstrates:
- Concurrent multi-tenant ``AIAgent`` execution inside one ``asyncio`` event loop
  with completely isolated ``ToolRegistry``, ``HookRegistry``, ``MemoryStore``,
  and ``SessionStore`` instances (zero cross-tenant bleed).
- Real-time ``agent.astream(...)`` consumption of typed ``StreamEvent`` objects.
- Custom per-tenant tool registration alongside ``pre_tool_call`` policy hooks.
- Runs completely offline by default via a mock streaming ``LLMClient``.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ApprovalConfig,
    EventType,
    HookRegistry,
    InMemoryMemoryStore,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ToolCall,
    ToolRegistry,
    UsageInfo,
    register_builtin_tools,
)


class _StreamingMockLLMClient(LLMClient):
    """Streams token deltas and invokes each tenant's custom lookup tool."""

    def __init__(self, tenant_id: str) -> None:
        self._tenant_id = tenant_id
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "demo-async-mock"

    @property
    def model(self) -> str:
        return f"mock-{self._tenant_id}"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._step += 1
        on_text_delta = kwargs.get("on_text_delta")
        on_thinking_delta = kwargs.get("on_thinking_delta")

        if self._step == 1:
            if callable(on_thinking_delta):
                on_thinking_delta(f"Checking quota for {self._tenant_id}...")
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{self._tenant_id}_1",
                        name="tenant_quota",
                        arguments=json.dumps({"resource": "gpu-hours"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=90, completion_tokens=15, total_tokens=105),
                model=self.model,
            )

        tool_payload = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "tool"),
            "{}",
        )
        chunks = [f"[{self._tenant_id}] ", "Quota check complete: ", tool_payload]
        for chunk in chunks:
            if callable(on_text_delta):
                on_text_delta(chunk)
        full = "".join(chunks)
        return LLMResponse(
            content=full,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=150, completion_tokens=25, total_tokens=175),
            model=self.model,
        )


@dataclass(frozen=True)
class TenantSpec:
    tenant_id: str
    gpu_quota: int


async def run_tenant(spec: TenantSpec, root: Path) -> dict[str, Any]:
    """Run one completely isolated tenant agent using ``agent.astream(...)``."""
    workspace = root / spec.tenant_id
    workspace.mkdir(parents=True, exist_ok=True)

    # Per-tenant ToolRegistry with custom domain tool
    registry = ToolRegistry()
    register_builtin_tools(registry)
    registry.register(
        name="tenant_quota",
        toolset="enterprise",
        schema={
            "name": "tenant_quota",
            "description": "Return the caller tenant's resource quota.",
            "parameters": {
                "type": "object",
                "properties": {"resource": {"type": "string"}},
                "required": ["resource"],
            },
        },
        handler=lambda args, ctx: json.dumps(
            {
                "tenant_id": spec.tenant_id,
                "resource": args["resource"],
                "limit": spec.gpu_quota,
            }
        ),
    )

    # Per-tenant HookRegistry
    hooks = HookRegistry()
    seen_tools: list[str] = []
    hooks.register("post_tool_call", lambda tool_name: seen_tools.append(tool_name))

    config = AgentConfig(
        provider=ProviderConfig(model=f"mock-{spec.tenant_id}"),
        workspace_dir=str(workspace),
        enabled_toolsets=("enterprise", "todo"),
        approval=ApprovalConfig(mode="deny"),
        metadata={"tenant_id": spec.tenant_id},
    )

    events_seen: list[str] = []
    streamed_text: list[str] = []

    async with AIAgent(
        config,
        tool_registry=registry,
        hook_registry=hooks,
        session_store=InMemorySessionStore(),
        memory_store=InMemoryMemoryStore({"tenant": spec.tenant_id}),
        llm_client=_StreamingMockLLMClient(spec.tenant_id),
    ) as agent:
        async for event in agent.astream("Check our GPU quota."):
            events_seen.append(event.type.value)
            if event.type is EventType.TEXT_DELTA and event.text:
                streamed_text.append(event.text)

    return {
        "tenant_id": spec.tenant_id,
        "tools_called": seen_tools,
        "events": events_seen,
        "text": "".join(streamed_text),
    }


async def main() -> None:
    tenants = [
        TenantSpec(tenant_id="tenant-alpha", gpu_quota=64),
        TenantSpec(tenant_id="tenant-beta", gpu_quota=256),
        TenantSpec(tenant_id="tenant-gamma", gpu_quota=1024),
    ]
    with tempfile.TemporaryDirectory(prefix="hermes-core-async-") as tmp:
        results = await asyncio.gather(*(run_tenant(t, Path(tmp)) for t in tenants))

    for item in results:
        print(f"Tenant {item['tenant_id']}: tools={item['tools_called']} -> {item['text']}")
        assert item["tenant_id"] in item["text"]
        assert "turn_start" in item["events"] and "turn_end" in item["events"]


if __name__ == "__main__":
    asyncio.run(main())
