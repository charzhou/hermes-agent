"""Basic synchronous enterprise harness example for ``hermes-core``.

Demonstrates:
- Pure caller-injected configuration (zero environment or disk config reads).
- Custom ``ToolRegistry`` + built-in file tools scoped to a workspace directory.
- Fail-closed ``ApprovalHandler`` policy callback and ``HookRegistry`` audit hooks.
- Durable ``SQLiteSessionStore`` (WAL + FTS5) and ``InMemoryMemoryStore``.
- Runs completely offline using an injected mock ``LLMClient`` by default, or
  against a real OpenAI-compatible endpoint when ``--api-key`` is passed.
"""

from __future__ import annotations

import argparse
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
    HookRegistry,
    InMemoryMemoryStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    SQLiteSessionStore,
    TerminalConfig,
    ToolCall,
    UsageInfo,
)


class _DemoMockLLMClient(LLMClient):
    """Deterministic two-step LLM client: reads README.txt via ``read_file``, then summarizes."""

    def __init__(self, target_file: str) -> None:
        self._target_file = target_file
        self._step = 0

    @property
    def provider_name(self) -> str:
        return "demo-mock"

    @property
    def model(self) -> str:
        return "demo-mock-1"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self._step += 1
        on_text_delta = kwargs.get("on_text_delta")
        if self._step == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_read_1",
                        name="read_file",
                        arguments=json.dumps({"path": self._target_file}),
                    )
                ],
                finish_reason="tool_calls",
                usage=UsageInfo(prompt_tokens=120, completion_tokens=20, total_tokens=140),
                model=self.model,
            )

        tool_output = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "tool"),
            "",
        )
        reply = f"Read `{self._target_file}` successfully. Summary:\n{tool_output.strip()}"
        if callable(on_text_delta):
            on_text_delta(reply)
        return LLMResponse(
            content=reply,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=210, completion_tokens=35, total_tokens=245),
            model=self.model,
        )


def build_approval_handler(workspace: Path):
    """Approve writes inside the workspace; deny destructive shell commands."""

    def _approve(req: ApprovalRequest) -> ApprovalDecision:
        if req.tool_name in {"write_file", "patch"} and str(workspace) in req.target:
            return ApprovalDecision.allow_once("Within approved workspace")
        return ApprovalDecision.deny(f"Harness policy denied {req.tool_name}: {req.reason}")

    return _approve


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic synchronous hermes-core harness example")
    parser.add_argument("--api-key", default=None, help="Optional live OpenAI-compatible API key")
    parser.add_argument("--model", default="gpt-4.1-mini", help="Model name when using --api-key")
    parser.add_argument("--base-url", default=None, help="Optional custom OpenAI-compatible base URL")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hermes-core-demo-") as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        notes_file = workspace / "service-notes.txt"
        notes_file.write_text("Service: billing-api\nSLO: 99.95%\nOwner: platform-eng\n", encoding="utf-8")
        db_path = Path(tmp) / "sessions.db"

        audit_log: list[str] = []
        hooks = HookRegistry()
        hooks.register(
            "pre_tool_call",
            lambda tool_name, args: audit_log.append(f"pre_tool_call:{tool_name}({args})"),
        )
        hooks.register(
            "post_tool_call",
            lambda tool_name, duration_ms=0.0: audit_log.append(f"post_tool_call:{tool_name}:{duration_ms:.1f}ms"),
        )

        config = AgentConfig(
            provider=ProviderConfig(
                api_mode=ApiMode.CHAT_COMPLETIONS,
                model=args.model if args.api_key else "demo-mock-1",
                base_url=args.base_url,
                api_key=args.api_key,
            ),
            workspace_dir=str(workspace),
            enabled_toolsets=("file", "memory", "todo"),
            terminal=TerminalConfig(backend="local"),
            approval=ApprovalConfig(mode="ask"),
            metadata={"tenant_id": "acme-prod"},
        )

        memory = InMemoryMemoryStore({"org": "Acme Corp", "environment": "production"})
        mock_client = None if args.api_key else _DemoMockLLMClient(str(notes_file))

        with SQLiteSessionStore(db_path) as sessions:
            with AIAgent(
                config,
                session_store=sessions,
                memory_store=memory,
                hook_registry=hooks,
                approval_handler=build_approval_handler(workspace),
                llm_client=mock_client,
            ) as agent:
                result = agent.run_conversation(f"Read {notes_file} and summarize the service details.")
                print("=== Final Response ===")
                print(result.final_response)
                print("\n=== Session & Audit Summary ===")
                print(f"session_id={result.session_id} api_calls={result.api_calls} usage={result.usage}")
                print(f"audit_events={len(audit_log)} fts5_hits={len(sessions.search_messages('billing'))}")


if __name__ == "__main__":
    main()
