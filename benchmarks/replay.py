"""Hash deterministic mixed sync/async turns across revisions, including every model input."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random

from hermes_core import AgentConfig, AIAgent, LLMClient, LLMResponse, ProviderConfig, ToolCall, ToolRegistry, UsageInfo


class Reader(LLMClient):
    model = "offline"
    provider_name = "offline"
    api_mode = "chat_completions"

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.digest = hashlib.sha256()
        self.count = 0

    def record(self, value):
        self.digest.update(json.dumps(value, sort_keys=True).encode() + b"\n")

    def complete(self, messages, **opts):
        self.count += 1
        self.record(["payload", messages, opts["tools"], opts["model"], opts["prompt_cache"], opts["extra_body"]])
        reply = LLMResponse(usage=UsageInfo(prompt_tokens=self.count, completion_tokens=2))
        if messages[-1]["role"] == "user" and self.rng.randrange(4):
            reply.finish_reason = "tool_calls"
            # Reuse IDs deliberately, including within a single batch.
            reply.tool_calls = [
                ToolCall(f"repeat_{self.rng.randrange(5)}", "lookup", json.dumps({"q": self.rng.randrange(100)}))
                for _ in range(self.rng.choice([1, 1, 2, 3]))
            ]
        else:
            reply.content = f"answer 测试 🐱 {self.count}"
            if self.count % 4 == 1:
                reply.reasoning = "checking"
            opts["on_text_delta"](reply.content)
        return reply


def history(seed):
    rows = [{"role": role, "content": f"rich {i}"} for i in range(25) for role in ("user", "assistant")]
    rows[seed]["content"] = [{"type": "text", "text": "xyz"}]
    rows[seed + 3]["api_content"] = "edited"
    rows[seed + 4]["_x"] = "host"
    return rows


async def main():
    for seed in range(10):
        client = Reader(seed)
        registry = ToolRegistry()
        schema = {"description": "look up", "parameters": {"type": "object", "properties": {"q": {"type": "integer"}}}}
        registry.register("lookup", "custom", schema, lambda args: {"n": args["q"]})
        route = ProviderConfig(model="offline", context_length=1_000_000, max_retries=0)
        cfg = AgentConfig(provider=route, session_id="dialog")
        async with AIAgent(cfg, llm_client=client, tool_registry=registry) as agent:
            # Pin the date included in newly built prompts even across UTC midnight.
            agent._session_start_date = "2026-12-21"
            for i in range(42):
                opts = {"conversation_history": history(seed)} if i in (0, 26) else {}
                if i == 23:
                    await agent.areconfigure(max_iterations=15, system_prompt="stable", refresh_prompt=True)
                if i == 32:
                    agent.refresh_tools()
                if i % 2:
                    turn = await agent.arun_conversation(f"turn {i}", **opts)
                else:
                    turn = agent.run_conversation(f"turn {i}", **opts)
                assert turn.completed and not turn.metadata.get("persistence_errors")
                client.record([
                    turn.messages, turn.usage, turn.metadata, turn.api_calls, turn.final_response,
                    agent.session_usage, agent.history,
                ])
                turn.messages[-1]["content"] = "caller changed"
        print(json.dumps(dict(seed=seed, turns=42, calls=client.count, digest=client.digest.hexdigest())), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
