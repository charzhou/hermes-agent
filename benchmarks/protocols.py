"""Offline request projection with the default tool catalog. No model or SDK initialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import timeit

from hermes_core import AgentConfig, AIAgent, AnthropicClient, GoogleGenAIClient, OpenAIClient, ProviderConfig
from hermes_core._accel import HAS_NATIVE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    rows = [{"role": "system", "content": "system"}, {"role": "user", "content": "query"}]
    cfg = AgentConfig(provider=ProviderConfig(model="offline"))
    with AIAgent(cfg) as agent:
        agent.refresh_tools()
        tools = agent._active_tool_defs
        assert tools
        snapshot = json.dumps(tools)
        for client, method in [
            (OpenAIClient(model="gpt-4o"), "build_chat_request_kwargs"),
            (OpenAIClient(model="gpt-5", api_mode="responses"), "build_responses_request_kwargs"),
            (AnthropicClient(model="claude-sonnet-4-6"), "build_request_kwargs"),
            (GoogleGenAIClient(model="gemini-2.5-flash"), "build_request_payload"),
        ]:
            with client:
                build = getattr(client, method)

                def project(build=build):
                    return build(rows, tools=tools)

                reference = json.dumps(project(), ensure_ascii=False)
                runs = timeit.repeat(project, number=100, repeat=args.rounds)
                assert json.dumps(project(), ensure_ascii=False) == reference and json.dumps(tools) == snapshot
                print(json.dumps(dict(
                    protocol=client.api_mode, tools=len(tools), rounds=args.rounds, native=HAS_NATIVE,
                    prepare_ms=round(statistics.median(runs) * 10, 5),
                    payload=hashlib.sha256(reference.encode()).hexdigest(),
                )), flush=True)


if __name__ == "__main__":
    main()
