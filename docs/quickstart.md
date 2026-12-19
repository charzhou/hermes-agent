# 快速入门指南

本指南帮助您在 **5 分钟**内完成 `hermes-core` 的安装、空环境验证、同步与异步流式调用、任务取消、运行中纠偏（`steer()`）、热更新（`reconfigure()` / `areconfigure()`）以及零网络的确定性单元测试编写。

> [!NOTE]
> `hermes-core` 要求 **Python >= 3.14**。顶层模块 `hermes_core` 精选导出了 **72 个核心公共符号**（`len(hermes_core.__all__) == 72`），日常嵌入无需记忆深层子包路径；底层细粒度工具类（如 `ContextCompressor`、`AuxiliaryClient`、`SecretRedactor` 等）可按需从对应子包导入。

---

## 1. 安装与零副作用验证

`hermes-core` 已内置 `openai`、`anthropic`、`google-genai` 与 `mcp` 四个核心依赖（无可选 extras），安装一条命令即可完成：

```bash
uv add hermes-core
# 或
pip install hermes-core
```

若在本仓库内开发调试，请先同步 Python 3.14 虚拟环境，并验证空环境导入无任何副作用且不会提前加载大模型/MCP 底层 SDK：

```bash
uv sync --python 3.14 --group dev

env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -c "
import sys, hermes_core
assert not ({'openai', 'anthropic', 'google', 'mcp', 'httpx2'} & set(sys.modules))
print('hermes_core', hermes_core.__version__, 'exports:', len(hermes_core.__all__))
"
```

---

## 2. 首次同步调用：`chat()` 与 `run_conversation()`

`AIAgent` 推荐使用 `with`（或异步 `async with`）上下文管理器，确保会话结束时自动触发 `on_session_end` 钩子、可选的 `SkillCurator` 技能蒸馏，并安全释放代理自有资源（后台子进程、MCP 连接与自建 HTTP 连接池）：

```python
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    ProviderConfig,
)

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="gpt-4.1",
        api_key="sk-your-key",  # 由宿主显式传入，SDK 绝不隐式读环境变量
        base_url="https://api.openai.com/v1",
    ),
    workspace_dir="/path/to/project",
    approval=ApprovalConfig(mode="deny"),  # 安全起步：禁止未经授权的危险命令与敏感写操作
)

with AIAgent(config) as agent:
    # 1) 简洁模式：直接返回最终助手回复文本
    reply: str = agent.chat("用三句话概括当前项目结构。")
    print(reply)

    # 2) 结构化模式：获取完整 TurnResult（消息轨迹、Token 统计、状态标识等）
    result = agent.run_conversation("列出需要补充单测的模块。")
    print("completed:", result.completed)
    print("api_calls:", result.api_calls)
    print("usage:", result.usage)
    print("final_response:", result.final_response)
```

> [!TIP]
> 在同一 `AIAgent` 实例上连续调用 `chat()` / `run_conversation()` 会自动沿用内部会话历史（`agent.history`）并同步至 `SessionStore`；若需切换到全新会话，请调用 `agent.reset_session()`。

---

## 3. 异步调用与实时事件流：`arun_conversation()` 与 `astream()`

`hermes-core` 通过 `async_bridge` 将同步回合引擎卸载到独立工作线程执行，并保留 `contextvars` 上下文，因此不会阻塞 `asyncio` 事件循环：

- `await agent.arun_conversation(...) -> TurnResult`：适合只需要最终结果且希望与异步 Web 框架协同的场景。
- `async for event in agent.astream(...) -> AsyncIterator[StreamEvent]`：通过线程安全队列实时输出强类型 `StreamEvent`，覆盖全部 17 种 `EventType`。

```python
import asyncio
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    EventType,
    ProviderConfig,
)


async def run_streaming() -> None:
    config = AgentConfig(
        provider=ProviderConfig(
            api_mode=ApiMode.ANTHROPIC,
            model="claude-sonnet-4-6",
            api_key="sk-ant-...",
        ),
        workspace_dir="/path/to/project",
    )

    async with AIAgent(config) as agent:
        async for event in agent.astream("分析性能瓶颈并给出优化方案。"):
            match event.type:
                case EventType.TURN_START:
                    print(f"[开始] turn={event.turn_id}")
                case EventType.THINKING_DELTA:
                    if event.text:
                        print(f"[思考] {event.text}", end="", flush=True)
                case EventType.TEXT_DELTA:
                    if event.text:
                        print(event.text, end="", flush=True)
                case EventType.TOOL_CALL_START:
                    print(f"\n[工具开始] {event.tool_name} id={event.tool_call_id}")
                case EventType.TOOL_CALL_END:
                    print(f"[工具结束] {event.tool_name}")
                case EventType.APPROVAL_REQUIRED:
                    print(f"[等待审批] {event.data}")
                case EventType.COMPRESSION_START:
                    print("[上下文压缩中...]")
                case EventType.SUBAGENT_START:
                    print(f"[派生子智能体] {event.data.get('subagent_id')}")
                case EventType.USAGE:
                    print(f"\n[用量] {event.usage}")
                case EventType.ERROR:
                    print(f"\n[错误] {event.error}")
                case EventType.TURN_END:
                    print(f"\n[完成] turn={event.turn_id}")


asyncio.run(run_streaming())
```

常用 `EventType` 分组速查（共 17 种）：

| 阶段 | 事件类型 |
| --- | --- |
| 回合与迭代 | `TURN_START`、`ITERATION_START`、`STATUS`、`USAGE`、`TURN_END`、`ERROR` |
| 模型流式增量 | `TEXT_DELTA`、`THINKING_DELTA` |
| 工具与人机协同 | `TOOL_CALL_START`、`TOOL_CALL_END`、`TOOL_PROGRESS`、`APPROVAL_REQUIRED`、`CLARIFY_REQUIRED` |
| 上下文与委派 | `COMPRESSION_START`、`COMPRESSION_END`、`SUBAGENT_START`、`SUBAGENT_END` |

---

## 4. 任务取消与中断：`InterruptToken` 与 `agent.interrupt()`

无论是同步线程还是异步任务，`hermes-core` 都提供确定性的协同取消机制：

1. **异步任务自动传播**：取消执行 `arun_conversation()` 的 `asyncio.Task`，或提前 `break` 退出 `astream()`，底层桥接器会自动调用 `agent.interrupt(hard_cancel=True)`。
2. **显式手动中断**：外部控制器（如 UI「停止生成」按钮或超时看门狗）可直接调用 `agent.interrupt(reason="用户点击停止", hard_cancel=True)`，或向 `AIAgent(..., interrupt_token=token)` 注入共享 `InterruptToken`。
3. **自动级联广播**：父智能体中断时会自动向所有运行中的子智能体（`_active_children`）、在途模型流与终端命令广播中断信号，且**不会**将截断的半成品模型输出提交进会话历史。

```python
import asyncio
from hermes_core import AIAgent, AgentConfig, InterruptToken, ProviderConfig


async def cancellable_turn() -> None:
    token = InterruptToken()
    config = AgentConfig(provider=ProviderConfig(model="gpt-4.1", api_key="sk-..."))

    async with AIAgent(config, interrupt_token=token) as agent:
        task = asyncio.create_task(agent.arun_conversation("执行长耗时代码审查。"))
        await asyncio.sleep(0.5)

        # 方式 A：直接取消 asyncio.Task（自动触发 hard_cancel=True）
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            print("任务已安全取消，未污染会话历史。")
```

---

## 5. 回合中纠偏与运行时热更新：`steer()` 与 `reconfigure()`

### 回合中实时纠偏（`agent.steer()`）

当智能体正在多轮工具调用途中时，宿主可从另一线程或协程调用 `agent.steer("改为仅检查 tests/ 目录")`。该纠偏指令会被排入队列，并在**当前工具批次完成后**以带显式标记的独立 `user` 消息注入对话流——**绝不修改 System Prompt**，从而完整保留 Prompt Cache：

```python
# 在工具执行期间由外部 UI / 调度线程调用
queued: bool = agent.steer("优先修复认证模块的单测，忽略格式告警。")
```

### 运行时原子热更新（`agent.reconfigure()` / `await agent.areconfigure()`）

长驻会话无需重建 `AIAgent` 实例，即可动态切换模型、凭据、审批模式、压缩阈值、脱敏规则或技能蒸馏策略：

- **回合边界串行化**：内部获取 `_turn_lock`，确保在途回合完整结束后再原子生效；异步场景请使用 `await agent.areconfigure(...)` 以免阻塞事件循环。
- **校验失败原子回滚**：先构造并校验新 `AgentConfig`，任何 `ValueError` / `TypeError` 均不会修改任何实时子组件状态。
- **默认保护 KV Cache**：默认 `refresh_prompt=False` 保持当前会话的系统提示词字节恒定（新提示词将在 `reset_session()` 后生效）；仅当您明确需要立即重建系统提示词与工具面时传入 `refresh_prompt=True`。

```python
from hermes_core import (
    ApprovalConfig,
    ApprovalDecision,
    CompressionConfig,
    ProviderConfig,
    SkillCuratorConfig,
)

updated_cfg = agent.reconfigure(
    provider=ProviderConfig(model="gpt-4.1-mini", api_key="sk-new-key"),
    approval=ApprovalConfig(mode="ask"),
    approval_handler=lambda req: ApprovalDecision.allow_once("临时放行"),
    compression=CompressionConfig(threshold_ratio=0.65, target_ratio=0.45),
    skill_curator=SkillCuratorConfig(enabled=True, auto_on_session_end=True),
    max_iterations=30,
    system_prompt_append="所有结论需附带代码路径。",
    refresh_prompt=False,  # 设为 True 可在下个回合立即重建 System Prompt
)
print("当前生效模型：", updated_cfg.provider.model)
```

---

## 6. 编写零网络的确定性单元测试（Mock `LLMClient`）

由于 `AIAgent` 支持直接注入 `llm_client`，您可以在单元测试和 CI 中无需 API Key、无需外网，即可端到端验证多轮工具调用、审批拦截、钩子与流式事件：

```python
import json
from typing import Any

from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    InMemorySessionStore,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    ToolCall,
    ToolRegistry,
    UsageInfo,
)


class ScriptedLLMClient(LLMClient):
    """按脚本依次返回固定响应的确定性测试客户端。"""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self._replies = list(replies)
        self.recorded_requests: list[list[dict[str, Any]]] = []

    @property
    def provider_name(self) -> str:
        return "scripted-mock"

    @property
    def model(self) -> str:
        return "mock-v1"

    @property
    def api_mode(self) -> ApiMode:
        return ApiMode.CHAT_COMPLETIONS

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.recorded_requests.append(list(messages))
        resp = self._replies.pop(0)
        on_text_delta = kwargs.get("on_text_delta")
        if callable(on_text_delta) and resp.content:
            on_text_delta(resp.content)
        return resp


def test_custom_tool_round_offline() -> None:
    registry = ToolRegistry()
    registry.register(
        name="lookup_order",
        toolset="erp",
        schema={
            "name": "lookup_order",
            "description": "查询订单状态。",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        handler=lambda args, ctx: json.dumps({"order_id": args["order_id"], "status": "shipped"}),
    )

    mock_llm = ScriptedLLMClient([
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="tc_1", name="lookup_order", arguments='{"order_id": "ORD-42"}')
            ],
            finish_reason="tool_calls",
            usage=UsageInfo(prompt_tokens=80, completion_tokens=15, total_tokens=95),
        ),
        LLMResponse(
            content="订单 ORD-42 当前状态为已发货（shipped）。",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=120, completion_tokens=20, total_tokens=140),
        ),
    ])

    cfg = AgentConfig(
        provider=ProviderConfig(model="mock-v1"),
        enabled_toolsets=("erp",),
        approval=ApprovalConfig(mode="deny"),
    )

    with AIAgent(
        cfg,
        tool_registry=registry,
        session_store=InMemorySessionStore(),
        llm_client=mock_llm,
    ) as agent:
        result = agent.run_conversation("帮我查一下订单 ORD-42")
        assert result.completed is True
        assert result.api_calls == 2
        assert "shipped" in result.final_response
        # 验证两轮请求的 System Prompt 字节级完全一致
        assert mock_llm.recorded_requests[0][0] == mock_llm.recorded_requests[1][0]
```

---

## 下一步阅读

- 深入引擎原理与不变量：[系统架构与核心不变量](./architecture.md)
- 查阅全部配置字段与热更新规则：[配置参考与热更新手册](./configuration.md)
- 对接企业网关与四大协议：[大模型协议与企业网关集成](./providers.md)
- 构建本地或云端生产宿主：[企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md)
