# 快速入门

先用离线客户端验证模型、工具、存储和事件之间的调用顺序，再接入真实模型。第 2 至 5 节的 Python 代码可按顺序放进同一文件运行，使用临时本地数据库，无需 API 密钥。若在已有事件循环中运行，把 `asyncio.run(...)` 换成直接 `await`。

## 1. 安装与导入

要求 Python 3.14 或更新版本。在仓库根目录使用 `uv` 同步锁定依赖。源码安装由 maturin 构建 PyO3 扩展，需要 Rust、Cargo 和系统链接器。安装适配当前平台的预编译 wheel 时可以跳过本地编译。

```bash
uv sync --python 3.14 --group dev --frozen
uv run --frozen python -c "import hermes_core as h; print(h.__version__, len(h.__all__))"
uv run --frozen python examples/basic_harness.py
```

当前版本的导入检查应输出 `0.1.0 72`。修改 `rust/` 后用 `uv run maturin develop --release` 重建扩展。直接从源码导入且未加载扩展时会使用 Python 实现。SDK 按需导入 OpenAI、Anthropic、Google GenAI 和 MCP 的底层依赖。

## 2. 跑通一个带工具的同步回合

使用空的 `ToolRegistry`，只注册一个订单查询工具。脚本客户端先要求调用工具，再读取工具结果并回复。模型接收的两次请求应带相同的系统提示词。

```python
import json

from hermes_core import (
    AIAgent, AgentConfig, LLMClient, LLMResponse, ProviderConfig,
    ToolCall, ToolRegistry, UsageInfo,
)


class DemoClient(LLMClient):
    provider_name = "offline"
    model = "order-demo"
    api_mode = "chat_completions"

    def __init__(self):
        self.prompts = []

    def complete(self, messages, **options):
        self.prompts.append(messages[0]["content"])
        usage = UsageInfo(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        last = messages[-1]
        if last["role"] == "user" and "ORD-42" in last["content"]:
            return LLMResponse(
                tool_calls=[ToolCall("order-1", "lookup_order", '{"order_id":"ORD-42"}')],
                finish_reason="tool_calls",
                usage=usage,
            )
        if last["role"] == "tool":
            order = json.loads(last["content"])
            text = f'{order["order_id"]} {order["status"]}'
        else:
            text = "请提供订单号。"
        callback = options.get("on_text_delta")
        if callback:
            callback(text[:3])
            callback(text[3:])
        return LLMResponse(content=text, usage=usage)


def order_tools():
    registry = ToolRegistry()
    registry.register(
        name="lookup_order",
        toolset="erp",
        schema={
            "name": "lookup_order",
            "description": "查询订单状态",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        handler=lambda args: json.dumps({"order_id": args["order_id"], "status": "shipped"}),
    )
    return registry


def demo_config():
    return AgentConfig(
        provider=ProviderConfig(model="order-demo"),
        session_id="order-help",
        enabled_toolsets=("erp",),
    )


def test_custom_tool_round_offline():
    client = DemoClient()
    with AIAgent(demo_config(), llm_client=client, tool_registry=order_tools()) as agent:
        result = agent.run_conversation("查询订单 ORD-42")
        assert result.completed and result.api_calls == 2
        assert result.final_response == "ORD-42 shipped"
        assert result.usage["total_tokens"] == 24
        assert client.prompts[0] == client.prompts[1]
        print(result.final_response)
        assert agent.chat("还需要哪些信息？") == "请提供订单号。"


test_custom_tool_round_offline()
```

`chat()` 只返回文本。需要处理失败、中断或保存异常时，优先使用 `run_conversation()` 并检查以下字段。

| 字段 | 宿主应做什么 |
| --- | --- |
| `completed` | 确认是否得到完整回答。未完成时检查 `interrupted`、`failure_reason`、`error` 和可能保留的部分文本 |
| `metadata.get("persistence_errors")` | 存储可能只写入部分数据。先核对存档及工具副作用，避免重复执行 |
| `usage` | 统计本轮主模型已返回的用量。辅助请求和子任务另行记录 |
| `pending_steer` | 处理没能在本回合提交的纠偏消息 |

## 3. 从本地 SQLite 恢复

下面关闭第一个实例，用相同的租户、会话 ID 和数据库构造第二个实例。宿主在外层管理数据库连接，检查提示词和累计用量是否随会话恢复。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from hermes_core import SQLiteSessionStore, ScopedSessionStore

with TemporaryDirectory() as tmp, SQLiteSessionStore(Path(tmp) / "sessions.db") as store:
    scoped = ScopedSessionStore(store, "tenant-a")
    with AIAgent(demo_config(), session_store=scoped, llm_client=DemoClient(),
                 tool_registry=order_tools()) as first:
        turn = first.run_conversation("查询 ORD-42", system_message="保留原始订单编号。")
        assert turn.completed and not turn.metadata.get("persistence_errors")
        saved_prompt = first.system_prompt

    with AIAgent(demo_config(), session_store=scoped, llm_client=DemoClient(),
                 tool_registry=order_tools()) as resumed:
        assert resumed.system_prompt == saved_prompt
        assert resumed.session_usage["total_tokens"] == 24
        assert resumed.history[-1]["content"] == "ORD-42 shipped"
        resumed.reset_session("new-request")
        assert not resumed.history
```

**同机多进程由宿主分配执行权。** 各进程独立打开同一本地 SQLite 文件。按 `(tenant_id, session_id)` 排队，共享写入范围还要协调工作区。取得执行权后再构造 Agent，避免复用旧历史。等待模型和审批时不要持有数据库写事务。见[单机多进程接入指南](./local-sqlite-workers.md)。

## 4. 接收流式事件

只要结果时调用 `await agent.arun_conversation(...)`。需要增量、工具状态或交互通知时，遍历 `agent.astream(...)`。同一实例的同步和异步回合串行执行。多会话服务可在每个 Worker 中[预热内置客户端](./providers.md#async-clients)，再给独立会话分配各自的 Agent。

```python
import asyncio
from contextlib import aclosing
from hermes_core import EventType


async def run_streaming():
    async with AIAgent(demo_config(), llm_client=DemoClient(), tool_registry=order_tools()) as agent:
        previews = {}
        async with aclosing(agent.astream("查询 ORD-42")) as stream:
            async for event in stream:
                match event.type:
                    case EventType.TEXT_DELTA:
                        previews.setdefault(event.iteration, []).append(event.text or "")
                    case EventType.STATUS if event.data.get("phase") == "stream_reset":
                        previews.pop(event.iteration, None)
                    case EventType.TOOL_CALL_START | EventType.TOOL_CALL_END:
                        print(event.type, event.tool_name, event.tool_call_id)
                    case EventType.APPROVAL_REQUIRED | EventType.CLARIFY_REQUIRED:
                        print("等待宿主处理", event.turn_id, event.tool_call_id)
                    case EventType.TURN_END:
                        if event.data.get("persistence_errors"):
                            print("保存异常", event.data["persistence_errors"])
                        if event.data.get("completed"):
                            print("最终回答", event.text)
                        else:
                            print("回合未完成", event.error)

        await agent.areconfigure(max_iterations=20)
        result = await agent.arun_conversation("请继续")
        assert result.completed


asyncio.run(run_streaming())
```

- 正文和思考增量都带有 `event.data["attempt_id"]`。若部分内容发出后在同一迭代内重试，`stream_reset` 指示消费者清除该迭代的临时内容。最终回答以 `TURN_END.text` 和完成标志为准。
- 事件缓冲积压达到 1024 条时，工作线程等待消费者。事件循环内的同步突发可以暂时超过这个水位。及时消费，提前退出时用 `aclosing` 关闭流。
- 审批和澄清事件只通知宿主。实际决定通过 `approval_handler` 或 `clarify_handler` 返回。同步回调可能运行在工作线程或事件循环，应尽快返回。
- 取消正在执行的 `arun_conversation()` 任务，或提前关闭仍在执行的流，会对所属回合发出硬取消信号。收到 `TURN_END` 后再关闭旧流不会中断下一轮。手动停止可用 `agent.interrupt(reason="用户停止", hard_cancel=True)`。自定义同步操作需要主动响应中断，已执行的写入不会自动回滚。

## 5. 纠偏与热更新

工具批次执行期间可从外部调用 `agent.steer("只查最近一个订单")`。有效指令会排队，在可用的迭代中作为独立用户消息送达。需要长期改变行为时，用 `reconfigure()` 更新配置。

```python
with AIAgent(demo_config(), llm_client=DemoClient(), tool_registry=order_tools()) as agent:
    agent.chat("开始")
    before = agent.system_prompt
    agent.reconfigure(max_iterations=20, system_prompt_append="回复中保留订单号。")
    assert agent.system_prompt == before
    agent.reconfigure(refresh_prompt=True)
    agent.chat("继续")
    assert "回复中保留订单号。" in agent.system_prompt
```

默认保留已构建的系统提示词和工具列表，成功压缩或新会话开始时重新解析。需要下一回合立即应用时传 `refresh_prompt=True`。热更新会等待回合结束，请从回合外发起。异步服务使用 `await agent.areconfigure(...)`。

退出上下文会关闭 Agent。还有活动回合时先请求取消，等回合退出后再释放自建资源。宿主应等回合结束再关闭注入的客户端与存储。

## 6. 换成真实模型

使用内置适配器时省略 `llm_client`，由宿主传入模型名和凭证。下例使用空工具注册表，只发送文本。定义函数本身不会联网，调用它会向所配置的模型发出真实请求，可能产生费用。

```python
from hermes_core import AIAgent, AgentConfig, ProviderConfig, ToolRegistry, TurnResult


def ask_model(model: str, api_key: str, question: str) -> TurnResult:
    config = AgentConfig(provider=ProviderConfig(model=model, api_key=api_key))
    with AIAgent(config, tool_registry=ToolRegistry()) as agent:
        return agent.run_conversation(question)
```

[接口参考](./api-reference.md) · [配置与热更新](./configuration.md) · [模型协议与网关](./providers.md) · [架构与执行边界](./architecture.md)
