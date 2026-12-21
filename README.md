# hermes-core

`hermes-core` 是从 Hermes Agent 拆出的 Python 3.14+ SDK。桌面应用、IDE、后台任务和云端 Worker 都可以在自己的进程里创建 `AIAgent`，调用模型、执行工具、保存会话和接收流式事件。当前 [`pyproject.toml`](pyproject.toml) 声明版本 `0.1.0`。

[快速入门](docs/quickstart.md) · [文档中心](docs/index.md) · [API 参考](docs/api-reference.md) · [与 Hermes Agent main 的差异及跟进指南](docs/main-tracking.md)

## 从本仓库运行

源码安装通过 maturin 构建 [Rust / PyO3 扩展](rust/Cargo.toml)，需要 Rust、Cargo 和系统链接器。在仓库根目录执行以下命令。

```bash
uv sync --python 3.14 --group dev --frozen
uv run --frozen python examples/basic_harness.py
```

示例默认使用模拟模型，不需要 API Key。已有匹配平台和 Python 版本的 wheel 时，可以直接安装该文件。直接从源码导入且缺少原生扩展时，[加载器](hermes_core/_accel.py) 使用 Python 实现。构建源码包仍需 Rust 工具链。

## 第一个离线回合

下例用 `LLMClient` 返回固定文本，显式传入空的工具注册表。可直接在上面的开发环境中运行。

```python
from hermes_core import AIAgent, AgentConfig, LLMClient, LLMResponse, ProviderConfig, ToolRegistry


class OfflineClient(LLMClient):
    provider_name = "offline"
    model = "demo"
    api_mode = "chat_completions"

    def complete(self, messages, **kwargs):
        return LLMResponse(content="已收到消息。", model=self.model)


config = AgentConfig(provider=ProviderConfig(model="demo"), session_id="demo-1")
with AIAgent(config, llm_client=OfflineClient(), tool_registry=ToolRegistry()) as agent:
    result = agent.run_conversation("你好")
    assert result.completed, result.failure_reason
    print(result.final_response)
```

接入真实模型时，宿主用 `ProviderConfig` 提供模型、协议、地址和凭证，省略示例里的 `llm_client` 即可使用内置客户端。`chat_completions`、`responses`、`anthropic`、`google_genai` 和 MCP 的依赖随库安装，按需加载。参见[协议与网关](docs/providers.md)。

## 选择调用方式

| 场景 | 入口 | 宿主需要处理的结果 |
| --- | --- | --- |
| 同步脚本 | `agent.chat(text)` | 只需要回复文本时使用 |
| 需要状态、历史或用量 | `agent.run_conversation(text)` | 检查 `TurnResult.completed`、`failure_reason`、`usage` 和 `metadata.get("persistence_errors")` |
| 异步任务 | `await agent.arun_conversation(text)` | 返回相同类型的结果。一个实例上的同步与异步回合串行执行 |
| WebSocket、桌面 UI | `async for event in agent.astream(text)` | 收到 `stream_reset` 时撤销当前迭代的临时输出。以 `TURN_END` 的文本和状态收尾，提前退出时关闭流 |

运行中可用 `steer()` 追加指示或 `interrupt()` 请求停止。同步工具可能仍在执行，宿主需要等它们退出后再移交可写资源。配置变更通过 `reconfigure()` / `areconfigure()` 在回合之间生效。同一会话的系统提示词在压缩或显式指定 `refresh_prompt=True` 时刷新。参见[配置与热更新](docs/configuration.md)。

### 并发服务

四种内置协议都支持原生异步请求。常驻 Worker 可在启动时调用 `await client.awarmup()`，在同一事件循环内[复用客户端](docs/providers.md#async-clients)。只有同步客户端时保留线程执行路径。阻塞模型、工具和存储可分别指定[宿主线程池](docs/configuration.md#execution-pools)。同一实例仍串行执行回合，不同会话用独立 Agent 并发执行。

## SDK 和宿主如何分工

```mermaid
flowchart LR
    Host["宿主 · 身份、调度、配置与资源所有权"] --> Agent["AIAgent · 同步与异步回合"]
    Agent --> Models["LLMClient · 四种协议或自定义客户端"]
    Agent --> Tools["ToolRegistry · 内置、自定义与 MCP 工具"]
    Tools --> Gate["前置钩子与按需审批"]
    Gate --> Backend["工具处理器与终端后端"]
    Agent --> Stores["会话、记忆与技能存储"]
    Agent --> Events["TurnResult / StreamEvent"]
    Events --> Host
```

- **配置与隔离**。宿主注入凭证、租户、工作区和协作者。SDK 不从 `.env`、`config.yaml` 或 `~/.hermes` 加载用户配置。本地终端保留必要的 `PATH` 查询。默认的工具表、钩子、审批、中断和进程状态按实例创建。
- **执行权限**。省略 `tool_registry` 会注册默认内置工具。需要缩小权限时显式创建注册表，只加入获准工具。前置工具钩子异常或超时会阻断调用，需要审批却没有有效处理器时拒绝执行。本地终端使用宿主机权限，远程隔离需要单独实现后端。参见[安全与审批](docs/security-and-approval.md)。
- **持久化**。默认存储在内存中。恢复会话要提供持久存储和相同的 `session_id`。`ScopedSessionStore` 划分会话命名空间，宿主还要隔离记忆、技能、工作区和凭证。保存错误可能与成功回复同时出现，需核对已发生的副作用后再重试。
- **单机多进程**。多个进程可以各自连接同一份本地 SQLite。由宿主协调同一会话和重叠可写工作区，取得执行权后加载最新历史。参见[单机 SQLite 调度示例](docs/local-sqlite-workers.md)。

## 配套示例

| 示例 | 演示内容 |
| --- | --- |
| [basic_harness.py](examples/basic_harness.py) | 同步调用、SQLite、工具审批与钩子 |
| [async_enterprise_harness.py](examples/async_enterprise_harness.py) | 多实例并发与流式消费 |
| [local_office_harness.py](examples/local_office_harness.py) | 工作区、技能目录、智能审批、配置更新与技能蒸馏 |
| [cloud_multitenant_harness.py](examples/cloud_multitenant_harness.py) | 租户作用域、模拟 K8s 后端、定时任务和审计。无需真实集群 |
| [local_worker_pool.py](examples/local_worker_pool.py) | 两个进程按租户和会话分配任务，复用实例，停止后从本地 SQLite 恢复 |

这些脚本均可用 `uv run --frozen python examples/文件名.py` 运行。完整宿主接入见[应用集成指南](docs/enterprise-harness-guide.md)和[部署设计](docs/enterprise-deployment-blueprint.md)。

## 开发与验证

[性能基准](benchmarks/README.md)覆盖本机 HTTP 流式并发、长会话、协议转换、事件交付和 SQLite 写入争用。测试只使用模拟模型和临时数据库。

修改 `rust/` 后先运行 `uv run --frozen maturin develop --release`，避免测试加载旧扩展。在仓库根目录执行以下检查。

```bash
uv run --frozen python -c "from hermes_core._accel import HAS_NATIVE; print('native', HAS_NATIVE)"
uv run --frozen pytest -q -rs
uv run --frozen ruff check hermes_core tests examples benchmarks
env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -B -c "import hermes_core as h; print(h.__version__, len(h.__all__))"
```

最后一条为类 Unix 环境的导入检查，当前应输出 `0.1.0 72`。缺少扩展时检查原生测试的跳过原因。修改公共行为前请阅读 [AGENTS.md](AGENTS.md) 和[架构约束](docs/architecture.md)。跟进 `main` 时先按[差异指南](docs/main-tracking.md)定位相应实现、测试和宿主责任。
