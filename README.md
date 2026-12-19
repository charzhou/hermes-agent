# hermes-core

面向 **Python 3.14+** 的可嵌入、全依赖注入企业级 AI Agent SDK（精炼自 Hermes Agent 核心引擎）。

`hermes-core` 专为企业级双场景打造：**本地办公终端智能体**（Desktop / IDE / 本地 CLI 宿主）与 **云端多租户智能体平台**（微服务 / Worker 集群 / 调度任务）。作为纯进程内 Python 库，它开箱集成 **4 大标准大模型通信协议**（`chat_completions`、`responses`、`anthropic`、`google_genai`）与 **MCP 外部工具协议**（零可选 extras），同时剥离了所有消费级 CLI、Gateway、Bot 与环境隐式状态，将凭证、存储、审批、钩子与沙箱控制权 100% 交还给企业宿主。

---

## 核心工程保障

- **100% 显式依赖注入（零隐式环境读取）**：内核严禁隐式读取 `os.environ`、`.env`、`config.yaml` 或 `~/.hermes`。所有模型凭证、端点、工作区根目录、审批策略、持久化存储、钩子与终端后端均通过不可变冻结配置对象与构造函数参数注入（仅 `terminal_backends/local.py` 存在经审计的最小 `PATH` 解析例外）。
- **零导入期副作用**：在空环境（`env -i HOME=/nonexistent`）下导入 `hermes_core` 及其全部子模块不会写入任何文件、不会创建后台线程、不会发起网络请求，且对内置的 `openai`、`anthropic`、`google-genai`、`mcp` SDK 保持按需懒加载，保证冷启动毫秒级响应。
- **开箱即用、零 Extras 打包**：单条 `uv add hermes-core`（或 `pip install hermes-core`）即可直接启用四大协议与 MCP 客户端支持，不再需要拼接复杂的可选依赖标记；顶层门面仅精选导出 **72 个高频核心符号**，其余底层扩展能力可从对应子包按需导入。
- **严格单实例并发隔离**：无任何可变进程级全局工具表、钩子表、会话白名单或进程表。单进程与单 `asyncio` 事件循环内可并发运行任意数量的 `AIAgent` 实例，配合 `ScopedSessionStore`、`RLock` 与独立 `InterruptToken` 实现严格多租户隔离。
- **字节级稳定的 System Prompt 与 Prompt Caching**：系统提示词在会话启动时一次性构建为三层结构并在多轮对话中保持字节恒定，仅在上下文压缩边界或显式调用 `reconfigure(..., refresh_prompt=True)` 时重建；子目录规范提示挂载于工具返回，中途中途纠偏（`steer()`）通过独立 `user` 行注入，最大化 Anthropic 与 OpenAI 的 KV Cache 命中率。
- **默认失败关闭（Fail-Closed）安全边界**：多层纵深防御覆盖命令与环境变量危险检测、工作区 `realpath` 越界与敏感文件拦截、锚定白名单、4 模式 `ApprovalGate`（`auto` / `ask` / `deny` / `smart`）、`pre_tool_call` 异常与超时阻断、`SecretRedactor` 全链路脱敏以及父进程优先的后台进程树清理。

---

## 整体架构一览

```mermaid
flowchart TD
    Host["企业宿主应用 (本地办公端 / 云端多租户 Worker)"]
    Agent["AIAgent 门面与回合引擎 (hermes_core.agent)"]
    Config["不可变冻结配置 (hermes_core.config)"]
    Events["强类型流式事件 (hermes_core.events)"]

    subgraph CoreSubsystems["内核解耦子系统 (100% 单实例注入)"]
        Providers["四协议模型层 (hermes_core.providers)"]
        Tools["工具注册与执行管道 + MCP (hermes_core.tools)"]
        Approval["审批与安全策略层 (hermes_core.approval)"]
        Persistence["会话 / 记忆 / 技能存储 (hermes_core.persistence)"]
        Terminals["本地终端与可插拔沙箱 (hermes_core.terminal_backends)"]
        Runtime["协议 ABC / HookRegistry / 脱敏 / 中断 (hermes_core.runtime)"]
    end

    Host --> Config
    Host --> Agent
    Agent --> Events
    Events --> Host
    Agent --> Providers
    Agent --> Tools
    Agent --> Approval
    Agent --> Persistence
    Agent --> Terminals
    Agent --> Runtime
    Tools --> Approval
    Tools --> Terminals
    Tools --> Persistence
    Tools --> Runtime
```

### 包目录结构（共 71 个 Python 模块）

```text
hermes_core/                     # 71 .py 文件，顶层精选导出 72 个公共符号
├── __init__.py                  # 顶层 SDK 门面（__version__ 与 72 个核心符号）
├── config.py                    # 8 个冻结配置 dataclass（共 78 个字段）
├── events.py                    # EventType（17 种事件）与不可变 StreamEvent
├── runtime/            (9)      # 扩展协议/ABC、HookRegistry、InterruptToken、SecretRedactor、TLS、超时
├── persistence/        (4)      # InMemory* 存储、DirectorySkillSource、SQLiteSessionStore(WAL+FTS5)、ScopedSessionStore
├── providers/          (8)      # OpenAI(Chat+Responses)、Anthropic、Google GenAI、ClientFactory、ErrorClassifier、Metadata
├── approval/           (6)      # 危险命令/环境/读写检测、ApprovalGate(auto/ask/deny/smart)、SmartApprovalEvaluator、ClarifyGate
├── terminal_backends/  (6)      # TerminalBackend ABC、LocalTerminalBackend、TerminalBackendFactory、ProcessRegistry、PTY
├── tools/             (21)      # ToolRegistry、ToolExecutor、BM25 Tool Search、9 组内置工具、MCPClientManager
└── agent/             (14)      # AIAgent、Turn Loop、Prompt Builder/Caching、Compression、SkillCurator、Subagents、Async Bridge
```

---

## 安装

要求 **Python >= 3.14**。所有核心大模型协议与 MCP 支持均已内置，无需额外可选依赖：

```bash
# 使用 uv 安装
uv add hermes-core

# 或使用 pip 安装
pip install hermes-core
```

本仓库本地开发与验证命令：

```bash
# 初始化 / 同步 Python 3.14 开发环境
uv sync --python 3.14 --group dev

# 运行完整测试套件（架构不变量、运行时、持久化、审批、终端、协议、工具、端到端）
uv run pytest

# 静态代码检查
uv run ruff check hermes_core tests examples

# 空环境零副作用导入校验
env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -c "import hermes_core; print(hermes_core.__version__, len(hermes_core.__all__))"
```

---

## 快速上手

### 1. 同步调用（本地办公 / 脚本嵌入）

```python
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    ApprovalDecision,
    ApprovalRequest,
    HookRegistry,
    InMemoryMemoryStore,
    ProviderConfig,
    SQLiteSessionStore,
    TerminalConfig,
)


def approve_policy(req: ApprovalRequest) -> ApprovalDecision:
    if req.tool_name in {"write_file", "patch"}:
        return ApprovalDecision.allow_once("允许工作区内文件变更")
    return ApprovalDecision.deny(f"宿主策略拒绝：{req.reason}")


hooks = HookRegistry()
hooks.register(
    "post_tool_call",
    lambda tool_name, duration_ms=0.0: print(f"[audit] {tool_name} ({duration_ms:.1f}ms)"),
)

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,  # 可选 RESPONSES / ANTHROPIC / GOOGLE_GENAI
        model="gpt-4.1",
        api_key="sk-...",  # 由宿主或 KMS 显式注入
        base_url="https://llm-gateway.internal/v1",  # 可选企业模型网关地址
    ),
    workspace_dir="/path/to/workspace",
    terminal=TerminalConfig(backend="local", env={"APP_ENV": "staging"}),
    approval=ApprovalConfig(mode="ask"),
)

with SQLiteSessionStore("/path/to/sessions.db") as sessions:
    with AIAgent(
        config,
        session_store=sessions,
        memory_store=InMemoryMemoryStore({"team": "platform"}),
        hook_registry=hooks,
        approval_handler=approve_policy,
    ) as agent:
        result = agent.run_conversation("检查工作区代码并总结待办事项。")
        print(result.final_response)
```

### 2. 异步流式输出与实时取消（云端服务端 / WebSocket / SSE）

```python
import asyncio
from hermes_core import AIAgent, AgentConfig, EventType, ProviderConfig


async def main() -> None:
    config = AgentConfig(
        provider=ProviderConfig(model="gpt-4.1", api_key="sk-..."),
        workspace_dir="/path/to/workspace",
    )
    async with AIAgent(config) as agent:
        async for event in agent.astream("运行单元测试并解释失败原因。"):
            if event.type is EventType.TEXT_DELTA and event.text:
                print(event.text, end="", flush=True)
            elif event.type is EventType.TOOL_CALL_START:
                print(f"\n[调用工具] {event.tool_name}")
            elif event.type is EventType.TURN_END:
                print("\n--- 回合结束 ---")


asyncio.run(main())
```

当外部取消执行 `arun_conversation()` 的协程任务或提前退出 `astream()` 迭代器时，框架会自动触发 `agent.interrupt(hard_cancel=True)`，立即中止在途模型流、终端命令与所有派生子智能体。

### 3. 运行时热更新（`reconfigure` / `areconfigure`）

在保留完整对话历史与 KV Prompt Cache 的前提下，线程安全地于回合边界动态切换模型、凭证、审批模式、处理器或压缩阈值（配置校验失败时自动原子回滚）：

```python
from hermes_core import ApprovalConfig, ProviderConfig

# 同步热更新（默认 refresh_prompt=False 保护现有 KV Cache 不被破坏）
agent.reconfigure(
    provider=ProviderConfig(model="gpt-4.1-mini", api_key="sk-new"),
    approval=ApprovalConfig(mode="auto"),
    max_iterations=40,
)

# 异步场景使用 areconfigure()，等待在途回合结束时不阻塞事件循环
# await agent.areconfigure(approval=ApprovalConfig(mode="ask"), approval_handler=my_handler)
```

---

## 完整文档导航

面向架构师、本地办公端研发、云端多租户平台研发与插件开发者的中文工程文档体系位于 `docs/`：

| 文档 | 内容定位 |
| --- | --- |
| [文档中心与阅读路径](docs/index.md) | 角色化阅读指南、双场景定位与全站文档索引 |
| [快速入门指南](docs/quickstart.md) | 5 分钟上手：同步/异步流式、取消与纠偏、运行时热更新、离线 Mock 单测 |
| [系统架构与核心不变量](docs/architecture.md) | 分层架构、Turn Loop 状态机、3 层 Prompt Caching、4 阶段上下文压缩、并发隔离与不变量清单 |
| [配置参考与热更新手册](docs/configuration.md) | 全部 8 个配置 dataclass（78 字段）权威字典、辅助路由解析、`reconfigure()` 与双场景预设 |
| [大模型协议与企业网关集成](docs/providers.md) | 4 大协议对比、网关免 Key 透传鉴权、企业私有 CA / mTLS、`ErrorClassifier` 与故障转移 |
| [工具系统、MCP 与生命周期钩子](docs/tools-and-mcp.md) | `ToolRegistry` / `ToolExecutor` 管道、自定义工具、内置工具集、BM25 延迟发现、MCP 与 `HookRegistry` |
| [安全审批与密钥脱敏](docs/security-and-approval.md) | 纵深防御、4 模式 `ApprovalGate`（含 `smart` LLM 审批）、命令/环境/文件防线、`ClarifyGate` 与 `SecretRedactor` |
| [持久化、记忆、技能与自动蒸馏](docs/persistence-skills-curator.md) | `SQLiteSessionStore`（WAL+FTS5）、`ScopedSessionStore` 多租户隔离、`MemoryStore`、`SkillSource` 与 `SkillCurator` |
| [子智能体委托与可插拔终端沙箱](docs/subagents-and-terminals.md) | `DelegationRunner`、`ScopedIterationBudget`、`output_schema`、`LocalTerminalBackend`、`ProcessRegistry` 与 K8s/MicroVM 沙箱插件 |
| [企业级宿主架构蓝图（本地 + 云端）](docs/enterprise-harness-guide.md) | 冷热会话池、三层定时任务（Cron）模式、IM/桌面 UI 接入、可观测审计计费与外部能力替换 |
| [全服务端选型与单机 Docker Compose 部署方案](docs/enterprise-deployment-blueprint.md) | 办公全服务端方案：`Higress` + `Honcho` + `WeKnora` + 企业算力网关集中配置、三层网络隔离与单机编排模板 |
| [完整 API 参考](docs/api-reference.md) | 与实时源码精确同步的 72 个顶层导出符号及各子包核心类/方法签名速查 |

---

## 可运行示例

以下 4 个示例默认均采用确定性 Mock `LLMClient` **完全离线运行**（无需外部网络或真实 API Key），可直接执行体验：

| 示例文件 | 适用场景与核心演示 | 运行命令 |
| --- | --- | --- |
| [basic_harness.py](examples/basic_harness.py) | 同步基础宿主：`SQLiteSessionStore`、`InMemoryMemoryStore`、审批策略与审计钩子（支持 `--api-key` 切真实端点） | `uv run python examples/basic_harness.py` |
| [async_enterprise_harness.py](examples/async_enterprise_harness.py) | 并发多租户异步流式：单事件循环隔离多租户 `ToolRegistry` / `HookRegistry` 与 `astream()` | `uv run python examples/async_enterprise_harness.py` |
| [local_office_harness.py](examples/local_office_harness.py) | 本地办公桌面端全栈：本地终端、`DirectorySkillSource`、`smart` 审批、会话结束自动 `SkillCurator` 蒸馏与热更新 | `uv run python examples/local_office_harness.py` |
| [cloud_multitenant_harness.py](examples/cloud_multitenant_harness.py) | 云端多租户平台全栈：自定义 K8s 沙箱插件、共享 SQLite + `ScopedSessionStore`、定时任务工具、审计计费与并发流式 | `uv run python examples/cloud_multitenant_harness.py` |
