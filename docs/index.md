# hermes-core 文档中心

欢迎查阅 `hermes-core` 企业级 AI Agent SDK 技术文档。`hermes-core` 面向 **Python 3.14+**，以「纯库形态、全依赖注入、零隐式环境读取、零全局状态」为设计基石，为企业内部**本地办公端**与**云端多租户智能体平台**提供开箱即用的核心代理引擎。

> [!TIP]
> 全部文档中的 API 签名、配置字段与行为约束均与当前代码库实时同步。返回项目首页请参阅 [README.md](../README.md)。

---

## 核心设计哲学

`hermes-core` 在架构上严格区分 **核心智能体引擎（SDK 职责）** 与 **业务宿主基础设施（企业平台职责）**：

1. **宿主掌控一切外部依赖**：API Key、企业网关地址、KMS 密钥、数据库事务、多租户鉴权、IM 通道与定时调度器均由宿主按需注入；SDK 内部不读取任何 `os.environ`、`.env` 或本地家目录配置文件。
2. **协议与扩展面向接口编程**：模型协议（`LLMClient`）、会话存储（`SessionStore`）、长期记忆（`MemoryStore`）、技能库（`SkillSource`）、安全审批（`ApprovalHandler`）、人工澄清（`ClarifyHandler`）、上下文压缩（`ContextEngine`）、子智能体路由（`DelegationProvider`）、技能蒸馏复核（`CuratorReviewHandler`）以及执行沙箱（`TerminalBackend`）全部以抽象基类或 Protocol 解耦。
3. **高集成、低启动开销**：`openai`、`anthropic`、`google-genai` 与 `mcp` 均直接纳入核心依赖（零可选 extras），同时严格保持适配器内部按需懒加载，确保冷启动零副作用。
4. **安全与缓存默认最优**：审批与前置工具钩子默认失败关闭（Fail-Closed）；系统提示词默认字节级稳定，最大程度提升长会话与多工具回合的 Prompt Caching 命中率。

---

## 角色化阅读路径

根据您的团队分工，建议按以下顺序阅读对应文档：

### 1. 系统架构师 / 技术负责人

关注整体分层边界、多租户隔离、冷热生命周期与双场景落地蓝图：

1. [系统架构与核心不变量](./architecture.md) — 理解分层边界、Turn Loop 状态机、Prompt Caching 与硬不变量
2. [企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md) — 掌握冷热会话池、Cron 三层模式、IM/UI 接入与审计计费
3. [全服务端选型与单机 Docker Compose 部署方案](./enterprise-deployment-blueprint.md) — 查看 `Higress` + `Honcho` + `WeKnora` + 企业算力网关单机全栈落地蓝图
4. [安全审批与密钥脱敏](./security-and-approval.md) — 评审纵深防御模型、Fail-Closed 审批与脱敏防线
5. [配置参考与热更新手册](./configuration.md) — 审阅 8 个不可变配置模型与双场景生产预设

### 2. 本地办公终端研发工程师（Desktop / IDE / 个人助理）

关注快速嵌入、本地文件与终端执行、`SQLiteSessionStore`、`smart` 审批与本地技能自动沉淀：

1. [快速入门指南](./quickstart.md) — 5 分钟跑通同步/异步调用与离线单测
2. [配置参考与热更新手册](./configuration.md) — 使用本地办公端推荐配置与运行时 `reconfigure()`
3. [持久化、记忆、技能与自动蒸馏](./persistence-skills-curator.md) — 接入 `SQLiteSessionStore`、`DirectorySkillSource` 与 `SkillCurator`
4. [安全审批与密钥脱敏](./security-and-approval.md) — 配置工作区边界、`ask` / `smart` 审批与 `ClarifyGate`
5. 实战代码：[examples/local_office_harness.py](../examples/local_office_harness.py)

### 3. 云端多租户平台研发工程师（SaaS / Worker 集群）

关注多租户并发隔离、企业模型网关、远程容器沙箱、流式推送与可观测计费：

1. [企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md) — 设计租户会话池、模板配置组装与 KMS 动态注密
2. [大模型协议与企业网关集成](./providers.md) — 对接内网网关、免 Key 透传鉴权、私有 CA / mTLS 与故障转移
3. [持久化、记忆、技能与自动蒸馏](./persistence-skills-curator.md) — 使用 `ScopedSessionStore` 或实现企业数据库 `SessionStore`
4. [子智能体委托与可插拔终端沙箱](./subagents-and-terminals.md) — 编写 K8s / MicroVM `TerminalBackend` 插件与子任务并发调度
5. 实战代码：[examples/cloud_multitenant_harness.py](../examples/cloud_multitenant_harness.py)

### 4. 工具、MCP 与沙箱插件开发者

关注自定义工具注册、参数校验、MCP 服务器挂载与终端后端扩展：

1. [工具系统、MCP 与生命周期钩子](./tools-and-mcp.md) — 掌握 `ToolRegistry`、`ToolExecutor`、BM25 延迟发现、MCP 与 `HookRegistry`
2. [子智能体委托与可插拔终端沙箱](./subagents-and-terminals.md) — 实现 `TerminalBackend`、`TerminalBackendFactory` 与 `DelegationProvider`
3. [完整 API 参考](./api-reference.md) — 查阅全部公开符号、类与方法精确签名

---

## 全站文档地图

```mermaid
flowchart LR
    Index["文档中心 (index.md)"]
    Quickstart["快速入门 (quickstart.md)"]
    Arch["系统架构 (architecture.md)"]
    Config["配置与热更新 (configuration.md)"]
    Providers["大模型协议与网关 (providers.md)"]
    Tools["工具、MCP 与钩子 (tools-and-mcp.md)"]
    Security["安全审批与脱敏 (security-and-approval.md)"]
    Persist["持久化、技能与蒸馏 (persistence-skills-curator.md)"]
    Subagents["子智能体与沙箱 (subagents-and-terminals.md)"]
    Harness["企业宿主实战蓝图 (enterprise-harness-guide.md)"]
    Deploy["全服务端单机部署 (enterprise-deployment-blueprint.md)"]
    API["完整 API 参考 (api-reference.md)"]

    Index --> Quickstart
    Index --> Arch
    Index --> Harness
    Arch --> Config
    Arch --> Providers
    Arch --> Tools
    Arch --> Security
    Arch --> Persist
    Arch --> Subagents
    Harness --> Deploy
    Harness --> API
```

| 序号 | 文档 | 主题摘要 |
| --- | --- | --- |
| 01 | [快速入门指南](./quickstart.md) | 安装验证、同步 `chat()` / `run_conversation()`、异步 `arun_conversation()` / `astream()`、中断与纠偏、热更新与离线 Mock 测试 |
| 02 | [系统架构与核心不变量](./architecture.md) | 包依赖层次、Turn Loop 全流程、3 层 Prompt Caching、4 阶段上下文压缩、消息流修复、并发隔离与 `test_invariants.py` 约束 |
| 03 | [配置参考与热更新手册](./configuration.md) | 8 个冻结配置类（78 字段）明细、辅助模型路由与工作区解析、`AIAgent` 依赖注入参数、`reconfigure()` / `areconfigure()` 与预设模板 |
| 04 | [大模型协议与企业网关集成](./providers.md) | OpenAI（Chat/Responses）、Anthropic、Google GenAI 四协议详解、网关免 Key 鉴权、私有 CA/mTLS、`ErrorClassifier` 与路由故障转移 |
| 05 | [工具系统、MCP 与生命周期钩子](./tools-and-mcp.md) | `ToolRegistry` / `ToolExecutor` 执行管线、9 组内置工具与 13 工具集、BM25 延迟发现、MCP 多传输接入与 `HookRegistry`（9 类钩子） |
| 06 | [安全审批与密钥脱敏](./security-and-approval.md) | 纵深防御架构、4 模式 `ApprovalGate` 与 `SmartApprovalEvaluator`、命令/环境/读写规则、`ClarifyGate`、`SecretRedactor` 与生产清单 |
| 07 | [持久化、记忆、技能与自动蒸馏](./persistence-skills-curator.md) | `SQLiteSessionStore`（WAL+FTS5+无损 sidecar）、`ScopedSessionStore`、`MemoryStore`、`DirectorySkillSource` 与 `SkillCurator` 蒸馏闭环 |
| 08 | [子智能体委托与可插拔终端沙箱](./subagents-and-terminals.md) | `DelegationRunner`、共享 `ScopedIterationBudget`、`output_schema`、`LocalTerminalBackend`、`ProcessRegistry` 与自定义 K8s/MicroVM 沙箱教程 |
| 09 | [企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md) | 双场景拓扑、冷热 `AIAgent` 会话池、三层 Cron 定时任务、IM/桌面 UI 流式对接、审计计费与外部工具替代方案 |
| 10 | [全服务端选型与单机 Docker Compose 部署方案](./enterprise-deployment-blueprint.md) | 办公全服务端选型（`Higress` + `Honcho` + `WeKnora` + 企业算力网关集中路由）、三层网络隔离与单机 Compose 编排模板 |
| 11 | [完整 API 参考](./api-reference.md) | 顶层 `hermes_core` 全部 72 个导出符号索引与 9 大子包核心接口方法签名参考 |

---

## 配套离线示例清单

| 示例 | 说明 |
| --- | --- |
| [examples/basic_harness.py](../examples/basic_harness.py) | 最小同步企业宿主：文件读取、`SQLiteSessionStore`、`HookRegistry` 与审批回调 |
| [examples/async_enterprise_harness.py](../examples/async_enterprise_harness.py) | 单事件循环并发多租户：`ToolRegistry` 隔离、`astream()` 实时事件消费 |
| [examples/local_office_harness.py](../examples/local_office_harness.py) | 本地办公终端完整宿主：`DirectorySkillSource`、`smart` 审批、`SkillCurator` 自动蒸馏与热更新 |
| [examples/cloud_multitenant_harness.py](../examples/cloud_multitenant_harness.py) | 云端多租户完整宿主：自定义 K8s 沙箱、`ScopedSessionStore`、Cron 工具与计费审计钩子 |
