# hermes-core 文档中心

本目录描述 [`core` 分支](../README.md) 的 Python SDK。想了解它与完整 Hermes Agent 应用的关系，或准备从 `main` 移植修复，请先看[差异及跟进指南](./main-tracking.md)。

## 按任务阅读

| 我现在要做什么 | 建议顺序 |
| --- | --- |
| 首次嵌入 SDK | [运行离线示例](./quickstart.md) → [选择模型协议](./providers.md) → [配置与热更新](./configuration.md) |
| 做桌面端或 IDE 插件 | [宿主生命周期与流式界面](./enterprise-harness-guide.md) → [审批与工作区](./security-and-approval.md) → [会话、记忆与技能](./persistence-skills-curator.md) |
| 同一台设备启动多个进程 | [本地 SQLite 的宿主协调](./local-sqlite-workers.md) → [文件工具与注册表](./tools-and-mcp.md) → [后台进程的清理](./subagents-and-terminals.md) |
| 接入云端 Worker | [租户与会话池](./enterprise-harness-guide.md) → [外部服务部署设计](./enterprise-deployment-blueprint.md) → [委托与终端后端](./subagents-and-terminals.md) |
| 排查响应变慢 | [本机基准与对照数据](../benchmarks/README.md) → [预热与连接复用](./providers.md#async-clients) → [线程池配置](./configuration.md#execution-pools) |
| 开发或移植功能 | [架构不变量](./architecture.md) → [main 源码和测试对照](./main-tracking.md#mapping) → [API 参考](./api-reference.md) → [开发验证](../AGENTS.md) |

## SDK 手册

| 文档 | 可查内容 |
| --- | --- |
| [快速入门](./quickstart.md) | 源码构建、模拟模型、同步工具调用、异步流、取消与恢复 |
| [系统架构](./architecture.md) | 模块依赖、回合状态、提示词刷新、压缩和资源生命周期 |
| [配置参考](./configuration.md) | 8 个配置类的 78 个字段、辅助模型、注入项和配置更新 |
| [模型协议与网关](./providers.md) | 四种协议、鉴权与 TLS、工具调用回放、重试和故障转移 |
| [工具、MCP 与钩子](./tools-and-mcp.md) | 注册表、延迟发现、校验与执行、MCP 连接和清理 |
| [安全、审批与脱敏](./security-and-approval.md) | 审批触发条件、模式区别、路径与命令检查、澄清及其限制 |
| [持久化、记忆、技能与蒸馏](./persistence-skills-curator.md) | 历史恢复、SQLite、作用域、持久化错误、技能编辑和复核 |
| [子代理与终端](./subagents-and-terminals.md) | 委托路由、迭代预算、结构化结果、本地执行和自定义后端 |
| [API 参考](./api-reference.md) | `hermes_core.__all__` 中的 72 个名称（含 `__version__`）、公开签名和子包类型 |

## 宿主设计与维护

| 文档 | 适用边界 |
| --- | --- |
| [单机多进程共享本地 SQLite](./local-sqlite-workers.md) | 上层应用领取会话与工作区、移交历史、处理崩溃后的占用记录 |
| [宿主应用集成](./enterprise-harness-guide.md) | 桌面与云端的会话池、定时任务、流式 UI、审计和用量核对 |
| [企业服务端部署蓝图](./enterprise-deployment-blueprint.md) | 自建服务、网关、记忆与知识库的接入设计，含需要宿主镜像和配置的 Compose 模板 |
| [与 Hermes Agent main 的差异及跟进指南](./main-tracking.md) | `origin/main` 与官方 main 的 Git 基线、模块对照、候选修复、增量命令和追踪记录 |

## 从问题定位到示例

- **想看第一轮如何读文件并保存历史**，运行 [basic_harness.py](../examples/basic_harness.py)。
- **多个流同时输出时如何区分会话**，运行 [async_enterprise_harness.py](../examples/async_enterprise_harness.py)。
- **想看审批、技能蒸馏与热更新如何配合**，运行 [local_office_harness.py](../examples/local_office_harness.py)。
- **想看交互与定时任务共用存储**，运行 [cloud_multitenant_harness.py](../examples/cloud_multitenant_harness.py)。示例中的 K8s 后端是模拟实现。
- **按会话分配 Worker 并恢复 SQLite 记录**，运行 [local_worker_pool.py](../examples/local_worker_pool.py)。

这些脚本默认使用离线模型。在仓库根目录完成[环境初始化](./quickstart.md)后，用 `uv run --frozen python examples/basic_harness.py` 运行，替换文件名即可切换场景。
