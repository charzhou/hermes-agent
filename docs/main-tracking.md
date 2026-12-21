# hermes-core 与 Hermes Agent main 的差异及跟进指南

维护 `core` 时，先从 Hermes Agent 的提交和测试提取要保证的行为，再到下表定位 SDK 入口。两边仍有同名的 `AIAgent`、工具和存储概念，但调用约定、状态归属、数据格式已经分开。**按行为移植，保持 `hermes_core` 的公开接口和实例隔离。** 整支合并会把已拆出的应用层重新带回来。

- [对比基线](#baseline) · [架构与接口差异](#contracts) · [源码和测试对照](#mapping)
- [本轮候选改动](#candidates) · [下次检查命令](#update) · [移植与记录](#record)

<a id="baseline"></a>
## 1. 对比基线

2026-12-20 核对了两个远端的 `refs/heads/main`。下文的 `origin/main` 指本仓库主线，`官方 main` 指 NousResearch 公开主线。两者分开记录，便于官方修复尚未进入本仓库时提前评估。

**下次跟进起点（2026-12-20 23:08 UTC+8）** 为 `origin/main` 的 `d77eef08a7` 和官方 main 的 [`02b8f3353462c1c459ea987b9c665aba91518ca3`](https://github.com/NousResearch/hermes-agent/tree/02b8f3353462c1c459ea987b9c665aba91518ca3)。初次对比后，官方线又增加 21 个提交，已另列[增量核对结果](#delta)。下表保留初次对比的固定快照，便于复算。

| 标记 | 该次检查使用的提交 | 用法 |
| --- | --- | --- |
| `BASE` | [`364f6582025d4c9c85690e1030924699f175b02d`](https://github.com/NousResearch/hermes-agent/commit/364f6582025d4c9c85690e1030924699f175b02d) | `core` 与两条 main 各自的共同祖先，用于追溯最初的行为 |
| `CORE` | [`af83586a4867dc808b0c1d642e9bba79cfdd4583`](https://github.com/charzhou/hermes-agent/tree/af83586a4867dc808b0c1d642e9bba79cfdd4583) | 初次对比时的 `core` 提交，用于复算下表的历史统计 |
| SDK 历史快照 | [`d0031499d0000c55459ef36dbbbe1638e47b9dc3`](https://github.com/charzhou/hermes-agent/tree/d0031499d0000c55459ef36dbbbe1638e47b9dc3) | 首次跟进 main 时的修复与回归测试。后续性能改动另见[基准与复现](../benchmarks/README.md) |
| `FORK` | [`d77eef08a741dc5b1475c1b1596fba3f4a5b2bf5`](https://github.com/charzhou/hermes-agent/tree/d77eef08a741dc5b1475c1b1596fba3f4a5b2bf5) | `origin/main` 本次观察到的位置 |
| `PUBLIC` | [`f66d9bf540d4422931dd41ea06590847d42f41c3`](https://github.com/NousResearch/hermes-agent/tree/f66d9bf540d4422931dd41ea06590847d42f41c3) | 官方 main 本次观察到的位置 |

从 `BASE` 到 `CORE` 的两个提交分别是 SDK 拆分（`9d33dfb273`）和原生异步回合、Rust 加速（`af83586a48`）。随后的 `d0031499d0` 包含回合收尾、持久化修复、协议校验、MCP 生命周期、文件并发及对应回归测试。可用 `git diff af83586a48 d0031499d0 -- hermes_core/ rust/src/ tests/` 查看这批变更。

| 比较方向（左 → 右） | 仅左侧 / 仅右侧提交数 | 指定范围内有净变化的文件数 |
| --- | ---: | ---: |
| `CORE...FORK` | 2 / 1141 | 从 `BASE` 到 `FORK` 为 232 |
| `CORE...PUBLIC` | 2 / 2128 | 从 `BASE` 到 `PUBLIC` 为 292 |
| `FORK...PUBLIC` | 42 / 1029 | 从 `FORK` 到 `PUBLIC` 为 117 |

提交数按 `git rev-list --left-right --count` 统计，包含合并。文件数按第 5 节的路径列表做两端树比较，排除了测试与大部分产品层，三个范围有重叠。两条 main 的共同祖先是 `ed5af249856f55241b3e25f670b7101242764bc4`。`FORK` 独有的 42 个提交均为合并提交，其最终树与该祖先的树相同（`8b42837e3e97b01200d74a058eb87b543adc561e`）。以后仍要重新比较，合并提交也可能改变行为。

**当前进度为目录和接口核对、重点提交抽查。** `FORK` 和 `PUBLIC` 是观察点。尚未逐条审完 `BASE..FORK` 和 `FORK..PUBLIC`，没有据此宣称补丁已全部移植。后续要单独保留未决项和已逐条审完的区间。

<a id="contracts"></a>
## 2. 架构与接口差异

| 维度 | Hermes Agent main | 本仓库 core 的约定 |
| --- | --- | --- |
| 交付物 | `hermes-agent` 1.0.6，setuptools，包元数据 `>=3.11,<3.15`，入口 `hermes`、`hermes-agent`、`hermes-acp` | [`hermes-core`](../pyproject.toml) 0.1.0，Python ≥ 3.14，maturin + PyO3。宿主导入库，无上述命令。源码运行缺少扩展可走 Python 路径 |
| 构造与运行 | [`run_agent.py`](https://github.com/charzhou/hermes-agent/blob/d77eef08a741dc5b1475c1b1596fba3f4a5b2bf5/run_agent.py) 的 `AIAgent` 组合多个 mixin，接收模型、凭证、回调、会话 DB 等参数。`run_conversation` 返回字典，构造器 `max_iterations` 默认 `sys.maxsize` | [`AIAgent(AgentConfig(...), ...)`](../hermes_core/agent/core.py) 默认 90 次迭代。`chat` 返回文本，`run_conversation` / `arun_conversation` 返回 `TurnResult`，`astream` 产出 `StreamEvent` |
| 配置和身份 | CLI、profile、环境、认证及凭证池参与解析 | 宿主解析身份、路由、网关与凭证，构造冻结配置和实例依赖。更改走 `reconfigure` / `areconfigure`。已构建的系统提示词仅在显式刷新或压缩边界重建 |
| 模型链路 | [传输注册表](https://github.com/NousResearch/hermes-agent/blob/f66d9bf540d4422931dd41ea06590847d42f41c3/agent/transports/__init__.py) 包括 Chat Completions、Codex Responses、Anthropic Messages、Bedrock Converse，另有 provider 插件与专用传输 | [`ApiMode`](../hermes_core/config.py) 为 `chat_completions`、`responses`、`anthropic`、`google_genai`。统一用 `LLMClient`。Codex 登录、App Server、Bedrock 和模型插件发现没有一一对应的内置实现 |
| 工具、审批与扩展 | 注册、profile、插件、主界面和网关共同决定工具及交互 | 每个实例显式装配 `ToolRegistry`、`HookRegistry`、审批、澄清和 MCP。前置工具钩子异常或超时阻断调用，需要审批却无有效答复则拒绝。宿主负责鉴权、展示和授权范围 |
| 会话与并发 | [`turn_facade_lease.py`](https://github.com/charzhou/hermes-agent/blob/d77eef08a741dc5b1475c1b1596fba3f4a5b2bf5/agent/turn_facade_lease.py) 支持为共享 `state.db` 会话领取、续期、丢失租约时中断 | 单实例同步和异步回合互斥。不同实例或进程写同一会话时，宿主先领取会话与重叠工作区，再恢复历史。`ScopedSessionStore` 提供命名空间，`message_revision` 保护历史替换。参见[单机 SQLite](./local-sqlite-workers.md) |
| 数据与迁移 | 会话、消息身份、压缩记录、检索和平台状态有配套 schema 和迁移 | 使用 `SessionStore`、`MemoryStore`、`SkillSource`。两边 SQLite 格式没有兼容承诺。迁移时从副本导出并显式映射角色、工具关联 ID、用量和会话归属，在新库验证恢复 |
| 应用能力 | `hermes_cli/`、`gateway/`、`acp_adapter/`、`cron/`、`apps/`、安装升级、技能市场、容器和 SSH 后端 | SDK 保留执行原语。身份、渠道、定时调度、市场同步、远程沙箱和租户治理交给[宿主](./enterprise-harness-guide.md)。内置本地终端在宿主机执行 |

<a id="mapping"></a>
## 3. 按改动定位源码和回归测试

左列为 main 的检索入口。中列均相对 [`hermes_core/`](../hermes_core/)，测试文件相对 [`tests/`](../tests/)。一个 main 文件可能对应多个执行路径，尤其要对照同步回合与异步回合。路径表示行为相关，不能推定实现完全等价。

| main 路径 | core 路径 | 核对重点与首选测试 |
| --- | --- | --- |
| `run_agent.py`、`agent/turn_facade.py`、`agent/conversation_loop.py`、`agent/turn_api_call.py`、`agent/turn_tool_round.py` | `agent/core.py`、`agent/loop.py`、`agent/async_loop.py` | 回合入口、迭代上限、截断与续写。`test_agent_e2e.py`、`test_turn_consistency.py` |
| `agent/interrupt_control.py`、`agent/stream_delivery.py`、`agent/turn_finalizer.py`、`agent/turn_final_response.py` | `agent/async_bridge.py`、`events.py`、`runtime/context.py`、两套回合循环 | 中断后禁止迟到的派发，`stream_reset`、关闭流、最终用量和保存失败。`test_lifecycle_regressions.py` |
| `agent/transports/chat_completions.py`、`agent/transports/codex.py`、`agent/codex_responses_adapter.py`、`agent/wire_projection.py` | `providers/openai_client.py`、`providers/base.py`、`agent/message_flow.py` | 流完成标志、拒绝响应、工具 ID、回放元数据与路由绑定。`test_provider_regressions.py` |
| `agent/anthropic_adapter.py`、`agent/anthropic_message_convert.py`、`agent/anthropic_thinking_replay.py`、`agent/chat_completion_helpers.py`、`agent/gemini_model_family.py` | `providers/anthropic_adapter.py`、`providers/google_genai_adapter.py`、`providers/base.py` | 思考签名、工具结果和多模态。区分兼容端点和原生 Google 请求。`test_providers.py` |
| `agent/auxiliary_client.py`、`agent/auxiliary_stream_recovery.py`、`agent/error_classifier.py`、`agent/model_metadata.py`、`agent/credential_pool/` | `agent/auxiliary.py`、`agent/retry_utils.py`、`providers/client_factory.py`、`providers/error_classifier.py`、`providers/metadata.py` | 同步、异步、辅助任务是否遵循注入的路由和重试边界。凭证轮换留在宿主。`test_provider_regressions.py` |
| `agent/prompt_builder.py`、`agent/prompt_cache_lifecycle/`、`agent/context_engine/`、`agent/context_compressor_prune.py`、`agent/native_compaction.py` | `agent/prompt_builder.py`、`agent/prompt_caching.py`、`agent/context_engine.py`、`agent/compression.py`、`agent/message_flow.py` | 压缩保留完整工具对、提示词刷新和取消后的迟到写入。`test_invariants.py`、`test_turn_consistency.py` |
| `agent/subagents/child_run.py`、`agent/subagents/routes.py`、`agent/subagents/output_schema.py`、`agent/iteration_budget.py` | `agent/subagents.py`、`agent/iteration_budget.py`、`tools/builtin/delegate.py` | 子代理路由、共享预算、结构化结果重试和释放资源。`test_lifecycle_regressions.py` |
| `model_tools.py`、`toolsets.py`、`tools/registry.py`、`tools/tool_search.py`、`agent/tool_executor.py`、`agent/tool_dispatch_helpers.py` | `tools/registry.py`、`tools/toolsets.py`、`tools/tool_search.py`、`tools/executor.py`、`runtime/hooks.py` | 工具可见性、参数校验、超时、并发批次。`test_tools.py`、`test_tool_regressions.py` |
| `tools/builtin/files/`、`tools/terminal_tool.py`、`tools/code_execution_tool.py`、`terminal_backends/process_registry_termination.py` | `tools/builtin/files.py`、`tools/builtin/patch_engine.py`、`tools/builtin/terminal.py`、`tools/builtin/code_execution.py`、`terminal_backends/process_registry.py` | 文件整段读改写互斥、回滚、环境传递和进程树清理。`test_terminal.py`、`test_tool_regressions.py` |
| `tools/mcp/manager.py`、`tools/mcp/connection.py`、`tools/mcp/transport.py`、`tools/mcp/auth/` | `tools/mcp/manager.py`、`tools/mcp/client.py`、`config.py` | 连接失败、重连、断开和注册项清除。登录及 profile 由宿主管理。`test_mcp_lifecycle.py` |
| `approval/gate.py`、`approval/detection/`、`approval/smart.py`、`approval/write_approval.py`、`agent/redact.py` | `approval/`、`runtime/redaction.py`、`runtime/hooks.py` | 缺失或超时的处理器、拒绝路径、敏感信息输出。`test_approval.py`、`test_runtime.py` |
| `hermes_state.py`、`agent/session_persistence.py`、`persistence/sqlite/conversation/_store/`、`session_rules/` | `runtime/protocols.py`、`persistence/base.py`、`persistence/sqlite_store.py`、`persistence/memory_store.py` | 历史原子替换、旧库升级、租户搜索、用量累计和故障恢复。`test_persistence.py`、`test_store_consistency.py` |
| `tools/session_search_tool.py`、`persistence/conversation/search.py`、`gateway/session_identity.py` | `tools/builtin/session_search.py`、`persistence/base.py`、`runtime/protocols.py` | 列表、按 ID 读取、搜索与结果展开的可见范围。先查 `test_store_consistency.py`，再补宿主的成员级访问用例 |
| `tools/skills_tool.py`、`tools/skill_manager_tool.py`、`tools/memory_tool.py`、`agent/curator.py` | `tools/builtin/skills.py`、`tools/builtin/memory.py`、`agent/curator.py`、`persistence/memory_store.py` | 附件保留、编辑冲突、审批与会话结束写入。`test_tool_regressions.py` |

跟进回合和模型协议时，还要检查以下 SDK 本地实现。上游快照仍以本文开头的提交为准。

| 变更方向 | 需要同步核对的代码与测试 |
| --- | --- |
| 模型传输与重试 | [共享请求和流解析](../hermes_core/providers/_transport.py) 供四种协议的同步和原生异步调用使用。核对开启请求时的回退、流终态、工具回放、令牌中断和关闭顺序，运行 [异步协议测试](../tests/test_native_async_providers.py) |
| 历史修复、压缩与工具声明 | 同时检查 [历史索引](../hermes_core/agent/_transcript.py)、[Rust 批处理](../rust/src/messages.rs) 与 Python 回退。变更字段或令牌规则时要使快速路径拒绝无法等价处理的输入。运行 [历史差分测试](../tests/test_transcript_index.py) |
| 回合调度和存储 | 检查 [回合队列](../hermes_core/agent/_turn_lock.py)、[执行器](../hermes_core/runtime/execution.py) 和两个循环的提交边界。运行 [隔离和取消测试](../tests/test_execution_pools.py)。跨进程分配继续由宿主负责 |

另有两处容易漏查。官方线的 `agent/shell_hooks/` 在本次 `origin/main` 还是 `agent/shell_hooks.py`，找不到原路径时按类名和测试名搜索。SDK 的 `_accel.py`、`runtime/fast_json.py` 和 [`rust/src/`](../rust/src/) 另有本地优化，移植搜索、文本和序列化逻辑时要检查 Python 与原生实现的一致性（`test_native_parity.py`）。

<a id="candidates"></a>
## 4. 本轮候选改动

以下按故障影响列出抽查结果。链接指向原始提交，便于同时查看上游改动和测试。标为“需验证”的条目是待复现情景，不能据此认定本地存在缺陷或已修复。

| 来源和提交 | main 解决的问题 | core 处理建议 |
| --- | --- | --- |
| 两线共有 [`286c82741c`](https://github.com/NousResearch/hermes-agent/commit/286c82741c811c95544ac9b67269a400d3a8a3d2) | 顺序工具在真正启动前已收到停止或超时 | **优先验证**。参考 main 的 `tests/agent/test_sequential_tool_timeout.py`，分别在同步和异步两次派发之间停止，断言第二个工具零副作用 |
| 两线共有 [`d11fa65c28`](https://github.com/NousResearch/hermes-agent/commit/d11fa65c28ae7d114f064fcf4a287d75b4d2e85f)、[`dd49b7cac1`](https://github.com/NousResearch/hermes-agent/commit/dd49b7cac15454a65def5cf865e3947349f12fbc) | 保存被拒或收尾失败时保留已完成的工具结果及错误 | **已有相关测试**。先跑 `test_failed_append_can_be_repaired_without_replaying_tools` 和 `test_store_failure_visible_in_result_and_stream`，再核对“中断 + 保存失败”组合，检查恢复时工具只执行一次 |
| 两线共有 [`34968980ec`](https://github.com/NousResearch/hermes-agent/commit/34968980eca78069f250fe7abfbcd1c249d73438)、[`f9215dcc70`](https://github.com/NousResearch/hermes-agent/commit/f9215dcc70d96d0d93b83da42bcf027d112948ce) | 模型别名场景保留 Gemini 工具签名，重试延续重新选择的 provider | **需验证**。用模拟客户端检查下一次请求体、模型和客户端身份，分别覆盖压缩、辅助调用与流式重试 |
| 两线共有 [`c7a6c47b27`](https://github.com/NousResearch/hermes-agent/commit/c7a6c47b27651af9c6e436464718002c5d8fbea2)、仅官方 [`37527a2a9f`](https://github.com/NousResearch/hermes-agent/commit/37527a2a9fd1f9ebf12c21d8fbbf3d2ff34368cc) | 子任务修正输出格式和纠偏后保留工具证据，避免重复计数 | **需验证**。对照 `tests/tools/test_delegate_output_schema.py`，检查 SDK 的共享预算、子任务结果和纠偏记录 |
| 两线共有 [`a40100e293`](https://github.com/NousResearch/hermes-agent/commit/a40100e293b41b94a3adfd91e3a5988533ed3a26)、仅官方 [`6ecdb1f596`](https://github.com/NousResearch/hermes-agent/commit/6ecdb1f596d3f645d7161aac75080e2d92f5d49d)、[`c428737fbc`](https://github.com/NousResearch/hermes-agent/commit/c428737fbc87201d19412b057d6c347420567dcc) | 空摘要、并行工具摘要超预算、跨会话压缩记录归属 | **按行为评估**。构造空摘要与大工具结果，压缩后重启，确认历史仍可读且会话不串写。保留 SDK 自己的存储格式 |
| 仅官方 [`f90526252b`](https://github.com/NousResearch/hermes-agent/commit/f90526252b0ecafeafa6d9a8fa0cdf76ce42b717)、[`518d7c9916`](https://github.com/NousResearch/hermes-agent/commit/518d7c9916253fd636977f9455e5e677960ca15f) | 子任务主路由缺凭证时的备选模型选择 | **拆分处理**。SDK 验证显式委托路由，宿主决定凭证是否可用。显式网关可能允许 `api_key=None`，不能按空 Key 一律切换 |
| 两线共有 [`957c4972ee`](https://github.com/NousResearch/hermes-agent/commit/957c4972eea7f0b8927cd21f2e7e42eca1403ec8)、仅官方 [`89d051cef4`](https://github.com/NousResearch/hermes-agent/commit/89d051cef4283d8006fb52186e751282c05f9d42)、[`61a02ae059`](https://github.com/NousResearch/hermes-agent/commit/61a02ae059b99d971b39c9a0b3babcc2f3bfea3a) | 编辑器 profile、技能市场索引下载和 MCP OAuth 客户端身份 | **宿主跟进**。涉及共用工具隔离时另测两个实例的注册表，保留宿主对市场、认证和配置来源的控制 |

<a id="delta"></a>
### 首次增量核对

`origin/main` 未变。官方 [`f66d9bf540..02b8f33534`](https://github.com/NousResearch/hermes-agent/compare/f66d9bf540d4422931dd41ea06590847d42f41c3...02b8f3353462c1c459ea987b9c665aba91518ca3) 新增 21 个提交，全仓净变化 56 个文件，其中第 5 节范围内 12 个。按两个观察点重新计算，`CORE...02b8f33534` 为 2 / 2149，`FORK...02b8f33534` 为 42 / 1050。对应的范围内文件数从 `BASE` 起为 298，从 `FORK` 起为 125。

| 变动与证据 | 对 SDK 或宿主的影响 | 后续验证 |
| --- | --- | --- |
| [群聊会话搜索范围](https://github.com/NousResearch/hermes-agent/commit/02b8f3353462c1c459ea987b9c665aba91518ca3) · `tests/tools/test_session_search_sender_scope.py` | 官方支持配置 `group_sessions.recall_scope: sender`，读取配置失败时收紧范围。core 的 `ScopedSessionStore` 仅按租户划分。宿主要按实际发言人提供受限存储视图，无法授权时关闭该工具 | 同租户的两位成员和委派任务分别尝试浏览、全文检索、直接读 ID。不可见记录的标题和摘要也应被排除 |
| [撤回已保存的授权](https://github.com/NousResearch/hermes-agent/commit/c29a5c4d525d4f705c18cef3bbbe34abd0e47480)与[群聊审批](https://github.com/NousResearch/hermes-agent/commit/68a83f57b55973202628b0958d40cf716c1cbcd5) · `tests/tools/test_approval_provenance.py` | 宿主管理持久策略与谁可答复。core 的审批状态按实例保存，更新配置时要考虑已存在的会话授权。参见[审批手册](./security-and-approval.md) | 在热实例上撤销授权后再次执行，检查旧授权无法放行。验证群聊里不同请求各自绑定答复人 |
| [共享聊天中的账户用量](https://github.com/NousResearch/hermes-agent/commit/d6c34fee14221206095b1c38a0ba25463a736d53) · `tests/gateway/test_usage_command.py` | 账户余额、斜杠命令和消息投递由宿主处理。SDK 的 `usage` 是调用用量 | 分别检查私聊与群聊的展示，确认群消息没有个人账单字段 |

<a id="update"></a>
## 5. 下次如何取得增量

以下命令在本仓库根目录的同一个 Bash 会话执行。先确认 `origin` 指向要跟进的仓库。使用独立的本地跟踪引用，不会切换分支或改写工作区。首次检查需要能访问两个仓库以及足够完整的 Git 历史。

```bash
git status --short --branch
git remote get-url origin
BASE=364f6582025d4c9c85690e1030924699f175b02d
CORE=af83586a4867dc808b0c1d642e9bba79cfdd4583
FORK=d77eef08a741dc5b1475c1b1596fba3f4a5b2bf5
PUBLIC=f66d9bf540d4422931dd41ea06590847d42f41c3
# 仅在后续检查时把下面两行改为上次观察到的完整 SHA，保留上方历史常量。
last_fork=$FORK
last_public=02b8f3353462c1c459ea987b9c665aba91518ca3
scope=(agent/ tools/ approval/ terminal_backends/ persistence/ providers/
       model_tools.py run_agent.py toolsets.py hermes_state.py)

git fetch --no-tags origin refs/heads/main:refs/remotes/origin/main &&
git fetch --no-tags https://github.com/NousResearch/hermes-agent.git \
    refs/heads/main:refs/remotes/nousresearch/main &&
new_fork=$(git rev-parse 'refs/remotes/origin/main^{commit}') &&
new_public=$(git rev-parse 'refs/remotes/nousresearch/main^{commit}') &&
printf 'origin/main %s\nNousResearch/main %s\n' "$new_fork" "$new_public"
```

仅在两次获取均成功并输出两个新 SHA 后继续。若缺少旧对象，先恢复对应历史。若观察点已不在新分支历史中，先用 `git merge-base`、`git log --left-right --cherry-mark` 和两端 `git diff` 核对回退或重写，保留旧记录。

```bash
review_main_range() {
    local old=$1 new=$2
    git merge-base --is-ancestor "$old" "$new" || return 1
    git log --first-parent --format='%h %s' "$old..$new"
    git diff --stat "$old" "$new"
    git diff --name-status --no-renames "$old" "$new" -- "${scope[@]}"
    git log --reverse --no-merges --format='%H %s' "$old..$new" -- \
        "${scope[@]}" session_rules/ 'session_*.py' 'hermes_state_*.py' \
        plugins/model-providers/ tests/ pyproject.toml
}
review_main_range "$last_fork" "$new_fork" &&
review_main_range "$last_public" "$new_public"
```

先读全仓变动和合并记录，再看范围内的实现与测试。`git log A..B` 列出从 B 可达且 A 不可达的提交。`git diff A B` 比较两端文件。`git diff A...B` 从共同祖先看 B 的变化，无法展示 A 端的独有改动。不要把 `git diff main...core` 的整库拆分清单当作 main 的更新队列。

复核本次统计或补查历史积压时，用下列命令。两条 main 并非互为祖先，合并历史和同一补丁的重复引入需要单独核对。

```bash
git merge-base "$CORE" "$FORK"
git merge-base "$CORE" "$PUBLIC"
git merge-base "$FORK" "$PUBLIC"
git rev-list --left-right --count "$CORE...$FORK"
git rev-list --left-right --count "$CORE...$PUBLIC"
git rev-list --left-right --count "$FORK...$PUBLIC"
git diff --no-renames --shortstat "$BASE" "$FORK" -- "${scope[@]}"
git diff --no-renames --shortstat "$BASE" "$PUBLIC" -- "${scope[@]}"
git diff --no-renames --shortstat "$FORK" "$PUBLIC" -- "${scope[@]}"
git log --no-merges --oneline "$BASE..$FORK" -- agent/turn_finalizer.py
git log --no-merges --oneline "$FORK..$PUBLIC" -- agent/subagents/ tests/tools/test_delegate_output_schema.py
git show 286c82741c -- agent/tool_executor.py tests/agent/test_sequential_tool_timeout.py
```

<a id="record"></a>
## 6. 移植、验证和留档

1. 先读原提交的测试、对应源码及后续修复。写出输入、观察到的故障和期望结果。相同 SHA 在两条线只追一次，拆分、重写或 squash 后按实际行为去重。
2. 在 `core` 用最小的离线测试复现。若现有测试已覆盖，记录测试名和断言。若涉及应用状态，注明宿主负责的接口和验收方式。若尚无法判断，记录缺少的证据。
3. 对需要移植的部分做小范围改动。遵守 [AGENTS.md](../AGENTS.md) 中的显式注入、导入无副作用、实例隔离、提示词稳定、审批失败关闭和包边界约束。异步、同步、失败和取消路径都要检查。
4. 运行相关测试与全量验证。Rust 有变更时先重新编译，用 `test_native_parity.py` 确认没有因缺扩展而跳过。命令见 [README](../README.md)。真实网关、远程沙箱及宿主跨进程场景另行验收。
5. 在下表逐项记录结论，同步更新对应专题文档。更新第 1 节的下次跟进起点和第 5 节的 `last_fork`、`last_public`，保留 `BASE`、`CORE`、`FORK`、`PUBLIC` 用来复现历史数字。已审范围仅推进到连续完成归类的位置，未决项必须仍能从表中找回。

| 日期 / 来源与区间 | 上游提交或行为 | 结论及理由 | 本地证据 / 移植提交 | 后续动作 |
| --- | --- | --- | --- | --- |
| 2026-12-20 · `BASE..FORK`、`FORK..PUBLIC` | 第 4 节样本 | 初筛完成，未逐条审结 | 本次为文档核对，无移植提交 | 优先复现停止后派发和保存失败组合，按模块拆分其余范围 |
| 2026-12-20 · 官方 `f66d9bf540..02b8f33534` | 会话召回、授权撤销、群聊展示 | 已按模块归类，宿主验收待做 | 离线验证了[会话搜索范围](./persistence-skills-curator.md)和[热实例清理授权](./security-and-approval.md)，无移植提交 | 接入实际宿主后验证成员权限、撤权传播和群聊展示 |
| 后续填写 · 来源、起止 SHA | 提交链接、重现条件 | 已覆盖 / 已移植 / 宿主处理 / 不适用 / 待验证 | 测试节点、结果、core SHA 或宿主工单 | 未决条件、复查时间 |

[返回文档中心](./index.md) · [架构](./architecture.md) · [API 参考](./api-reference.md)
