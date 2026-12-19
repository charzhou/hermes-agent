# 系统架构与核心不变量

本文档深入剖析 `hermes-core` 的分层依赖架构、回合执行状态机（Turn Loop）、字节级稳定的三层 System Prompt 与 Prompt Caching 机制、四阶段上下文压缩管线、消息流规范修复、单实例并发隔离模型，以及由自动化测试严格守护的核心架构不变量。

---

## 1. 分层架构与依赖边界

`hermes-core` 采用严格的单向分层依赖设计，低层模块绝不反向依赖高层模块，彻底杜绝循环依赖与隐式全局耦合：

```mermaid
flowchart TD
    Facade["门面层: hermes_core/__init__.py (72 精选公共符号)"]
    Agent["编排引擎层: hermes_core.agent (AIAgent / Turn Loop / Compression / Curator / Subagents / AsyncBridge)"]
    Tools["能力执行层: hermes_core.tools (ToolRegistry / ToolExecutor / Builtins / ToolSearch / MCP)"]
    Approval["安全策略层: hermes_core.approval (ApprovalGate / SmartApprovalEvaluator / Detection / ClarifyGate)"]
    Providers["模型协议层: hermes_core.providers (OpenAI / Anthropic / Google GenAI / ErrorClassifier / Metadata)"]
    Terminals["执行环境层: hermes_core.terminal_backends (LocalTerminalBackend / Factory / ProcessRegistry)"]
    Persistence["持久化层: hermes_core.persistence (SQLiteSessionStore / ScopedSessionStore / Memory / Skills)"]
    Runtime["基础运行时层: hermes_core.runtime (Protocols ABC / HookRegistry / InterruptToken / SecretRedactor / TLS)"]
    Contracts["契约基础层: hermes_core.config (8 冻结配置) + hermes_core.events (17 种 StreamEvent)"]

    Facade --> Agent
    Facade --> Tools
    Facade --> Approval
    Facade --> Providers
    Facade --> Terminals
    Facade --> Persistence
    Facade --> Runtime
    Facade --> Contracts

    Agent --> Tools
    Agent --> Approval
    Agent --> Providers
    Agent --> Terminals
    Agent --> Persistence
    Agent --> Runtime
    Agent --> Contracts

    Tools --> Approval
    Tools --> Terminals
    Tools --> Persistence
    Tools --> Runtime
    Tools --> Contracts

    Approval --> Runtime
    Approval --> Contracts
    Providers --> Runtime
    Providers --> Contracts
    Terminals --> Runtime
    Terminals --> Contracts
    Persistence --> Runtime
    Persistence --> Contracts
    Runtime --> Contracts
```

关键边界约定：

- **单一真相源（Single Source of Truth）**：共享辅助函数均以唯一定义 + 再导出的方式复用（如 `message_flow.sanitize_surrogates` 与 `repair_tool_call_arguments` 直接复用 `providers.base`；`prompt_caching.apply_anthropic_prompt_caching` 直接复用 `providers.anthropic_adapter`），防止行为漂移。
- **纯净内部命名空间**：所有内部导入一律使用 `hermes_core.*` 绝对路径，严禁裸顶级包名或旧版宿主包导入。
- **懒加载底层 SDK**：`openai`、`anthropic`、`google-genai`、`mcp` 虽然已作为核心依赖打包，但在顶层和所有模块导入阶段均不加载，仅在真正实例化对应客户端或连接 MCP 服务器时按需导入。

---

## 2. 回合循环生命周期与状态机（Turn Loop）

每次调用 `AIAgent.run_conversation()`（或通过异步桥接的 `arun_conversation()` / `astream()`）均由 `hermes_core.agent.loop.run_turn_loop` 驱动，执行确定性的有限状态机：

```mermaid
flowchart TD
    Start["回合入口 (获取 _turn_lock, 创建子 InterruptToken)"]
    Preflight["Preflight 预检 (绑定 RunContext, 首次构建 System Prompt, 修复历史, 持久化 user, 发射 TURN_START)"]
    IterCheck{"检查中断与 IterationBudget"}
    CompressCheck{"ContextEngine.should_compress?"}
    Compress["执行上下文压缩 (仅在此边界刷新 System Prompt, 同步 SessionStore)"]
    Assemble["组装请求报文 (prepare_messages, 规范 tool_calls, 代理对清洗, Prompt Caching 标记)"]
    LLMCall["模型调用 (流式 TEXT_DELTA/THINKING_DELTA, 抖动退避重试, fallback_providers 故障转移)"]
    OverflowCheck{"触发 Context Overflow / Output Cap?"}
    AutoRecover["自动紧急压缩或截断上限钳制 (每轮最多 2 次恢复重试)"]
    EmptyOrTrunc{"空响应 / finish_reason=length 截断?"}
    RetryContinue["空响应重试 (退还预算) 或截断续写 (最多 4 次)"]
    HasTools{"响应包含 tool_calls?"}
    ToolRound["ToolExecutor 工具执行轮 (独立工具并发 / 交互工具串行, 附加子目录提示, 发射 TOOL_CALL_*)"]
    SteerCheck{"存在待注入 /steer 纠偏消息?"}
    InjectSteer["在 tool_result 之后注入独立 user 纠偏行"]
    GraceCheck{"预算耗尽且仍需总结?"}
    GraceCall["无工具单次 Grace Call (请求模型输出收尾总结)"]
    Finalize["Finalizer 收尾 (清理输出, 写回 SessionStore, 触发 post_llm_call 与 on_turn_complete, 发射 TURN_END)"]
    Done["返回 TurnResult"]

    Start --> Preflight --> IterCheck
    IterCheck -->|"已中断"| Finalize
    IterCheck -->|"预算耗尽"| GraceCheck
    IterCheck -->|"正常迭代"| CompressCheck
    CompressCheck -->|"需要压缩"| Compress --> Assemble
    CompressCheck -->|"未达阈值"| Assemble
    Assemble --> LLMCall --> OverflowCheck
    OverflowCheck -->|"可恢复溢出"| AutoRecover --> Assemble
    OverflowCheck -->|"正常响应"| EmptyOrTrunc
    EmptyOrTrunc -->|"需重试/续写"| RetryContinue --> Assemble
    EmptyOrTrunc -->|"有效响应"| HasTools
    HasTools -->|"是"| ToolRound --> SteerCheck
    SteerCheck -->|"是"| InjectSteer --> IterCheck
    SteerCheck -->|"否"| IterCheck
    HasTools -->|"否"| Finalize
    GraceCheck -->|"允许 Grace"| GraceCall --> Finalize
    GraceCheck -->|"无需 Grace"| Finalize
    Finalize --> Done
```

关键工程细节：

- **预算管理（`IterationBudget`）**：父智能体与所有子智能体共享线程安全的 `IterationBudget`。主回合结束时若刚好触及预算上限但最后一步仍是工具结果，引擎允许一次不带工具声明的 **Grace Call** 生成可读总结；且若发生空响应重试，引擎会自动 `refund(1)` 退还预算。
- **工具轮并发与串行边界**：`ToolExecutor` 对只读/独立的同批工具调用采用线程池并发执行（上限 8 并发，并复制 `contextvars`），而对交互式或具有全局状态顺序依赖的工具（`clarify`、`delegate_task`、`todo_list`、`memory`、`skill_manage`）强制串行执行。
- **辅助调用严格隔离**：上下文压缩、智能审批（`smart_approval`）与会话后技能蒸馏（`curator`）一律通过 `AuxiliaryClient` 执行，仅触发 `pre_auxiliary_call` / `post_auxiliary_call` 钩子，**绝不**误触发主回合的 `pre_llm_call` / `post_llm_call` 钩子。

---

## 3. 字节级稳定 System Prompt 与 Prompt Caching 不变量

在大模型长会话与高频工具调用中，系统提示词发生哪怕 1 个字节的漂移，都会导致 Anthropic 与 OpenAI 的前缀 KV Cache 彻底失效。`hermes_core.agent.prompt_builder` 与 `prompt_caching` 共同维护以下严格不变量：

### 三层有序组装结构（`SystemPromptParts`）

系统提示词仅在会话启动时构建一次，并按稳定性从高到低拆分为三层：

1. **Stable 层（`static_system_prefix`，最大可缓存前缀）**：
   - `config.system_prompt`（未指定时为内置 `DEFAULT_AGENT_IDENTITY`）
   - 工具完成准则、并发工具调用建议、记忆/检索/技能引导、`/steer` 通道协议说明，以及按模型家族匹配的执行约束。
2. **Context 层（项目上下文）**：
   - 调用方单次传入的 `system_message`
   - 仅从显式 `config.workspace_dir` 加载的项目规范文件（按优先级首个命中生效：`.hermes.md` / `HERMES.md` -> `AGENTS.override.md` / `AGENTS.md` -> `CLAUDE.md` -> `.cursorrules` + `.cursor/rules/*.mdc`），经过路径 containment 校验、5 秒读超时防护与 `scan_for_threats` 提示注入扫描。
3. **Volatile 层（会话级快照）**：
   - 技能目录索引（`SkillSource.list_skills()`）
   - 持久化记忆快照（`MemoryStore.render_for_prompt()`）
   - `config.system_prompt_append` 追加指令
   - 运行时环境摘要（工作区路径、终端后端、UTC 会话日期与模型名）

### 为何运行期间绝不修改 System Prompt

- **子目录规范提示（`SubdirectoryHintTracker`）**：当工具首次触及工作区内的子目录（例如 `services/billing/AGENTS.md`）时，新发现的规范不会回写进 System Prompt，而是直接附加到当次工具结果末尾，并按内容 SHA-256 去重避免重复注入。
- **中途纠偏（`agent.steer()`）**：纠偏指令以带固定边界标记的独立 `user` 行紧跟在最近一轮 `role="tool"` 结果之后注入，既保持用户指令最高权威，又不破坏前缀缓存。
- **仅有的两个刷新入口**：
  1. 上下文压缩发生时（`_refresh_system_prompt_after_compression`），因为历史已被折叠、KV Cache 本身必须重建，顺带刷新最新记忆与技能索引。
  2. 宿主显式调用 `agent.reconfigure(..., refresh_prompt=True)` 主动要求重建。默认 `refresh_prompt=False` 严格保护现有会话的字节稳定前缀。
- **双协议缓存落地（`prompt_caching.py`）**：
  - **Anthropic**：自动在工具定义、静态系统前缀与对话尾部布置最多 4 个 `cache_control` 断点，并在请求组装阶段清洗历史残留断点。
  - **OpenAI**：通过 `prompt_cache_key` 传递稳定的会话缓存键（仅对支持前缀缓存的路由生效，避免给不兼容网关注入无效参数）。

---

## 4. 四阶段上下文压缩管线（`ContextCompressor` / `DefaultContextEngine`）

当实测 Prompt Token 或粗略估算（含 CJK 感知系数）达到 `context_length * threshold_ratio`（或收到模型提供商的 `context_overflow` 错误）时，`DefaultContextEngine` 按成本从低到高执行四阶段压缩：

```mermaid
flowchart LR
    S1["阶段 1: 零 LLM 工具结果裁剪 (无损去重 + 过期大输出单行存根)"]
    S2["阶段 2: 工具对安全切分 (保护 System + 头部 + 尾部与最新 user, 绝不劈开 tool_call/tool_result)"]
    S3["阶段 3: AuxiliaryClient 结构化摘要 (密钥脱敏后生成增量交接摘要, 仅触发 auxiliary 钩子)"]
    S4["阶段 4: 确定性静态降级摘要 + 冷却 (无辅助模型/摘要失败/拒绝时提取路径、报错与目标兜底)"]

    S1 -->|"裁剪后仍超阈值"| S2 --> S3
    S3 -->|"调用失败 / 拒绝 / 冷却中"| S4
```

1. **阶段 1 — 确定性工具结果裁剪（零 LLM 调用）**：首先对受保护尾部之前的字节级重复工具输出执行无损去重，再将超长旧工具输出压缩为包含工具名、目标路径与前 160 字符预览的单行存根，完整保留原始 `assistant.tool_calls` 参数。
2. **阶段 2 — 安全边界切分**：默认保留系统提示词、前 3 条起始上下文与后 6 条最新消息（始终覆盖最后一条真实 `user` 消息），并通过前向/后向对齐算法保证**绝不会将一条 `assistant(tool_calls)` 与其对应的 `role="tool"` 结果割裂**。
3. **阶段 3 — 迭代式辅助模型摘要**：将待折叠中间段经 `SecretRedactor` 脱敏后交由 `AuxiliaryClient("compression")` 生成包含「目标约束、已完成动作、关键文件路径、当前状态与阻塞项」的结构化交接摘要；若已有前序摘要则执行增量合并，并将经 `sanitize_memory_context` 扫描的记忆与待办状态附着其后。
4. **阶段 4 — 确定性兜底与失败冷却**：当辅助模型不可用、超时、返回拒绝语或连续失败达到冷却阈值时，自动切换为确定性静态摘要器，提取用户诉求、工具调用轨迹、文件路径与错误日志；当面对真实提供商 `context_overflow` 时启用 `bypass_cooldown=True` 与激进硬裁剪，确保每次溢出恢复必然缩减请求体积。

---

## 5. 消息流规范修复（`message_flow.py`）

不同模型协议（尤其是 Anthropic Messages 与 OpenAI Responses）对消息序列格式有极严苛的校验要求。`hermes_core.agent.message_flow` 在每次发包前强制保障以下不变式：

- **工具调用/结果配对修复（`sanitize_tool_pairs`）**：清除缺失对应 `assistant.tool_calls` 的孤立 `role="tool"` 消息；对中断或缺失结果的 `tool_call` 补齐合成错误结果（`close_interrupted_tool_sequence`），保证每个 `tool_use` 都有一一对应的 `tool_result`。
- **跨回合 ID 唯一化（`uniquify_tool_call_ids`）**：自动重写重复的 `tool_call_id`（并同步更新配对的 `role="tool"` 行），防止部分兼容网关在长会话中重复生成短 ID 导致协议拒绝。
- **严格角色交替（`repair_message_sequence`）**：合并相邻同角色消息（安全处理多模态 `list` 内容块），清理空占位块与非法 UTF-16 代理对字符（`sanitize_messages_surrogates`）。
- **思维链与协议 Sidecar 保真**：保留 `reasoning`、`reasoning_details` 以及 Anthropic/Google/Responses 的原生回放 sidecar（内部字段通过 `strip_internal_fields` 在序列化给不支持的协议前按需剥离）。
- **JSON 参数修复（`repair_tool_call_arguments`）**：容错修复截断或轻微畸形的 JSON 工具参数，降低长输出场景下的工具调用失败率。

---

## 6. 单实例并发隔离与异步桥接模型

`hermes-core` 的每一处可变状态均绑定在 `AIAgent` 实例内部，实现天然的进程内多租户并发安全：

| 机制 | 作用域 | 并发语义与保障 |
| --- | --- | --- |
| `self._turn_lock` (`RLock`) | 单 `AIAgent` 实例 | 串行化同一会话内的 `run_conversation()`、`compress_now()`、`curate_skills()`、`reset_session()` 与 `reconfigure()`，杜绝并发回合撕裂历史 |
| `self._state_lock` (`RLock`) | 单 `AIAgent` 实例 | 保护配置引用、客户端池、活跃子智能体列表、待处理 `/steer` 队列与缓存提示词的原子读写 |
| Per-Turn `InterruptToken` | 单次回合 / 派生子智能体 | 每个回合创建挂接于 `agent.interrupt_token` 之下的子令牌；子智能体同样使用 `parent_token.create_child()`，父取消向下级联，子超时绝不误伤父回合 |
| `async_bridge.py` | 跨线程 / 事件循环边界 | `arun_conversation` 使用 `loop.run_in_executor` + `contextvars.copy_context()`；`astream` 启动守护线程并通过 `loop.call_soon_threadsafe` 投递有界 `asyncio.Queue(maxsize=1024)`（永不丢弃结束哨兵），消费端退出或取消自动触发 `hard_cancel=True` |
| 资源所有权标记 | 单 `AIAgent` 实例 | `_owns_session_store`、`_owns_llm_client`、`_owns_terminal_backend`、`_owns_process_registry` 精确区分「框架自建」与「宿主注入」资源：`close()` 绝不误关宿主共享连接池或共享数据库 |

---

## 7. 硬架构不变量清单（`tests/test_invariants.py` 自动化守护）

所有代码提交均受 `tests/test_invariants.py` 的 AST 扫描与独立子进程探测强制约束：

| # | 架构不变量 | 自动化验证用例 |
| --- | --- | --- |
| 1 | 运行时严格要求 Python >= 3.14 | `test_python_version_is_3_14_or_newer` |
| 2 | 零旧版宿主包（`hermes_cli`、`gateway`、`bots`、`cron` 等）、零裸顶级包名及零 `dotenv` 导入 | `test_zero_forbidden_legacy_or_dotenv_imports` |
| 3 | 除 `terminal_backends/local.py` 最小 `PATH` 读取外，严禁任何 `os.environ` / `os.getenv` / `putenv` 调用 | `test_zero_implicit_env_reads_outside_vetted_allowlist` |
| 4 | 代码字面量中严禁出现 `~/.hermes` 或 `HERMES_HOME` | `test_zero_hermes_home_or_dot_hermes_references_in_code` |
| 5 | 已精简移除的传输层、云厂商专属适配器和冗余解析器不可回流或被引用 | `test_zero_deleted_phase5_modules_or_imports` |
| 6 | `pyproject.toml` 直接内置 4 大核心 SDK（`openai`、`anthropic`、`google-genai`、`mcp`），零 `[project.optional-dependencies]` | `test_pyproject_bundles_core_sdks_with_zero_optional_dependencies` |
| 7 | 空环境（`HOME=/nonexistent`）递归导入全部子模块：创建 0 个文件、启动 0 个线程、不提前加载大模型/MCP SDK | `test_zero_import_time_side_effects_in_clean_subprocess` |
| 8 | 跨模块共享工具函数保持唯一真相源再导出，杜绝重复实现 | `test_deduplicated_helpers_single_source_of_truth` |
| 9 | `ProcessRegistry` 不含遗留心跳后台线程，采用确定性父进程优先树清理 | `test_process_registry_has_no_unused_heartbeat_thread` |
| 10 | 顶层 `hermes_core.__all__` 精选收敛至 <= 75 个符号（当前 72 个），无重复且全部可解析 | `test_top_level_all_is_curated_and_resolves` |

---

## 相关阅读

- 配置模型与 `reconfigure()` 详解：[配置参考与热更新手册](./configuration.md)
- 多租户持久化与技能蒸馏机制：[持久化、记忆、技能与自动蒸馏](./persistence-skills-curator.md)
- 审批、安全防线与脱敏机制：[安全审批与密钥脱敏](./security-and-approval.md)
- 本地与云端企业宿主落地架构：[企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md)
