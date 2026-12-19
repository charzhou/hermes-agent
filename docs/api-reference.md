# 完整 API 参考

本文档为 `hermes-core` 的权威 API 速查参考，全部符号名称、类方法签名、属性和默认值均基于当前 Python >= 3.14 源码逐一核验。

相关文档：[文档首页](./index.md) · [快速入门](./quickstart.md) · [配置与热更新](./configuration.md) · [系统架构](./architecture.md) · [工具、MCP 与 Hook](./tools-and-mcp.md)

---

## 1. 顶层门面 `hermes_core`（72 个公共导出）

以下全部 72 个符号均支持直接 `from hermes_core import <Symbol>` 导入（且顶层导入保持零副作用，不提前加载 `openai` / `anthropic` / `google.genai` / `mcp` 等重型 SDK）：

| 分类 | 导出符号 (`hermes_core.__all__`) |
| --- | --- |
| 版本 | `__version__` |
| 核心智能体 (`agent`) | `AIAgent`, `DefaultContextEngine`, `DefaultDelegationProvider`, `IterationBudget`, `SkillCurator`, `TurnResult` |
| 不可变配置 (`config`) | `AgentConfig`, `ApiMode`, `ApprovalConfig`, `CompressionConfig`, `DelegationConfig`, `MCPServerConfig`, `ProviderConfig`, `SkillCuratorConfig`, `TerminalConfig` |
| 流式事件 (`events`) | `EventCallback`, `EventType`, `StreamEvent` |
| 运行时与协议 (`runtime`) | `ApprovalAction`, `ApprovalDecision`, `ApprovalHandler`, `ApprovalRequest`, `ClarifyHandler`, `ClarifyRequest`, `ClarifyResponse`, `CommandResult`, `ContextEngine`, `CurationResult`, `CuratorReviewHandler`, `DelegationProvider`, `HookRegistry`, `InterruptToken`, `MemoryEntry`, `MemoryStore`, `MessageRecord`, `RiskLevel`, `SearchHit`, `SessionRecord`, `SessionStore`, `SkillCurationProposal`, `SkillDocument`, `SkillSource`, `TerminalBackend` |
| 持久化 (`persistence`) | `DirectorySkillSource`, `InMemoryMemoryStore`, `InMemorySessionStore`, `InMemorySkillSource`, `ScopedSessionStore`, `SQLiteSessionStore` |
| LLM 协议适配器 (`providers`) | `AnthropicClient`, `ClientFactory`, `GoogleGenAIClient`, `LLMClient`, `LLMResponse`, `OpenAIClient`, `ToolCall`, `UsageInfo`, `create_llm_client` |
| 安全与澄清 (`approval`) | `ApprovalGate`, `ClarifyGate`, `SmartApprovalEvaluator` |
| 终端与进程 (`terminal_backends`) | `LocalTerminalBackend`, `ProcessRegistry`, `TerminalBackendFactory`, `create_terminal_backend` |
| 工具与 MCP (`tools`) | `MCPClientManager`, `ToolEntry`, `ToolExecutionContext`, `ToolExecutor`, `ToolRegistry`, `register_builtin_tools` |

---

## 2. 核心智能体：`hermes_core.agent`

### 2.1 `AIAgent`

每实例隔离、线程安全的企业级 Agent 编排入口（同时支持 `with AIAgent(...) as agent:` 和 `async with AIAgent(...) as agent:`）。

#### 构造函数

```python
class AIAgent:
    def __init__(
        self,
        config: AgentConfig,
        *,
        tool_registry: ToolRegistry | None = None,
        hook_registry: HookRegistry | None = None,
        session_store: SessionStore | None = None,
        memory_store: MemoryStore | None = None,
        skill_source: SkillSource | None = None,
        context_engine: ContextEngine | None = None,
        delegation_provider: DelegationProvider | None = None,
        approval_handler: ApprovalHandler | ApprovalCallable | None = None,
        clarify_handler: ClarifyHandler | ClarifyCallable | None = None,
        curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = None,
        terminal_backend: TerminalBackend | None = None,
        process_registry: ProcessRegistry | None = None,
        llm_client: LLMClient | None = None,
        client_factory: Callable[[ProviderConfig], LLMClient] | None = None,
        event_callback: EventCallback | None = None,
        iteration_budget: IterationBudget | None = None,
        interrupt_token: InterruptToken | None = None,
    ) -> None: ...
```

#### 核心属性与实例成员

| 属性 / 成员 | 类型 | 说明 |
| --- | --- | --- |
| `config` | `AgentConfig` | 当前生效的不可变配置（可通过 `reconfigure` 原子更新） |
| `session_id` | `str` | 当前会话 ID |
| `history` | `list[dict[str, Any]]` | 当前会话消息历史的浅拷贝快照（只读属性） |
| `session_usage` | `dict[str, int]` | 当前会话累计 Token 与工具调用统计（只读属性） |
| `system_prompt` | `str \| None` | 已缓存的字节稳定系统提示（未构建前为 `None`） |
| `tool_registry` | `ToolRegistry` | 本实例独享的工具注册表 |
| `hook_registry` | `HookRegistry` | 本实例独享的生命周期钩子注册表 |
| `approval_gate` | `ApprovalGate` | 本实例独享的命令/写文件/代码审批门禁 |
| `clarify_gate` | `ClarifyGate` | 本实例独享的用户澄清门禁 |
| `process_registry` | `ProcessRegistry` | 本实例独享的后台进程表 |
| `terminal_backend` | `TerminalBackend` | 惰性初始化的终端执行后端（属性） |
| `context_engine` | `ContextEngine` | 当前上下文压缩与管理引擎 |
| `skill_curator` | `SkillCurator` | 会话后自动技能蒸馏器（属性） |
| `interrupt_token` | `InterruptToken` | 本实例的中断/取消令牌 |
| `iteration_budget` | `IterationBudget` | 迭代预算控制器 |
| `session_store` / `memory_store` / `skill_source` | 对应 ABC | 当前绑定的持久化与技能存储 |

#### 公开方法

| 方法签名 | 返回值 | 说明 |
| --- | --- | --- |
| `chat(message: str, *, system_message: str \| None = None, event_callback: EventCallback \| None = None)` | `str` | 同步执行单轮对话并直接返回 `TurnResult.final_response` |
| `run_conversation(user_message: str, *, conversation_history: Sequence[Mapping[str, Any]] \| None = None, system_message: str \| None = None, task_id: str \| None = None, event_callback: EventCallback \| None = None)` | `TurnResult` | 同步执行完整多步工具调用轮次（受 `_turn_lock` 串行保护） |
| `async arun_conversation(user_message: str, *, conversation_history: list[dict[str, Any]] \| None = None, system_message: str \| None = None, task_id: str \| None = None, event_callback: EventCallback \| None = None)` | `TurnResult` | 异步执行完整轮次（不阻塞事件循环，支持 `asyncio.CancelledError` 自动取消） |
| `astream(user_message: str, *, conversation_history: list[dict[str, Any]] \| None = None, system_message: str \| None = None, task_id: str \| None = None, event_callback: EventCallback \| None = None)` | `AsyncIterator[StreamEvent]` | 实时流式产出 `StreamEvent`（文本/思考增量、工具进度、审批、用量、结束） |
| `interrupt(reason: str \| None = None, *, hard_cancel: bool = False)` | `None` | 线程安全地中断当前运行中的轮次及所有派生子智能体 |
| `steer(message: str)` | `bool` | 在当前轮次运行中注入引导指令（下一迭代作为独立 `user` 消息送达） |
| `compress_now(messages: list[dict[str, Any]] \| None = None, *, focus_topic: str \| None = None, force: bool = True, system_message: str \| None = None)` | `list[dict[str, Any]]` | 显式触发上下文压缩并同步刷新系统提示缓存 |
| `reconfigure(*, provider=None, fallback_providers=None, auxiliary_providers=None, max_iterations=None, approval=None, compression=None, delegation=None, skill_curator=None, redact_secrets=None, extra_secrets_to_redact=None, system_prompt=_UNSET, system_prompt_append=_UNSET, enabled_toolsets=_UNSET, disabled_toolsets=None, defer_tool_search=None, refresh_prompt=False, approval_handler=_UNSET, clarify_handler=_UNSET, curator_review_handler=_UNSET, event_callback=_UNSET, llm_client=_UNSET)` | `AgentConfig` | 线程安全、原子回滚的运行时热更新（默认 `refresh_prompt=False` 保护 KV Prompt Cache） |
| `async areconfigure(**kwargs)` | `AgentConfig` | `reconfigure()` 的异步封装（通过 `asyncio.to_thread` 等待活跃轮次边界） |
| `curate_skills(*, apply: bool \| None = None, force: bool = True)` | `CurationResult` | 同步执行会话轨迹技能蒸馏 |
| `async acurate_skills(*, apply: bool \| None = None, force: bool = True)` | `CurationResult` | 异步执行会话轨迹技能蒸馏 |
| `reset_session(new_session_id: str \| None = None)` | `str` | 结束当前会话（按需自动蒸馏），清空历史与提示缓存，开启并返回新 `session_id` |
| `connect_mcp(*, raise_on_error: bool = False)` | `dict[str, list[Any]]` | 同步连接 `config.mcp_servers` 并将发现的工具注册到 `self.tool_registry` |
| `async aconnect_mcp(*, raise_on_error: bool = False)` | `dict[str, list[Any]]` | 异步连接 `config.mcp_servers` 并注册工具（绑定当前事件循环） |
| `close()` | `None` | 关闭会话：按需自动蒸馏、清理后台进程/终端后端/MCP 连接与内部拥有的客户端 |
| `async aclose()` | `None` | 异步安全关闭（在当前事件循环中执行异步蒸馏与 MCP 断开后再释放资源） |

### 2.2 `TurnResult`

`hermes_core.agent.loop.TurnResult`（dataclass）：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `final_response` | `str` | 必填 | 本轮最终助手回复文本 |
| `messages` | `list[dict[str, Any]]` | 必填 | 本轮结束后的完整消息列表 |
| `api_calls` | `int` | `0` | 本轮主模型 API 调用次数 |
| `completed` | `bool` | `True` | 是否正常完成（中断或失败时为 `False`） |
| `interrupted` | `bool` | `False` | 是否因 `InterruptToken` 中断而终止 |
| `failed` | `bool` | `False` | 是否因不可恢复错误失败 |
| `error` | `str \| None` | `None` | 错误描述信息 |
| `failure_reason` | `str \| None` | `None` | 归一化失败原因标签 |
| `turn_id` | `str` | `""` | 本轮唯一标识 |
| `session_id` | `str` | `""` | 所属会话 ID |
| `usage` | `dict[str, int]` | `{}` | 本轮累计 Token 用量 |
| `compressed` | `bool` | `False` | 本轮期间是否执行过上下文压缩 |
| `pending_steer` | `list[str]` | `[]` | 因预算耗尽或中断未能消费的剩余 `/steer` 指令 |
| `metadata` | `dict[str, Any]` | `{}` | 扩展元数据 |

### 2.3 `DefaultContextEngine`、`DelegationRunner`、`SkillCurator` 与 `IterationBudget`

- **`DefaultContextEngine`**（`hermes_core.agent.context_engine`，继承 `ContextCompressor` 并实现 `ContextEngine`）：
  - `__init__(config: CompressionConfig | None = None, *, model: str = "", provider: str = "", context_length: int | None = None, auxiliary_client: AuxiliaryClient | None = None, redact_secrets: bool = True, extra_secrets: Sequence[str] = ())`
  - 核心方法：`should_compress(prompt_tokens=None, messages=None) -> bool`、`should_compress_info(...) -> tuple[bool, str | None]`、`prune_tool_results_only(messages, current_tokens=None, *, cold_cache=False, turn_start=None) -> tuple[list[dict], int]`、`compress(messages, *, current_tokens=None, focus_topic=None, force=False, memory_context="", bypass_cooldown=False, todo_injection=None) -> list[dict]`、`update_model(model: str, context_length: int) -> None`、`reconfigure(config: CompressionConfig, *, redact_secrets=None, extra_secrets=None) -> None`、`clone_for_agent(*, interrupt_token=None, auxiliary_client=None) -> DefaultContextEngine`、`get_status() -> dict[str, Any]`。
- **`DelegationRunner`**（`hermes_core.agent.subagents`）：
  - `__init__(parent_agent: AIAgent)`
  - `__call__(tasks: Sequence[Mapping[str, Any]], *, ctx=None, parent_agent=None, config=None, delegation_provider=None, interrupt_token=None) -> dict[str, Any]`（执行单任务或并行多任务委派并返回聚合结果）。
- **`DefaultDelegationProvider`**（`hermes_core.agent.subagents`）：
  - 属性 `name -> str`；方法 `resolve_route(task: Mapping[str, Any], config: DelegationConfig) -> DelegationRoute`。
- **`SkillCurator`**（`hermes_core.agent.curator`）：
  - `__init__(auxiliary_client: AuxiliaryClient, skill_source: SkillSource | None, config: SkillCuratorConfig | None = None, *, review_handler=None, redactor=None, hook_registry=None)`
  - 方法：`should_curate(messages, *, force=False) -> tuple[bool, str]`、`format_trajectory(messages, *, max_chars=None) -> str`、`curate(messages, *, apply=None, force=False) -> CurationResult`、`async acurate(messages, *, apply=None, force=False) -> CurationResult`、`reconfigure(*, config=None, review_handler=_UNSET, redactor=None) -> None`。
- **`IterationBudget`**（`hermes_core.agent.iteration_budget`）：
  - `__init__(max_total: int)`
  - 属性：`used -> int`、`remaining -> int`、`exhausted -> bool`、`usage_ratio -> float`。
  - 方法：`consume(n: int = 1) -> bool`、`refund(n: int = 1) -> None`、`snapshot() -> dict[str, int]`。

---

## 3. 不可变配置：`hermes_core.config`

完整字段类型、默认值、约束与热更新矩阵请参阅权威文档 **[配置与热更新指南](./configuration.md)**。此处列出全部 8 个 frozen dataclass 与 1 个枚举类索引：

| 类 / 枚举 | 字段 / 成员数量 | 核心职责 |
| --- | --- | --- |
| `ApiMode(StrEnum)` | 4 枚举值 | `CHAT_COMPLETIONS`, `RESPONSES`, `ANTHROPIC`, `GOOGLE_GENAI` |
| `AgentConfig` | 20 字段 | 顶层不可变配置；含 `resolve_auxiliary_provider(task)` 与 `resolve_workspace_roots()` |
| `ProviderConfig` | 17 字段 | 单个 LLM 路由、企业网关 `base_url`/`api_version`/`default_headers`/`extra_body`、TLS（`ssl_verify: bool \| str`, `client_cert`） |
| `CompressionConfig` | 4 字段 | `enabled`, `threshold_ratio`, `target_ratio`, `summary_max_tokens` |
| `TerminalConfig` | 8 字段 | `backend`, `env`, `timeout_seconds`, `max_output_chars`, `daemon_term_grace_seconds`, `allow_host_home`, `allow_host_code_execution`, `backend_options` |
| `ApprovalConfig` | 6 字段 | `mode`（`"auto" \| "ask" \| "deny" \| "smart"`）, `allow_patterns`, `write_allow_patterns`, `deny_patterns`, `check_file_writes`, `workspace_roots` |
| `DelegationConfig` | 8 字段 | 子智能体并发度、最大嵌套深度、超时、迭代上限、编排者开关、MCP 继承、子模型路由 |
| `SkillCuratorConfig` | 5 字段 | `enabled`, `auto_on_session_end`, `auto_apply`, `min_tool_calls`, `max_skills_per_session` |
| `MCPServerConfig` | 10 字段 | 单个外部 MCP 服务器配置（`stdio` / `streamable_http` / `sse` + 工具过滤） |

---

## 4. 流式事件：`hermes_core.events`

### 4.1 `EventType(StrEnum)`（全部 17 个事件类型）

| 枚举名 | 字符串值 | 说明 |
| --- | --- | --- |
| `TURN_START` | `"turn_start"` | 轮次开始 |
| `ITERATION_START` | `"iteration_start"` | 单个 LLM + 工具迭代开始 |
| `TEXT_DELTA` | `"text_delta"` | 模型输出正文增量（内容位于 `event.text`） |
| `THINKING_DELTA` | `"thinking_delta"` | 模型思考/推理增量（内容位于 `event.text`） |
| `TOOL_CALL_START` | `"tool_call_start"` | 工具即将执行（参数已脱敏，工具名位于 `event.tool_name`） |
| `TOOL_CALL_END` | `"tool_call_end"` | 工具执行结束 |
| `TOOL_PROGRESS` | `"tool_progress"` | 工具执行中的长任务心跳/进度提示 |
| `APPROVAL_REQUIRED` | `"approval_required"` | 触发审批决策请求（脱敏后载荷） |
| `CLARIFY_REQUIRED` | `"clarify_required"` | 触发结构化澄清请求 |
| `COMPRESSION_START` | `"compression_start"` | 上下文压缩开始 |
| `COMPRESSION_END` | `"compression_end"` | 上下文压缩完成 |
| `SUBAGENT_START` | `"subagent_start"` | 子智能体任务启动 |
| `SUBAGENT_END` | `"subagent_end"` | 子智能体任务完成 |
| `STATUS` | `"status"` | 通用状态通知（例如模型故障切换、重试提示） |
| `USAGE` | `"usage"` | Token 用量快照（位于 `event.usage`） |
| `TURN_END` | `"turn_end"` | 轮次结束（含最终状态摘要） |
| `ERROR` | `"error"` | 异常或错误事件（信息位于 `event.error`） |

### 4.2 `StreamEvent`（dataclass）

| 字段 | 类型 | 默认值 |
| --- | --- | --- |
| `type` | `EventType` | 必填 |
| `session_id` | `str` | `""` |
| `turn_id` | `str` | `""` |
| `iteration` | `int` | `0` |
| `timestamp` | `float` | `time.time()` |
| `data` | `dict[str, Any]` | `{}` |
| `text` | `str \| None` | `None` |
| `tool_name` | `str \| None` | `None` |
| `tool_call_id` | `str \| None` | `None` |
| `usage` | `dict[str, int] \| None` | `None` |
| `error` | `str \| None` | `None` |

方法：`to_dict() -> dict[str, Any]`。类型别名：`EventCallback = Callable[[StreamEvent], Any]`。

---

## 5. 运行时与扩展协议：`hermes_core.runtime`

### 5.1 `HookRegistry`（`hermes_core.runtime.hooks`）

- 构造：`HookRegistry(*, callback_timeout: float | None = None, fail_closed_hooks: frozenset[str] = FAIL_CLOSED_HOOKS)`
- 方法：
  - `register(hook_name: str, callback: Callable[..., Any], *, priority: int = 100, owner: str | None = None) -> Callable[[], None]`（返回幂等注销函数）
  - `on(hook_name: str, *, priority: int = 100, owner: str | None = None)`（装饰器）
  - `unregister(hook_name: str, callback: Callable[..., Any]) -> int`
  - `unregister_owner(owner: str) -> int`
  - `clear(hook_name: str | None = None) -> None`
  - `has_hooks(hook_name: str) -> bool`
  - `list_hooks(hook_name: str | None = None) -> list[HookEntry]`
  - `clone() -> HookRegistry`
  - `fire(hook_name: str, /, **kwargs: Any) -> list[Any]` / `async afire(hook_name: str, /, **kwargs: Any) -> list[Any]`
  - `emit(hook_name: str, /, **kwargs: Any) -> list[Any]` / `async aemit(hook_name: str, /, **kwargs: Any) -> list[Any]`
  - `emit_event(event: StreamEvent) -> list[Any]`

### 5.2 `InterruptToken`（`hermes_core.runtime.context`）

- 属性：`reason -> str | None`、`message -> str | None`。
- 方法：
  - `is_set() -> bool` / `is_interrupted() -> bool` / `is_hard_cancel() -> bool`
  - `wait(timeout: float | None = None) -> bool`
  - `trigger(reason: str | None = None, *, message: str | None = None, hard_cancel: bool = False) -> None`（幂等触发，每次触发周期回调最多执行一次）
  - `cancel(reason: str | None = None, *, message: str | None = None) -> None`（硬取消简写）
  - `clear() -> None`
  - `request_yield() -> None` / `yield_requested() -> bool` / `consume_yield() -> bool`
  - `register_callback(callback: Callable[[], None]) -> Callable[[], None]`
  - `create_child() -> InterruptToken` / `detach_child(child: InterruptToken) -> None`

### 5.3 `SecretRedactor`（`hermes_core.runtime.redaction`）

- 构造：`SecretRedactor(*, enabled: bool = True, extra_secrets: Sequence[str] = (), extra_patterns: Sequence[str | re.Pattern[str]] = ())`
- 方法：
  - `redact(text: str, *, force: bool = False, code_file: bool = False, file_read: bool = False, secret_file: bool = False, redact_url_credentials: bool = False) -> str`
  - `redact_terminal(output: str, command: str | None = None, *, force: bool = False) -> str`
  - `redact_structured(obj: Any, *, force: bool = False, **kwargs: Any) -> Any`
  - `redact_egress(text: str, *, urls: bool = False) -> str`
- 模块便捷函数：`redact_text(...)`、`redact_structured(...)`、`redact_terminal_output(...)`、`redact_for_egress(...)`、`mask_secret(...)`、`is_secret_field_name(...)`。

### 5.4 核心扩展协议与数据模型（`hermes_core.runtime.protocols`）

| 协议 / ABC / 数据模型 | 核心方法或字段 |
| --- | --- |
| `SessionStore` (ABC) | `create_session`, `get_session`, `save_session`, `append_message`, `update_messages`, `list_sessions`, `delete_session`, `search_messages`, `close` |
| `MemoryStore` (ABC) | `read`, `write`, `append`, `delete`, `list_entries`, `search`, `render_for_prompt` |
| `SkillSource` (ABC) | `list_skills`, `get_skill`, `get_skill_file`, `save_skill`, `delete_skill` |
| `ContextEngine` (ABC) | `prepare_messages`, `update_from_response`, `should_compress`, `should_compress_info`, `compress`, `prune_tool_results_only`, `on_turn_complete`, `on_session_start`, `on_session_end`, `on_session_reset`, `get_tools`, `get_tool_schemas`, `handle_tool_call`, `get_status`, `update_model`, `reconfigure`, `clone_for_agent` |
| `DelegationProvider` (ABC) | `resolve_route(task, config) -> DelegationRoute`, `extra_task_schema_params()`, `description()` |
| `ApprovalHandler` (Protocol) | `approve(request: ApprovalRequest) -> ApprovalDecision \| Awaitable[ApprovalDecision]` |
| `ClarifyHandler` (Protocol) | `clarify(request: ClarifyRequest) -> ClarifyResponse \| Awaitable[ClarifyResponse]` |
| `CuratorReviewHandler` (Protocol) | `review(proposal: SkillCurationProposal) -> bool \| Awaitable[bool]` |
| `TerminalBackend` (Protocol) | `execute(...)`, `start_background(...)`, `cleanup()` |
| 数据模型 | `SessionRecord`, `MessageRecord`, `SearchHit`, `MemoryEntry`, `SkillDocument`, `SkillCurationProposal`, `CurationResult`, `ApprovalAction`, `RiskLevel`, `ApprovalRequest`, `ApprovalDecision`, `ClarifyRequest`, `ClarifyResponse`, `CommandResult`, `DelegationRoute`, `DelegationRouteError` |

---

## 6. 持久化存储：`hermes_core.persistence`

| 类 | 构造签名 | 关键方法 |
| --- | --- | --- |
| `InMemorySessionStore` | `InMemorySessionStore()` | `create_session`, `get_session`, `save_session`, `append_message`, `update_messages`, `list_sessions`, `delete_session`, `search_messages`（均支持 `tenant_id: str = ""`） |
| `SQLiteSessionStore` | `SQLiteSessionStore(db_path: str \| Path, *, busy_timeout_ms: int = 5000)` | 同 `SessionStore` 全部方法（WAL 模式、FTS5 全文检索、复合 `(tenant_id, session_id)` 主键、无损保留 `extra_json` 协议重放 sidecar、`ON CONFLICT DO UPDATE`），外加 `close()` 与只读属性 `db_path`, `fts5_enabled` |
| `ScopedSessionStore` | `ScopedSessionStore(inner: SessionStore, tenant_id: str)` | 包装任意 `SessionStore` 并强制锁定 `tenant_id` 命名空间，防止跨租户查询或接管；属性 `tenant_id`, `inner` |
| `InMemoryMemoryStore` | `InMemoryMemoryStore(initial_entries: Mapping[str, str] \| Sequence[MemoryEntry] \| None = None)` | `read`, `write`, `append`, `delete`, `list_entries`, `search`, `render_for_prompt` |
| `InMemorySkillSource` | `InMemorySkillSource(skills: Sequence[SkillDocument] \| None = None)` | `list_skills`, `get_skill`, `get_skill_file`, `save_skill`, `delete_skill` |
| `DirectorySkillSource` | `DirectorySkillSource(directories: Sequence[str \| Path], *, writable_dir: str \| Path \| None = None, max_depth: int = 6)` | 扫描 `SKILL.md`（防符号链接逃逸、支持 `references/` 等支持文件），写入原子替换并保持单份 Frontmatter；属性 `directories`, `writable_dir` |

---

## 7. LLM 协议适配器：`hermes_core.providers`

### 7.1 核心基类与数据结构（`hermes_core.providers.base`）

- **`LLMClient`** (ABC)：
  - 抽象属性：`provider_name -> str`、`model -> str`、`api_mode -> str`。
  - 抽象方法：`complete(messages, *, tools=None, tool_choice=None, model=None, max_tokens=None, temperature=None, top_p=None, stop=None, reasoning=None, reasoning_effort=None, stream=True, on_text_delta=None, on_thinking_delta=None, on_tool_call_start=None, on_first_delta=None, is_interrupted=None, callbacks=None, prompt_cache=True, cache_ttl="5m", static_system_prefix=None, session_id=None, extra_headers=None, extra_body=None, timeout=None, stream_stale_timeout=None) -> LLMResponse`。
  - 方法：`close() -> None`。
- **`LLMResponse`**（dataclass）：字段 `content`, `tool_calls`, `finish_reason`, `reasoning`, `usage`, `model`, `response_id`, `provider_data`, `raw_response`；属性 `has_tool_calls`, `reasoning_details`, `anthropic_content_blocks`, `google_content_parts`, `codex_reasoning_items`, `codex_message_items`；方法 `to_assistant_message() -> dict[str, Any]`。
- **`ToolCall`**（dataclass）：字段 `id`, `name`, `arguments`, `provider_data`, `args_repaired`；方法 `parse_arguments() -> dict[str, Any]`、`to_openai_dict() -> dict[str, Any]`。
- **`UsageInfo`**（dataclass）：字段 `prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`, `cache_creation_tokens`, `reasoning_tokens`；类方法 `from_openai`, `from_responses`, `from_anthropic`, `from_google_genai`；方法 `to_dict() -> dict[str, int]`。

### 7.2 工厂与四大协议客户端

- **`ClientFactory`**（`hermes_core.providers.client_factory`）：
  - `__init__(*, metadata_registry=None, error_classifier=None, builders=None)`
  - 方法：`register(api_mode, builder) -> None`、`create(config: ProviderConfig, *, api_key_override=None, validate=True, **adapter_kwargs) -> LLMClient`、`resolve_context_length(config) -> int`、`resolve_max_output_tokens(config) -> int | None`。
- **`create_llm_client(config: ProviderConfig, *, api_key_override=None, error_classifier=None, validate=True, **adapter_kwargs) -> LLMClient`**。
- **`OpenAIClient`**（`hermes_core.providers.openai_client`）：支持 `api_mode="chat_completions"` 与 `api_mode="responses"`（无状态 `store=False` + 加密推理重放）。
- **`AnthropicClient`**（`hermes_core.providers.anthropic_adapter`）：支持 Anthropic Messages API、自适应/手动思考模式、4 断点 Prompt Caching 与 `RejectedThinkingTracker` 恢复。
- **`GoogleGenAIClient`**（`hermes_core.providers.google_genai_adapter`）：基于官方 `google-genai` SDK，`HttpOptions` 支持企业网关、`api_version`、`ThinkingConfig` 与 `google_content_parts`（`thought_signature` Base64 无损重放）。

### 7.3 错误分类与模型元数据

- **`ErrorClassifier`**（`hermes_core.providers.error_classifier`）：
  - `classify(error: Exception, *, provider="", model="", approx_tokens=0, context_length=200000, num_messages=0, base_url="") -> ClassifiedError`
- **`ModelMetadataRegistry`**（`hermes_core.providers.metadata`）：
  - `register(metadata: ModelMetadata) -> None`、`set_context_length(model: str, context_length: int) -> None`、`set_max_output_tokens(model: str, max_output_tokens: int) -> None`、`get_context_length(model, *, provider="", config_context_length=None) -> int`、`get_max_output_tokens(model, *, default=16384) -> int`、`get_metadata(...) -> ModelMetadata`。

---

## 8. 安全审批与澄清：`hermes_core.approval`

### 8.1 `ApprovalGate`（`hermes_core.approval.gate`）

- 构造：
  ```python
  class ApprovalGate:
      def __init__(
          self,
          config: ApprovalConfig | None = None,
          *,
          handler: ApprovalHandler | ApprovalCallable | None = None,
          smart_evaluator: SmartApprovalEvaluator | Any | None = None,
          event_callback: EventCallback | None = None,
          extra_secrets_to_redact: Iterable[str] = (),
          redactor: SecretRedactor | None = None,
          enforce_hardline: bool = True,
          denial_breaker_threshold: int = 3,
          smart_deny_allows_override: bool = False,
          home_dirs: Iterable[str | Path] = (),
          handler_timeout: float | None = None,
      ) -> None: ...
  ```
- 核心评估方法（全部提供同步与异步版本）：
  - `check_command(command, *, env=None, session_id="", tool_name="terminal", tool_call_id="", is_sandboxed=False, include_remote_writes=False, sudo_password_configured=False) -> GateResult` / `async acheck_command(...)`
  - `check_write(path, *, content=None, cwd=None, session_id="", tool_name="write_file", tool_call_id="", verb="Write", scan_content=False, check_symlink_entry=False) -> GateResult` / `async acheck_write(...)`
  - `check_execute_code(code, *, session_id="", tool_name="execute_code", tool_call_id="", is_sandboxed=False, one_shot=True) -> GateResult` / `async acheck_execute_code(...)`
  - `request_approval(tool_name, action, target, reason, *, risk_level=RiskLevel.HIGH, pattern_key=None, session_id="", tool_call_id="", details=None, one_shot=False) -> GateResult` / `async arequest_approval(...)`
- 运行时策略与热更新方法：
  - `reconfigure(*, config=None, workspace_roots=None, handler=_UNSET, smart_evaluator=_UNSET, redactor=None, event_callback=_UNSET, clear_session_grants=False) -> ApprovalConfig`
  - `allow_session(pattern_key, *, session_id="") -> None`、`allow_pattern(pattern, *, session_id="") -> None`、`allow_write_pattern(pattern, *, session_id="") -> None`、`deny_pattern(pattern, *, session_id="") -> None`、`is_session_allowed(pattern_key, *, session_id="") -> bool`
  - `enable_yolo(*, session_id="") -> None`、`disable_yolo(*, session_id="") -> None`、`is_yolo_enabled(*, session_id="") -> bool`
  - `clear_session(session_id="") -> None`、`reset() -> None`、`clone() -> ApprovalGate`

### 8.2 `ClarifyGate`、`SmartApprovalEvaluator` 与安全检测函数

- **`ClarifyGate`**（`hermes_core.approval.clarify`）：
  - `__init__(handler=None, *, event_callback=None, handler_timeout=None)`
  - 属性：`handler`, `is_available -> bool`。
  - 方法：`reconfigure(*, handler=_UNSET, event_callback=_UNSET) -> None`、`ask` / `aask`、`clarify` / `aclarify`、`ask_batch` / `aask_batch`。
- **`SmartApprovalEvaluator`**（`hermes_core.approval.smart`）：
  - `__init__(llm: SmartLLMCallable | Any, *, operator_policy: str = "", timeout: float | None = 30.0, max_tokens: int = 16)`
  - 方法：`evaluate(target: str, description: str, *, action: str = "execute_command") -> SmartVerdict`、`async aevaluate(...) -> SmartVerdict`。
- **静态安全分析函数**：
  - `classify_file_read(path, *, cwd=None, home_dirs=(), workspace_roots=(), config=None) -> str | None`（`hermes_core.approval.write_approval`）
  - `classify_file_write(path, *, workspace_roots=(), config=None, cwd=None, home_dirs=(), content=None, scan_content=False, verb="Write", check_symlink_entry=False) -> WriteCheckResult`（`hermes_core.approval.write_approval`）
  - `analyze_command(command, *, env=None, home_dirs=(), include_remote_writes=False, sudo_password_configured=False) -> CommandAnalysis`（`hermes_core.approval.detection`）
  - `scan_for_threats(content: str, scope: str = "context") -> list[str]`（`hermes_core.approval.detection`）

---

## 9. 终端后端与进程表：`hermes_core.terminal_backends`

- **`TerminalBackend`** (ABC，`hermes_core.terminal_backends.base`)：
  - 构造：`TerminalBackend(*, cwd: str, timeout: float = 120.0, max_output_chars: int = 50000, env: Mapping[str, str] | None = None, persist_env: bool = True, process_registry: ProcessRegistry | None = None)`
  - 类属性：`is_local: bool`、`is_ephemeral_sandbox: bool`。
  - 核心方法：`name`（属性）、`execute(command, *, cwd=None, timeout=None, env=None, interrupt_token=None, max_output_chars=None, stdin_data=None, bounded_capture=True, allow_cwd_fallback=False, rewrite_compound_background=True, on_activity=None) -> CommandResult`、`start_background(command, *, cwd=None, env=None, use_pty=False, owner_task_id="", session_key="", persist_on_release=False) -> BackgroundProcessHandle`、`clone_for_subagent(task_id: str) -> TerminalBackend`、`get_temp_dir() -> str`、`cleanup() -> None`。
- **`LocalTerminalBackend`**（`hermes_core.terminal_backends.local`）：
  - `__init__(config: TerminalConfig | None = None, *, cwd: str | None = None, timeout=None, max_output_chars=None, env=None, persist_env=True, daemon_term_grace_seconds=None, allow_host_home=None, task_id=None, process_registry=None)`
  - 额外方法：`build_run_env(extra_env=None, *, pty=False) -> dict[str, str]`。
- **`TerminalBackendFactory`** & **`create_terminal_backend`**（`hermes_core.terminal_backends.factory`）：
  - `TerminalBackendFactory(*, custom_backends=None)`：`register(name, builder, *, overwrite=False)`、`unregister(name) -> bool`、`has(name) -> bool`、`list_backends() -> tuple[str, ...]`、`clone() -> TerminalBackendFactory`、`create(config, process_registry=None, *, cwd=None, task_id=None, **kwargs) -> TerminalBackend`。
  - `create_terminal_backend(config, process_registry=None, *, cwd=None, task_id=None, factory=None, custom_backends=None, **kwargs) -> TerminalBackend`。
- **`ProcessRegistry`**（`hermes_core.terminal_backends.process_registry`）：
  - `__init__(*, daemon_term_grace_seconds=5.0, max_output_chars=200000, max_processes=64, default_wait_timeout=180.0, finished_ttl_seconds=1800, on_output=None, redactor=None)`
  - 启动与收编：`spawn_local(...)`、`adopt_local(...)`、`spawn_via_env(...)`。
  - 控制与查询（均支持 `caller_task_id` / `allowed_owner_ids` 归属隔离）：`get`、`poll`、`read_log`、`wait`、`write_stdin`、`submit_stdin`、`close_stdin`、`kill_process`、`list_sessions`。
  - 交接与清理：`transfer_ownership` / `handoff`、`count_running`、`running_owned_by`、`kill_all`、`cleanup(task_id=None, *, include_persisted=True)`。

---

## 10. 工具系统与 MCP：`hermes_core.tools`

### 10.1 `ToolRegistry`、`ToolEntry` 与 `ToolExecutionContext`（`hermes_core.tools.registry`）

- **`ToolRegistry`**：
  - 注册与裁剪：`register(name, toolset, schema, handler, *, check_fn=None, is_async=None, description="", emoji="", max_result_size_chars=None, dynamic_schema_overrides=None, override=False, execution_timeout=None, compat_args=(), self_checked_args=(), deadline_floor=None, search_hint="", is_builtin=False, deferrable=None) -> ToolEntry`、`unregister(name) -> bool` / `deregister(name) -> bool`、`register_toolset(name, description="", tools=(), includes=()) -> ToolsetSpec`、`register_toolset_alias(alias, toolset) -> None`、`clone() -> ToolRegistry`。
  - 查询与 Schema 生成：`get(name)` / `get_entry(name)`、`list_tools(*, toolset=None)`、`list_tool_names(*, toolset=None)`、`get_definitions(tool_names=None, *, ctx=None)`、`definition_for(name, *, ctx=None)`、`normalize_handler_result(name, result, *, max_error_chars=2048)`、`is_builtin(entry)`。
- **`ToolExecutionContext`**（dataclass）：携带 `session_id`, `turn_id`, `tool_call_id`, `task_id`, `workspace_dir`, `terminal_backend`, `process_registry`, `approval_gate`, `approval_handler`, `clarify_gate`, `clarify_handler`, `session_store`, `memory_store`, `skill_source`, `hook_registry`, `interrupt_token`, `delegation_runner`, `delegation_provider`, `delegation_config`, `todo_store`, `redactor`, `registry`, `enabled_tools`（运行时解析后的激活工具名快照，由框架填充）, `enabled_toolsets`, `disabled_toolsets`, `redact_secrets`, `extra_secrets`, `agent_config`, `parent_agent`, `metadata`, `file_state`；方法 `with_call(*, tool_call_id=None, turn_id=None, task_id=None, enabled_tools=None) -> ToolExecutionContext`。
- **便捷响应构造**：`tool_result(data=None, **kwargs) -> str`、`tool_error(message, **extra) -> str`。

### 10.2 `ToolExecutor`（`hermes_core.tools.executor`）

- 构造：`ToolExecutor(registry: ToolRegistry, *, tool_search_config: ToolSearchConfig | None = None, max_error_chars: int = 2048)`
- 方法：
  - `execute(tool_name, arguments=None, ctx=None, *, catalog=None, search_ledger=None) -> str`（别名 `dispatch`）
  - `execute_detailed(...) -> ToolExecutionResult`（包含 `tool_name`, `output`, `status`, `duration_ms`, `error`, `blocked`）
  - `async aexecute(...) -> str`
  - `async aexecute_detailed(...) -> ToolExecutionResult`

### 10.3 内置注册、Schema 解析、延迟搜索与 MCP

- **`register_builtin_tools(registry: ToolRegistry, *, include_toolsets: Iterable[str] | None = None, exclude_toolsets: Iterable[str] | None = None) -> list[str]`**（`hermes_core.tools.builtin`）
- **Schema 解析与清洗**（`hermes_core.tools.schemas`）：
  - `resolve_tool_definitions(registry, *, ctx=None, enabled_toolsets=None, disabled_toolsets=None, defer_tool_search=False, tool_search_config=None, context_length=None, sanitize=True, skip_tool_search_assembly=False, extra_rewriters=None) -> list[dict[str, Any]]`
  - `resolve_tool_definitions_with_metadata(...) -> ResolvedToolSurface`
  - `sanitize_tool_schemas(tools) -> list[dict[str, Any]]`、`unrename_tool_args(params_schema, args, root_schema=None) -> Any`、`apply_dynamic_schemas(tool_defs, *, extra_rewriters=None) -> list[dict[str, Any]]`
- **延迟工具发现**（`hermes_core.tools.tool_search`）：
  - `ToolSearchConfig(enabled="off", threshold_pct=5.0, search_default_limit=5, max_search_limit=25, listing="auto", listing_max_tokens=4000, defer_tools=frozenset())`
  - `SearchLedger()`、`assemble_tool_defs(...)`、`dispatch_tool_search(...)`、`dispatch_tool_describe(...)`、`resolve_underlying_call(...)`
- **`MCPClientManager`**（`hermes_core.tools.mcp.manager`）：
  - `__init__(servers: Sequence[MCPServerConfig] = (), registry: ToolRegistry | None = None, *, client_factory=None)`
  - 管理：`bind_registry(registry)`、`add_server(config)`、`remove_server(name)`、`list_servers() -> list[str]`、`get_client(name)`、`status() -> dict[str, MCPServerState]`、`list_registered_tools(server_name=None) -> list[str]`
  - 异步连接与调用：`async aconnect_server(name)`、`async aconnect_all(*, raise_on_error=False)`、`async adisconnect_server(name)`、`async aclose_all()`、`async acall_tool(server_name, original_tool_name, arguments, *, timeout=None) -> str`
  - 同步连接与释放：`connect_server(name)`、`connect_all(*, raise_on_error=False)`、`disconnect_server(name)`、`close_all()`
