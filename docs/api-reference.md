# Hermes Core API 参考

本文对应 `hermes-core` 0.1.0 的当前源码，适用于 Python 3.14 及以上。先看[快速入门](./quickstart.md)运行离线回合，再按需查阅[配置](./configuration.md)、[架构](./architecture.md)或[单机多进程调度](./local-sqlite-workers.md)。

签名省略 `self`、`cls` 和以下划线开头的内部参数。`*` 后的参数只能按名称传入，`/` 前的参数只能按位置传入。`async` 方法需 `await`，`astream()` 直接用于 `async for`。`_UNSET` 表示未传值。数据类的空列表、字典及时间戳由各实例单独创建。

## 1. 顶层导出

以下 72 个名称可直接从 `hermes_core` 导入。其他章节提到的子包扩展需从相应子包导入。

| 分类 | 公开名称 |
| --- | --- |
| 版本 | `__version__` |
| 回合与预算 | `AIAgent`、`DefaultContextEngine`、`DefaultDelegationProvider`、`IterationBudget`、`SkillCurator`、`TurnResult` |
| 配置 | `AgentConfig`、`ApiMode`、`ApprovalConfig`、`CompressionConfig`、`DelegationConfig`、`MCPServerConfig`、`ProviderConfig`、`SkillCuratorConfig`、`TerminalConfig` |
| 事件 | `EventCallback`、`EventType`、`StreamEvent` |
| 运行时与协议 | `ApprovalAction`、`ApprovalDecision`、`ApprovalHandler`、`ApprovalRequest`、`ClarifyHandler`、`ClarifyRequest`、`ClarifyResponse`、`CommandResult`、`ContextEngine`、`CurationResult`、`CuratorReviewHandler`、`DelegationProvider`、`HookRegistry`、`InterruptToken`、`MemoryEntry`、`MemoryStore`、`MessageRecord`、`RiskLevel`、`SearchHit`、`SessionRecord`、`SessionStore`、`SkillCurationProposal`、`SkillDocument`、`SkillSource`、`TerminalBackend` |
| 存储 | `DirectorySkillSource`、`InMemoryMemoryStore`、`InMemorySessionStore`、`InMemorySkillSource`、`ScopedSessionStore`、`SQLiteSessionStore` |
| 模型 | `AnthropicClient`、`ClientFactory`、`GoogleGenAIClient`、`LLMClient`、`LLMResponse`、`OpenAIClient`、`ToolCall`、`UsageInfo`、`create_llm_client` |
| 审批和澄清 | `ApprovalGate`、`ClarifyGate`、`SmartApprovalEvaluator` |
| 终端 | `LocalTerminalBackend`、`ProcessRegistry`、`TerminalBackendFactory`、`create_terminal_backend` |
| 工具与 MCP | `MCPClientManager`、`ToolEntry`、`ToolExecutionContext`、`ToolExecutor`、`ToolRegistry`、`register_builtin_tools` |

## 2. Agent 和回合

### 2.1 构造与资源归属

`AIAgent` 接收一个 `AgentConfig`，可选协作者按名称注入。未传 `tool_registry` 时创建并填充内置工具。传入 `ToolRegistry()` 可从空工具表起步。构造时读取或创建会话，进入 `with` 或 `async with` 时连接已配置的 MCP 服务。

```text
AIAgent(
    config: AgentConfig, *, tool_registry: ToolRegistry | None = None,
    hook_registry: HookRegistry | None = None, session_store: SessionStore | None = None,
    memory_store: MemoryStore | None = None, skill_source: SkillSource | None = None,
    context_engine: ContextEngine | None = None, delegation_provider: DelegationProvider | None = None,
    approval_handler: ApprovalHandler | ApprovalCallable | None = None,
    clarify_handler: ClarifyHandler | ClarifyCallable | None = None,
    curator_review_handler: CuratorReviewHandler | CuratorReviewCallable | None = None,
    terminal_backend: TerminalBackend | None = None, process_registry: ProcessRegistry | None = None,
    llm_client: LLMClient | None = None,
    client_factory: Callable[[ProviderConfig], LLMClient] | None = None,
    event_callback: EventCallback | None = None, iteration_budget: IterationBudget | None = None,
    interrupt_token: InterruptToken | None = None,
    execution_pools: ExecutionPools | None = None,
)
```

| 属性或成员 | 读取或使用方式 |
| --- | --- |
| `config`、`session_id` | 分别表示已应用配置和当前会话 ID。重置会话后以 `agent.session_id` 为准 |
| `history` | 返回内存消息的深拷贝。当前实例和刚恢复的实例可能分别把系统提示词放在消息首行或单独保存，请通过 `system_prompt` 读取 |
| `session_usage` | 从会话记录恢复的主回合累计用量，加上本实例此后的用量。其他实例写入后不会自动刷新 |
| `system_prompt` | 已缓存的系统提示词。首次构建前可能为 `None` |
| `enabled_tool_names`、`tool_registry` | 读取前者会按需解析可用工具。动态注册后调用 `refresh_tools()` 重新解析 |
| `session_store`、`memory_store`、`skill_source` | 当前存储。顶层 Agent 默认使用各自的内存实现 |
| `context_engine`、`auxiliary_client`、`skill_curator` | 当前上下文管理器、辅助模型客户端和技能蒸馏器 |
| `approval_gate`、`clarify_gate`、`hook_registry` | 审批、澄清和回合钩子 |
| `interrupt_token`、`iteration_budget` | 根中断令牌和当前预算 |
| `execution_pools` | [宿主线程池](./configuration.md#execution-pools)，从 `hermes_core.runtime` 导入 `ExecutionPools(model=None, tools=None, storage=None, storage_batch_size=1)` |
| `terminal_backend`、`process_registry`、`mcp_manager` | 终端按需创建。未配置 MCP 时管理器为 `None`。委派任务通过任务 ID 共用父级进程表 |

### 2.2 调用与控制

```text
chat(
    message: str, *, system_message: str | None = None, event_callback: EventCallback | None = None,
) -> str
run_conversation(
    user_message: str, *, conversation_history: Sequence[Mapping[str, Any]] | None = None,
    system_message: str | None = None, task_id: str | None = None,
    event_callback: EventCallback | None = None,
) -> TurnResult
async arun_conversation(
    user_message: str, *, conversation_history: list[dict[str, Any]] | None = None,
    system_message: str | None = None, task_id: str | None = None,
    event_callback: EventCallback | None = None,
) -> TurnResult
astream(
    user_message: str, *, conversation_history: list[dict[str, Any]] | None = None,
    system_message: str | None = None, task_id: str | None = None,
    event_callback: EventCallback | None = None,
) -> AsyncIterator[StreamEvent]
```

`chat()` 只返回 `final_response`。若需区分完整回答、部分文本、中断和存储异常，请使用返回 `TurnResult` 的接口。显式传入 `conversation_history` 会替换本轮的起始历史，并触发会话同步。仅处理外部记录时请使用独立会话。

```text
interrupt(reason=None, *, hard_cancel=False) -> None
steer(message) -> bool
compress_now(
    messages=None, *, focus_topic=None, force=True, system_message=None,
) -> list[dict[str, Any]]
curate_skills(*, apply=None, force=True) -> CurationResult
async acurate_skills(*, apply=None, force=True) -> CurationResult
reset_session(new_session_id=None) -> str
refresh_tools() -> frozenset[str]
connect_mcp(*, raise_on_error=False) -> dict[str, list[Any]]
async aconnect_mcp(*, raise_on_error=False) -> dict[str, list[Any]]
close() -> None
async aclose() -> None
```

- `steer()` 返回是否成功入队。工具结果之后可插入独立用户消息。若指令来得较晚，请检查 `pending_steer`。
- `compress_now()` 省略消息时压缩当前会话。显式传入消息时只返回独立压缩结果。`reset_session()` 无参数时创建新会话，指定已有 ID 时加载对应存档。
- 同一实例的同步和异步回合串行执行。`interrupt()` 支持向子任务传播取消。`close()` 和 `aclose()` 停止接收回合，若仍有活动回合则请求取消，待回合退出后释放自建资源。宿主应等待该回合退出，再关闭自己注入的存储和客户端。

### 2.3 热更新

```text
reconfigure(
    *, provider=None, fallback_providers=None, auxiliary_providers=None, max_iterations=None,
    approval=None, compression=None, delegation=None, skill_curator=None, redact_secrets=None,
    extra_secrets_to_redact=None, system_prompt=_UNSET, system_prompt_append=_UNSET,
    enabled_toolsets=_UNSET, disabled_toolsets=None, defer_tool_search=None, refresh_prompt=False,
    approval_handler=_UNSET, clarify_handler=_UNSET, curator_review_handler=_UNSET,
    event_callback=_UNSET, llm_client=_UNSET,
) -> AgentConfig
async areconfigure(
    *, provider=None, fallback_providers=None, auxiliary_providers=None, max_iterations=None,
    approval=None, compression=None, delegation=None, skill_curator=None, redact_secrets=None,
    extra_secrets_to_redact=None, system_prompt=_UNSET, system_prompt_append=_UNSET,
    enabled_toolsets=_UNSET, disabled_toolsets=None, defer_tool_search=None, refresh_prompt=False,
    approval_handler=_UNSET, clarify_handler=_UNSET, curator_review_handler=_UNSET,
    event_callback=_UNSET, llm_client=_UNSET,
) -> AgentConfig
```

更新与回合共用同一队列。排队期间取消 `areconfigure()` 会撤回本次更新。默认实现提交更新后等待旧客户端关闭。`refresh_prompt=True` 使下一轮重新解析提示词和工具列表。其他刷新时机与 `None` 的语义见[配置与热更新](./configuration.md)。

### 2.4 TurnResult

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `final_response` | `str` | 必填 | 回答文本。未完成时可能为空或含部分内容 |
| `messages` | `list[dict[str, Any]]` | 必填 | 本轮结束时的消息，可能包含系统提示词和压缩摘要 |
| `api_calls` | `int` | `0` | 主循环计数。重试尝试不逐次累加，空回复重试会退还一次计数 |
| `completed` | `bool` | `True` | 回合是否正常完成。另行检查持久化状态 |
| `interrupted` | `bool` | `False` | 是否由中断信号结束 |
| `failed` | `bool` | `False` | 是否报告模型、钩子或响应错误。预算用尽时请检查 `completed` 和 `failure_reason` |
| `error` | `str \| None` | `None` | 原因说明 |
| `failure_reason` | `str \| None` | `None` | 例如 `blocked_by_hook`、`incomplete_tool_call`、`empty_response`、`budget_exhausted` |
| `turn_id` | `str` | `''` | 回合标识 |
| `session_id` | `str` | `''` | 会话标识 |
| `usage` | `dict[str, int]` | `{}` | 本轮主模型响应累计用量 |
| `compressed` | `bool` | `False` | 是否发生上下文压缩 |
| `pending_steer` | `list[str]` | `[]` | 尚未提交给模型的纠偏消息 |
| `metadata` | `dict[str, Any]` | `{}` | 成功回合含 `finish_reason`、`grace_turn`、`model` 和 `route_index`。主路由索引为 0 |

存储写入异常时，`metadata` 会附带 `persisted=False`、`persistence_errors` 和 `message_revision`。流式调用在 `TURN_END.data` 中检查同样的字段。保存异常时，先核对消息和已执行的工具，避免重跑造成重复写入。

### 2.5 预算与默认上下文引擎

```text
IterationBudget(max_total)
consume(n=1) -> bool
refund(n=1) -> None
snapshot() -> dict[str, int]

DefaultContextEngine(
    config=None, *, model='', provider='', context_length=None, auxiliary_client=None,
    redact_secrets=True, extra_secrets=(),
)
should_compress(prompt_tokens=None, messages=None) -> bool
should_compress_info(prompt_tokens=None, messages=None) -> tuple[bool, str | None]
compress(
    messages, *, current_tokens=None, focus_topic=None, force=False, memory_context='',
    bypass_cooldown=False, todo_injection=None,
) -> list[dict]
prune_tool_results_only(
    messages, current_tokens=None, *, cold_cache=False, turn_start=None,
) -> tuple[list[dict[str, Any]], int]
get_status() -> dict[str, Any]
update_model(model, context_length) -> None
reconfigure(config, *, redact_secrets=None, extra_secrets=None) -> None
clone_for_agent(*, interrupt_token=None, auxiliary_client=None) -> DefaultContextEngine
```

`IterationBudget` 提供 `used`、`remaining`、`exhausted` 和 `usage_ratio` 属性。默认顶层预算每回合重建，宿主传入的预算会复用。子任务受父级剩余预算和自身上限双重约束。只有本回合刚产生工具结果时才可额外请求一次无工具总结。

默认压缩器使用最近一次请求输入量和当前消息估算值中的较大值判断是否压缩。会话级 `system_message` 在保存提示词时写入记录，后续重建可恢复。自定义 `ContextEngine` 需实现 `name`、`should_compress` 和 `compress`，并为子任务与外部消息压缩提供隔离副本。

```text
prepare_messages(
    request_messages, *, conversation_messages=None, budget_tokens=0,
) -> list[dict[str, Any]]
update_from_response(usage) -> None
on_session_start(session_id, **kwargs) -> None
on_turn_complete(messages, usage=None, **kwargs) -> None
on_session_end(session_id, messages) -> None
on_session_reset() -> None
get_tools() -> list[dict[str, Any]]
get_tool_schemas() -> list[dict[str, Any]]
handle_tool_call(name, args, **kwargs) -> str
```

### 2.6 委派与技能蒸馏

`DelegationProvider` 要实现 `name` 属性和 `resolve_route`。`DefaultDelegationProvider` 使用委派配置选择子路由。`DelegationRoute` 和 `DelegationRouteError` 从 `hermes_core.runtime` 导入，`DelegationRunner` 与 `SubagentTaskOutcome` 从 `hermes_core.agent.subagents` 导入。

```text
extra_task_schema_params(config) -> dict[str, dict[str, Any]]
description(config) -> str
resolve_route(task, config) -> DelegationRoute

DelegationRoute(
    provider=None, model=None, reasoning_effort=None, toolsets=None, max_iterations=None,
    timeout_seconds=None, label='', metadata={},
)

DelegationRunner(parent_agent)
__call__(
    tasks, *, ctx=None, parent_agent=None, config=None, delegation_provider=None, interrupt_token=None,
) -> dict[str, Any]

SubagentTaskOutcome(
    task_index, subagent_id, goal, role, depth, status, summary='', error=None, iterations_used=0,
    duration_ms=0.0, parsed_output=None, schema_valid=None, schema_errors=None,
    handed_off_processes=None, usage=None, correction_status=None,
)
```

委派结果包含 `success`、`partial_success` 和 `results`，请求整体被拒绝时另有 `error`。指定 `output_schema` 后还应检查 `schema_valid`。首答格式错误时最多校正一次，预算不足或请求错误会保留原候选并报告失败。若模型正常返回但格式仍不符合要求，任务可为 `completed` 且 `schema_valid=False`。

```text
SkillCurator(
    auxiliary_client, skill_source, config=None, *, review_handler=None, redactor=None,
    hook_registry=None,
)
should_curate(messages, *, force=False) -> tuple[bool, str]
format_trajectory(messages, *, max_chars=None) -> str
curate(messages, *, apply=None, force=False) -> CurationResult
async acurate(messages, *, apply=None, force=False) -> CurationResult
reconfigure(*, config=None, review_handler=_UNSET, redactor=None) -> None

SkillCurationProposal(
    action, name, description='', content='', old_string='', new_string='', tags=(), rationale='',
)

CurationResult(status, proposals=(), applied=(), rejected=(), skipped_reason=None, error=None)
review(proposal) -> bool | Awaitable[bool]
```

`SkillCurator` 需要 `hermes_core.agent.AuxiliaryClient`。直接调用蒸馏器时默认 `force=False`，Agent 的 `curate_skills()` 和 `acurate_skills()` 默认 `force=True`。`CurationResult.status` 可能为 `applied`、`draft`、`skipped` 或 `error`。

## 3. 配置

八个冻结数据类的全部 78 个字段、类型、默认值和可更新时间见[配置参考](./configuration.md)。`ApiMode` 取值为 `chat_completions`、`responses`、`anthropic` 或 `google_genai`。

```text
resolve_auxiliary_provider(task) -> ProviderConfig
resolve_workspace_roots() -> tuple[str, ...]
validate() -> None
```

## 4. 事件

`EventCallback` 的类型是 `Callable[[StreamEvent], Any]`。分发器直接调用回调并忽略返回值，回调应同步、轻量且线程安全。使用异步消费者时可直接遍历 `agent.astream()`。

```text
StreamEvent(
    type: EventType, session_id: str = '', turn_id: str = '', iteration: int = 0,
    timestamp: float = time.time(), data: dict[str, Any] = {}, text: str | None = None,
    tool_name: str | None = None, tool_call_id: str | None = None, usage: dict[str, Any] | None = None,
    error: str | None = None,
)
to_dict() -> dict[str, Any]
```

| 事件类型 | 值 | 消费方式 |
| --- | --- | --- |
| `TURN_START` | `turn_start` | 完成预检并加入用户消息后发出。钩子提前阻断时可能直接收到错误与终态 |
| `ITERATION_START` | `iteration_start` | 本次模型迭代开始。`data` 记录预算和收尾状态 |
| `TEXT_DELTA` | `text_delta` | 正文片段见 `text`，请求标识见 `data["attempt_id"]` |
| `THINKING_DELTA` | `thinking_delta` | 模型提供的推理片段，按请求标识分组 |
| `TOOL_CALL_START` | `tool_call_start` | 即将处理工具，按 `tool_call_id` 关联结束事件 |
| `TOOL_CALL_END` | `tool_call_end` | `data` 含状态和执行耗时，详情见 `error` |
| `TOOL_PROGRESS` | `tool_progress` | 保留的工具进度类型。内置回合循环不保证定时发出 |
| `APPROVAL_REQUIRED` | `approval_required` | 审批通知。实际决定通过 `approval_handler` 返回 |
| `CLARIFY_REQUIRED` | `clarify_required` | 澄清通知。实际回答通过 `clarify_handler` 返回 |
| `COMPRESSION_START` | `compression_start` | 准备压缩，含压缩前的估算和消息数 |
| `COMPRESSION_END` | `compression_end` | 检查 `data["compressed"]` 了解是否实际改变历史 |
| `SUBAGENT_START` | `subagent_start` | 记录子任务 ID、目标、角色和模型 |
| `SUBAGENT_END` | `subagent_end` | 记录子任务状态、耗时和结构化校验结果 |
| `STATUS` | `status` | `data["phase"]` 标识流重置、重试、路由切换或其他进度 |
| `USAGE` | `usage` | 本次模型响应的用量，`data` 含模型与路由索引 |
| `TURN_END` | `turn_end` | 用 `data["completed"]` 判断完成状态，按需读取 `text`、`usage`、`error` 和存储异常 |
| `ERROR` | `error` | 错误通知。提前取消任务时仍需处理 `CancelledError` |

在同一迭代内收到 `STATUS` 且 `data["phase"] == "stream_reset"` 时，清空刚才的临时正文和推理片段，再接收新 `attempt_id` 的增量。流缓冲在 1024 条时对工作线程施加背压，事件循环内的同步突发可能临时超过该水位。提前停止消费时请用 `contextlib.aclosing` 或显式 `await stream.aclose()`。

## 5. 运行时与扩展协议

### 5.1 HookRegistry

`register` 返回注销函数，`on` 用作装饰器。回调按优先级和注册顺序执行。默认 `pre_tool_call` 遇到异常或超时会阻断操作。未配置超时时，异步分发中的同步钩子可能直接占用事件循环线程。

```text
HookRegistry(*, callback_timeout=None, fail_closed_hooks=frozenset({'pre_tool_call'}))
register(hook_name, callback, *, priority=100, owner=None) -> Callable[[], None]
on(hook_name, *, priority=100, owner=None) -> Callable[[Callable[..., Any]], Callable[..., Any]]
unregister(hook_name, callback) -> int
unregister_owner(owner) -> int
clear(hook_name=None) -> None
has_hooks(hook_name) -> bool
list_hooks(hook_name=None) -> list[HookEntry]
clone() -> HookRegistry
fire(hook_name, /, **kwargs) -> list[Any]
emit(hook_name, /, **kwargs) -> list[Any]
emit_event(event) -> list[Any]
async afire(hook_name, /, **kwargs) -> list[Any]
async aemit(hook_name, /, **kwargs) -> list[Any]
```

当前内核使用的钩子为 `on_event`、`on_session_end`、`on_session_start`、`post_auxiliary_call`、`post_llm_call`、`post_tool_call`、`pre_auxiliary_call`、`pre_llm_call`、`pre_tool_call`。`on_event` 接收 `event` 参数。主回合和辅助调用使用各自的前置、后置钩子。

### 5.2 InterruptToken

令牌提供 `reason` 和 `message` 属性。触发后向现有子令牌传播，随后创建的子令牌也会继承当前中断状态。`register_callback` 返回注销函数。

```text
InterruptToken()
is_set() -> bool
is_interrupted() -> bool
is_hard_cancel() -> bool
wait(timeout=None) -> bool
trigger(reason=None, *, message=None, hard_cancel=False) -> None
cancel(reason=None, *, message=None) -> None
clear() -> None
request_yield() -> None
yield_requested() -> bool
consume_yield() -> bool
register_callback(callback) -> Callable[[], None]
create_child() -> InterruptToken
detach_child(child) -> None
```

### 5.3 SecretRedactor

从 `hermes_core.runtime` 导入。写入日志前可针对文本、结构化对象或终端输出选择处理方式。宿主仍需控制日志字段和访问权限。

```text
SecretRedactor(*, enabled=True, extra_secrets=(), extra_patterns=())
redact(
    text, *, force=False, code_file=False, file_read=False, secret_file=False,
    redact_url_credentials=False,
) -> str
redact_terminal(output, command=None, *, force=False) -> str
redact_structured(obj, *, force=False, **kwargs) -> Any
redact_egress(text, *, urls=False) -> str
```

## 6. 会话、记忆与技能

### 6.1 SessionStore

以下是会话接口约定。自定义实现需提供 `create_session`、`get_session`、`save_session`、`append_message`、`update_messages`、`list_sessions`、`delete_session` 和 `search_messages`。基类提供 `create`、`get`、`save` 简写。

```text
create_session(
    session_id=None, *, model=None, system_prompt=None, parent_session_id=None, title=None,
    metadata=None,
) -> SessionRecord
get_session(session_id) -> SessionRecord | None
save_session(record) -> None
add_usage(session_id, usage) -> None
update_prompt(session_id, system_prompt, *, system_message=None) -> None
append_message(session_id, message) -> None
update_messages(session_id, messages) -> None
list_sessions(*, limit=50, offset=0, parent_session_id=None) -> list[SessionRecord]
delete_session(session_id) -> bool
search_messages(query, *, limit=20, session_id=None, roles=None) -> list[SearchHit]
close() -> None
```

`SessionStore.add_usage` 与 `update_prompt` 的默认实现会读写整份记录。共享存储应覆盖它们并使用原子增量或局部更新。返回非空 `message_revision` 的后端须支持 `update_messages(..., expected_revision=...)`，消息追加和整段替换都要更新版本。

### 6.2 会话记录和内置实现

```text
MessageRecord(
    role, content=None, tool_call_id=None, tool_calls=None, tool_name=None, reasoning=None,
    reasoning_details=None, finish_reason=None, token_count=None, timestamp=time.time(), metadata={},
    id=None,
)
to_api_message() -> dict[str, Any]
from_api_message(message) -> MessageRecord

SessionRecord(
    session_id, messages=[], system_prompt=None, model=None, parent_session_id=None, title=None,
    created_at=time.time(), updated_at=time.time(), metadata={}, input_tokens=0, output_tokens=0,
    cache_read_tokens=0, cache_write_tokens=0, reasoning_tokens=0, tool_call_count=0, tenant_id='',
    total_tokens=0, message_revision=None,
)
add_usage(usage) -> None

SearchHit(
    session_id, message_index, role, snippet, score=0.0, timestamp=0.0, session_title=None,
    metadata={},
)
```

```text
InMemorySessionStore()

SQLiteSessionStore(db_path, *, busy_timeout_ms=5000)

ScopedSessionStore(inner, tenant_id)
```

`SQLiteSessionStore` 和 `InMemorySessionStore` 使用下列带租户参数的写入方法。

```text
save_session(record, *, tenant_id=None) -> None
add_usage(session_id, usage, *, tenant_id='') -> None
update_prompt(session_id, system_prompt, *, system_message=None, tenant_id='') -> None
update_messages(session_id, messages, *, tenant_id='', expected_revision=None) -> None
```

`ScopedSessionStore` 的租户在构造时绑定，调用写入方法无需传入租户。

```text
save_session(record) -> None
add_usage(session_id, usage) -> None
update_prompt(session_id, system_prompt, *, system_message=None) -> None
update_messages(session_id, messages, *, expected_revision=None) -> None
```

- `MessageRecord.to_api_message()` 用于模型消息。需要保存时间、用量等存储字段时，向内置后端直接传入记录对象。
- `InMemorySessionStore` 和 `SQLiteSessionStore` 支持原生租户键。`save_session` 省略 `tenant_id` 时使用记录自身的租户。`ScopedSessionStore` 绑定租户，关闭该视图会保留底层存储。
- SQLite 文件连接使用 WAL。`db_path` 和 `fts5_enabled` 可用于检查本机环境。`:memory:` 适合单连接测试。多进程部署时，每个进程单独连接同一本地文件，宿主取得会话及工作区执行权后再构造 Agent。消息版本仅用于检测旧快照覆盖。参见[单机多进程共享 SQLite](./local-sqlite-workers.md)。

### 6.3 MemoryStore 与 SkillSource

```text
MemoryEntry(
    key, content, namespace='memory', created_at=time.time(), updated_at=time.time(), metadata={},
)

InMemoryMemoryStore(initial_entries=None)
read(key, *, namespace='memory') -> MemoryEntry | None
write(key, content, *, namespace='memory', metadata=None) -> MemoryEntry
append(key, content, *, namespace='memory', separator='\n') -> MemoryEntry
delete(key, *, namespace='memory') -> bool
list_entries(*, namespace=None) -> list[MemoryEntry]
search(query, *, namespace=None, limit=20) -> list[MemoryEntry]
render_for_prompt(*, max_chars=6000) -> str
```

```text
SkillDocument(
    name, description, content, category='', tags=(), version='', frontmatter={}, files={},
    source_path=None, metadata={},
)

InMemorySkillSource(skills=None)

DirectorySkillSource(directories, *, writable_dir=None, max_depth=6)
list_skills(*, category=None) -> list[SkillDocument]
get_skill(name) -> SkillDocument | None
get_skill_file(name, rel_path) -> str | None
save_skill(skill) -> None
delete_skill(name) -> bool
remove_skill_file(name, rel_path) -> bool
```

记忆默认存放在实例内。`SkillSource` 至少实现 `list_skills` 和 `get_skill`。`DirectorySkillSource` 按 `directories` 查找技能，用 `writable_dir` 决定可写位置，`remove_skill_file` 是目录实现的方法。更多存储示例见[持久化、记忆与技能](./persistence-skills-curator.md)。

## 7. 模型与路由

### 7.1 LLMClient 与响应

自定义 `LLMClient` 要提供 `provider_name`、`model`、`api_mode` 三个属性及 `complete`。默认 `acomplete` 在模型线程池或事件循环默认线程池调用同步实现，异步客户端可自行覆盖。三个内置适配器默认使用原生异步传输。

```text
complete(
    messages, *, tools=None, tool_choice=None, model=None, max_tokens=None, temperature=None,
    top_p=None, stop=None, reasoning=None, reasoning_effort=None, service_tier=None, stream=True,
    on_text_delta=None, on_thinking_delta=None, on_tool_call_start=None, on_first_delta=None,
    is_interrupted=None, callbacks=None, prompt_cache=True, cache_ttl='5m', static_system_prefix=None,
    session_id=None, extra_headers=None, extra_body=None, timeout=None, stream_stale_timeout=None,
) -> LLMResponse
async acomplete(
    messages, *, tools=None, tool_choice=None, model=None, max_tokens=None, temperature=None,
    top_p=None, stop=None, reasoning=None, reasoning_effort=None, service_tier=None, stream=True,
    on_text_delta=None, on_thinking_delta=None, on_tool_call_start=None, on_first_delta=None,
    is_interrupted=None, callbacks=None, prompt_cache=True, cache_ttl='5m', static_system_prefix=None,
    session_id=None, extra_headers=None, extra_body=None, timeout=None, stream_stale_timeout=None,
) -> LLMResponse
close() -> None
async aclose() -> None
```

```text
LLMResponse(
    content=None, tool_calls=[], finish_reason='stop', reasoning=None, usage=UsageInfo(), model='',
    response_id=None, provider_data={}, raw_response=None,
)
to_assistant_message() -> dict[str, Any]

ToolCall(id, name, arguments='{}', provider_data=None, args_repaired=False)
parse_arguments() -> dict[str, Any]
to_openai_dict() -> dict[str, Any]

UsageInfo(
    prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=0, cache_creation_tokens=0,
    reasoning_tokens=0,
)
from_openai(usage) -> UsageInfo
from_responses(usage) -> UsageInfo
from_anthropic(usage) -> UsageInfo
from_google_genai(usage) -> UsageInfo
to_dict() -> dict[str, int]
```

`LLMResponse.has_tool_calls` 表示存在工具请求。`provider_data` 可携带协议回放信息，相关属性包括 `reasoning_details`、`anthropic_content_blocks`、`google_content_parts`、`codex_reasoning_items` 和 `codex_message_items`。回合循环在派发工具前还会检查结束原因。

`UsageInfo.prompt_tokens` 包含计入输入的缓存读取和写入量。统计输入时避免重复相加。总量优先保留服务端的 `total_tokens`。辅助调用和子任务分别记录用量，不会自动合并到父回合的 `usage`。

### 7.2 工厂和适配器

```text
create_llm_client(
    config, *, api_key_override=None, error_classifier=None, validate=True, **adapter_kwargs,
) -> LLMClient

ClientFactory(*, metadata_registry=None, error_classifier=None, builders=None)
register(api_mode, builder) -> None
create(config, *, api_key_override=None, validate=True, **adapter_kwargs) -> LLMClient
resolve_context_length(config) -> int
resolve_max_output_tokens(config) -> int | None
```

```text
OpenAIClient(
    *, model, api_key=None, base_url=None, api_mode='chat_completions', provider_name='openai',
    default_headers=None, extra_body=None, request_timeout=120.0, stream_stale_timeout=180.0,
    reasoning_effort=None, service_tier=None, prompt_caching=True, max_output_tokens=None,
    temperature=None, ssl_verify=True, ca_bundle=None, client_cert=None, sdk_client=None,
    http_client=None, async_sdk_client=None, async_http_client=None,
)

AnthropicClient(
    *, model, api_key=None, auth_token=None, base_url=None, provider_name='anthropic',
    default_headers=None, default_query=None, extra_body=None, request_timeout=120.0,
    stream_stale_timeout=180.0, reasoning_effort=None, service_tier=None, prompt_caching=True,
    max_output_tokens=None, temperature=None, ssl_verify=True, ca_bundle=None, client_cert=None,
    sdk_client=None, http_client=None, include_1m_beta=False, thinking_tracker=None,
    async_sdk_client=None, async_http_client=None,
)

GoogleGenAIClient(
    *, model, api_key=None, base_url=None, api_version=None, provider_name='google_genai',
    default_headers=None, extra_body=None, request_timeout=120.0, stream_stale_timeout=180.0,
    reasoning_effort=None, prompt_caching=True, max_output_tokens=None, temperature=None,
    ssl_verify=True, ca_bundle=None, client_cert=None, sdk_client=None, http_client=None,
    async_sdk_client=None, async_http_client=None,
)
```

`OpenAIClient` 处理 Chat Completions 和 Responses。`AnthropicClient` 处理 Messages。`GoogleGenAIClient` 处理 Google GenAI。独立使用时可通过 `build_chat_request_kwargs`、`build_responses_request_kwargs`、`build_request_kwargs` 或 `build_request_payload` 检查对应协议的组装结果。具体鉴权与传输要求见[协议适配器](./providers.md)。

三个适配器均提供 `warmup() -> None` 和 `async awarmup() -> None`，按调用方式初始化客户端，不发送模型请求。`LLMClient` 支持 `with` 和 `async with`。异步用完后在所属事件循环中 `await client.aclose()`。注入与释放规则见[异步客户端](./providers.md#async-clients)。

### 7.3 辅助调用、错误分类和模型元数据

`AuxiliaryClient` 从 `hermes_core.agent` 导入。`ErrorClassifier` 和 `ModelMetadataRegistry` 从 `hermes_core.providers` 导入。

```text
AuxiliaryClient(
    config, *, primary_client=None, task_clients=None, client_factory=None, hook_registry=None,
    interrupt_token=None, session_id='', extra_secrets=(), redact_secrets=True,
)
resolve_provider(task) -> ProviderConfig
get_client(task) -> tuple[LLMClient, ProviderConfig]
complete(
    task, messages, *, model=None, max_tokens=None, temperature=None, top_p=None, stop=None,
    timeout=None, extra_headers=None, extra_body=None, is_interrupted=None, metadata=None,
) -> LLMResponse
complete_text(task, messages, **kwargs) -> str
close() -> None

ErrorClassifier(*, custom_classifiers=())
classify(
    error, *, provider='', model='', approx_tokens=0, context_length=200000, num_messages=0,
    base_url='',
) -> ClassifiedError

ModelMetadataRegistry(*, context_lengths=None, max_output_tokens=None, models=None)
register(metadata) -> None
set_context_length(model, context_length) -> None
set_max_output_tokens(model, max_output_tokens) -> None
get_context_length(model, *, provider='', config_context_length=None) -> int
get_max_output_tokens(model, *, default=16384) -> int
get_metadata(model, *, provider='', config_context_length=None) -> ModelMetadata
```

## 8. 审批与澄清

### 8.1 宿主回调及数据类型

处理器可以是实现协议的对象或对应可调用对象。`ApprovalAction` 的取值为 `allow_once`、`allow_session`、`allow_pattern` 和 `deny`。`RiskLevel` 分为 `low`、`medium`、`high` 和 `critical`。

```text
ApprovalRequest(
    tool_name, action, target, reason, risk_level=RiskLevel.HIGH, pattern_key=None, session_id='',
    tool_call_id='', details={},
)

ApprovalDecision(approved, action=ApprovalAction.DENY, reason='', pattern=None)
allow_once(reason='') -> ApprovalDecision
allow_session(reason='') -> ApprovalDecision
allow_pattern(pattern, reason='') -> ApprovalDecision
deny(reason='') -> ApprovalDecision

ClarifyRequest(question, choices=(), default=None, session_id='', tool_call_id='', metadata={})

ClarifyResponse(answer, selected_choice=None, cancelled=False, metadata={})
approve(request: ApprovalRequest) -> ApprovalDecision | Awaitable[ApprovalDecision]
clarify(request: ClarifyRequest) -> ClarifyResponse | Awaitable[ClarifyResponse]
```

### 8.2 ApprovalGate

检查命令、写文件或执行代码时可以调用对应的同步或异步方法。需要人工决定的请求在处理器缺失、超时或抛错时拒绝。配置了 `handler_timeout` 时，超时的同步回调即使随后返回同意也不会被采用。

```text
ApprovalGate(
    config=None, *, handler=None, smart_evaluator=None, event_callback=None,
    extra_secrets_to_redact=(), redactor=None, enforce_hardline=True, denial_breaker_threshold=3,
    smart_deny_allows_override=False, home_dirs=(), handler_timeout=None,
)
check_command(
    command, *, env=None, session_id='', tool_name='terminal', tool_call_id='', is_sandboxed=False,
    include_remote_writes=False, sudo_password_configured=False,
) -> GateResult
async acheck_command(
    command, *, env=None, session_id='', tool_name='terminal', tool_call_id='', is_sandboxed=False,
    include_remote_writes=False, sudo_password_configured=False,
) -> GateResult
check_write(
    path, *, content=None, cwd=None, session_id='', tool_name='write_file', tool_call_id='',
    verb='Write', scan_content=False, check_symlink_entry=False,
) -> GateResult
async acheck_write(
    path, *, content=None, cwd=None, session_id='', tool_name='write_file', tool_call_id='',
    verb='Write', scan_content=False, check_symlink_entry=False,
) -> GateResult
check_execute_code(
    code, *, session_id='', tool_name='execute_code', tool_call_id='', is_sandboxed=False,
    one_shot=True,
) -> GateResult
async acheck_execute_code(
    code, *, session_id='', tool_name='execute_code', tool_call_id='', is_sandboxed=False,
    one_shot=True,
) -> GateResult
request_approval(
    tool_name, action, target, reason, *, risk_level=RiskLevel.HIGH, pattern_key=None, session_id='',
    tool_call_id='', details=None, one_shot=False,
) -> GateResult
async arequest_approval(
    tool_name, action, target, reason, *, risk_level=RiskLevel.HIGH, pattern_key=None, session_id='',
    tool_call_id='', details=None, one_shot=False,
) -> GateResult
reconfigure(
    *, config=None, workspace_roots=None, handler=_UNSET, smart_evaluator=_UNSET, redactor=None,
    event_callback=_UNSET, clear_session_grants=False,
) -> ApprovalConfig
```

```text
allow_session(pattern_key, *, session_id='') -> None
allow_pattern(pattern, *, session_id='') -> None
allow_write_pattern(pattern, *, session_id='') -> None
deny_pattern(pattern, *, session_id='') -> None
is_session_allowed(pattern_key, *, session_id='') -> bool
enable_yolo(*, session_id='') -> None
disable_yolo(*, session_id='') -> None
is_yolo_enabled(*, session_id='') -> bool
clear_session(session_id='') -> None
reset() -> None
clone() -> ApprovalGate
```

### 8.3 ClarifyGate 与 SmartApprovalEvaluator

```text
ClarifyGate(handler=None, *, event_callback=None, handler_timeout=None)
reconfigure(*, handler=_UNSET, event_callback=_UNSET) -> None
ask(
    question, *, choices=(), default=None, session_id='', tool_call_id='', metadata=None,
) -> ClarifyResult
async aask(
    question, *, choices=(), default=None, session_id='', tool_call_id='', metadata=None,
) -> ClarifyResult
ask_batch(questions, *, session_id='', tool_call_id='') -> dict[str, Any]
async aask_batch(questions, *, session_id='', tool_call_id='') -> dict[str, Any]

SmartApprovalEvaluator(llm, *, operator_policy='', timeout=30.0, max_tokens=16)
evaluate(target, description, *, action='execute_command') -> SmartVerdict
async aevaluate(target, description, *, action='execute_command') -> SmartVerdict
```

`ClarifyGate.clarify` 和 `aclarify` 分别是 `ask` 和 `aask` 的别名。下列结果类型与独立检测函数从 `hermes_core.approval` 导入。

```text
GateResult(
    approved, action, reason='', message=None, risk_level=RiskLevel.LOW, pattern_key=None,
    pattern_keys=(), source='safe', hardline=False, smart_approved=False, smart_denied=False,
    pre_approved=(), analysis=None, write_check=None,
)

ClarifyResult(answered, outcome, response=None, message=None)

SmartVerdict(outcome, raw_response='', reason='', latency_seconds=0.0, error=None)
classify_file_read(path, *, cwd=None, home_dirs=(), workspace_roots=(), config=None) -> str | None
classify_file_write(
    path, *, workspace_roots=(), config=None, cwd=None, home_dirs=(), content=None, scan_content=False,
    verb='Write', check_symlink_entry=False,
) -> WriteCheckResult
analyze_command(
    command, *, env=None, home_dirs=(), include_remote_writes=False, sudo_password_configured=False,
) -> CommandAnalysis
scan_for_threats(content, scope='context') -> list[str]
```

## 9. 终端与后台进程

### 9.1 两个 TerminalBackend

顶层 `hermes_core.TerminalBackend` 是 `runtime.protocols` 的结构化协议，要求 `name` 属性和以下方法。

```text
execute(
    command, *, cwd=None, timeout=None, env=None, interrupt_token=None, max_output_chars=None,
) -> CommandResult
start_background(command, *, cwd=None, env=None) -> Any
cleanup() -> None

CommandResult(
    stdout='', stderr='', output='', exit_code=0, timed_out=False, interrupted=False, truncated=False,
    duration_ms=0.0, cwd=None,
)
```

实现新终端可继承 `hermes_core.terminal_backends.TerminalBackend`。它是带公共执行流程的抽象基类。下面列出基类接口、内置本地实现和工厂。

```text
TerminalBackend(
    *, cwd, timeout=120.0, max_output_chars=50000, env=None, persist_env=True, process_registry=None,
)
execute(
    command, *, cwd=None, timeout=None, env=None, interrupt_token=None, max_output_chars=None,
    stdin_data=None, bounded_capture=True, allow_cwd_fallback=False, rewrite_compound_background=True,
    on_activity=None,
) -> CommandResult
start_background(
    command, *, cwd=None, env=None, use_pty=False, owner_task_id='', session_key='',
    persist_on_release=False,
) -> BackgroundProcessHandle
clone_for_subagent(task_id) -> TerminalBackend
get_temp_dir() -> str
cleanup() -> None

LocalTerminalBackend(
    config=None, *, cwd=None, timeout=None, max_output_chars=None, env=None, persist_env=True,
    daemon_term_grace_seconds=None, allow_host_home=None, task_id=None, process_registry=None,
)
build_run_env(extra_env=None, *, pty=False) -> dict[str, str]

TerminalBackendFactory(*, custom_backends=None)
register(name, builder, *, overwrite=False) -> None
unregister(name) -> bool
has(name) -> bool
list_backends() -> tuple[str, ...]
clone() -> TerminalBackendFactory
create(config, process_registry=None, *, cwd=None, task_id=None, **kwargs) -> TerminalBackend
create_terminal_backend(
    config, process_registry=None, *, cwd=None, task_id=None, factory=None, custom_backends=None,
    **kwargs,
) -> TerminalBackend
```

SDK 内置 `local` 后端。使用自定义工厂时先用该工厂创建后端，再传给 `AIAgent(terminal_backend=...)`，由宿主负责清理。更换终端后端不会自动重定向本地文件工具。宿主还需检查工具的实际工作目录与执行位置。

### 9.2 ProcessRegistry

进程会话 ID 与对话 ID 分开管理。共享进程表时，查询和控制操作应传入 `caller_task_id`，需要跨任务访问时再指定经宿主授权的 `allowed_owner_ids`。

```text
ProcessRegistry(
    *, daemon_term_grace_seconds=5.0, max_output_chars=200000, max_processes=64,
    default_wait_timeout=180.0, finished_ttl_seconds=1800, on_output=None, redactor=None,
)
spawn_local(
    command, *, cwd=None, task_id='', session_key='', env_vars=None, use_pty=False, owner_task_id='',
    persist_on_release=False, allow_host_home=False,
) -> ProcessSession
adopt_local(
    proc, *, command, cwd=None, task_id='', session_key='', owner_task_id='', output_so_far='',
) -> ProcessSession
spawn_via_env(
    env, command, *, cwd=None, task_id='', session_key='', timeout=10.0, owner_task_id='',
    env_vars=None, persist_on_release=False, allow_cwd_fallback=False,
) -> ProcessSession
get(session_id, *, caller_task_id=None, allowed_owner_ids=None) -> ProcessSession | None
poll(session_id, *, caller_task_id=None, allowed_owner_ids=None) -> dict[str, Any]
read_log(
    session_id, *, offset=None, limit=200, caller_task_id=None, allowed_owner_ids=None,
) -> dict[str, Any]
wait(
    session_id, *, timeout=None, interrupt_token=None, caller_task_id=None, allowed_owner_ids=None,
) -> dict[str, Any]
write_stdin(session_id, data, *, caller_task_id=None, allowed_owner_ids=None) -> dict[str, Any]
submit_stdin(session_id, data='', *, caller_task_id=None, allowed_owner_ids=None) -> dict[str, Any]
close_stdin(session_id, *, caller_task_id=None, allowed_owner_ids=None) -> dict[str, Any]
kill_process(
    session_id, *, source='process.kill', caller_task_id=None, allowed_owner_ids=None,
) -> dict[str, Any]
transfer_ownership(
    session_id, *, from_owner, to_owner, to_task_id='', to_session_key='', note='',
) -> ProcessSession | None
list_sessions(
    *, task_id=None, session_key=None, caller_task_id=None, allowed_owner_ids=None,
) -> list[dict[str, Any]]
count_running() -> int
running_owned_by(owner_task_id) -> list[ProcessSession]
kill_all(task_id=None, *, exclude_ids=frozenset(), source='kill_all') -> int
cleanup(task_id=None, *, include_persisted=True) -> int
```

`handoff` 是 `transfer_ownership` 的别名。子任务的进程可在清理前移交给父任务。`cleanup()` 默认包含标记为保留的进程。详见[子任务与终端](./subagents-and-terminals.md)。

## 10. 工具与 MCP

### 10.1 ToolRegistry

注册工具时传入名称、所属工具集、JSON Schema 和处理器，返回 `ToolEntry`。工具定义变更后，已运行的 Agent 可通过 `refresh_tools()` 重新解析。

```text
register_builtin_tools(registry, *, include_toolsets=None, exclude_toolsets=None) -> list[str]

ToolRegistry()
register(
    name, toolset, schema, handler, *, check_fn=None, is_async=None, description='', emoji='',
    max_result_size_chars=None, dynamic_schema_overrides=None, override=False, execution_timeout=None,
    compat_args=(), self_checked_args=(), deadline_floor=None, search_hint='', is_builtin=False,
    deferrable=None,
) -> ToolEntry
unregister(name) -> bool
register_toolset(name, description='', tools=(), includes=()) -> ToolsetSpec
register_toolset_alias(alias, toolset) -> None
unregister_toolset(name) -> None
registration_transaction()
clone() -> ToolRegistry
get(name) -> Optional[ToolEntry]
list_tools(*, toolset=None) -> list[ToolEntry]
list_tool_names(*, toolset=None) -> list[str]
get_tool_names_for_toolset(toolset) -> list[str]
get_registered_toolset_names() -> list[str]
get_custom_toolset(name) -> Optional[ToolsetSpec]
get_custom_toolsets() -> dict[str, ToolsetSpec]
get_toolset_aliases() -> dict[str, str]
get_toolset_for_tool(name) -> Optional[str]
get_tool_to_toolset_map() -> dict[str, str]
get_schema(name) -> Optional[dict[str, Any]]
get_max_result_size(name, default) -> int | float
get_deadline_floor(name, args) -> Optional[float]
definition_for(name, *, ctx=None) -> Optional[dict[str, Any]]
get_definitions(tool_names=None, *, ctx=None) -> list[dict[str, Any]]
normalize_handler_result(name, result, *, max_error_chars=2048) -> str | dict[str, Any]
is_builtin(entry) -> bool
```

`generation` 反映注册表版本。`deregister`、`get_entry`、`get_all_tool_names` 分别是 `unregister`、`get`、`list_tool_names` 的别名。`registration_transaction()` 用作上下文管理器，异常时撤销本组注册变更。克隆注册表使用独立的工具条目，同一家族共享文件编辑锁。

### 10.2 ToolEntry、ToolExecutionContext 与 ToolExecutor

```text
ToolEntry(
    name, toolset, schema, handler, check_fn=None, is_async=False, description='', emoji='',
    max_result_size_chars=None, dynamic_schema_overrides=None, execution_timeout=None,
    compat_args=frozenset(), self_checked_args=frozenset(), deadline_floor=None, search_hint='',
    is_builtin=False, deferrable=None,
)
clone() -> ToolEntry

ToolExecutionContext(
    session_id='', turn_id='', tool_call_id='', task_id='', workspace_dir=None, terminal_backend=None,
    process_registry=None, approval_gate=None, approval_handler=None, clarify_gate=None,
    clarify_handler=None, session_store=None, memory_store=None, skill_source=None, hook_registry=None,
    interrupt_token=None, delegation_runner=None, delegation_provider=None, delegation_config=None,
    todo_store=None, redactor=None, registry=None, enabled_tools=None, enabled_toolsets=None,
    disabled_toolsets=None, redact_secrets=True, extra_secrets=(), agent_config=None,
    parent_agent=None, metadata={}, file_state={},
)
with_call(*, tool_call_id=None, turn_id=None, task_id=None, enabled_tools=None) -> ToolExecutionContext
```

```text
ToolExecutor(registry, *, tool_search_config=None, max_error_chars=2048)
execute(tool_name, arguments=None, ctx=None, *, catalog=None, search_ledger=None) -> str
execute_detailed(
    tool_name, arguments=None, ctx=None, *, catalog=None, search_ledger=None,
) -> ToolExecutionResult
async aexecute(tool_name, arguments=None, ctx=None, *, catalog=None, search_ledger=None) -> str
async aexecute_detailed(
    tool_name, arguments=None, ctx=None, *, catalog=None, search_ledger=None,
) -> ToolExecutionResult

ToolExecutionResult(tool_name, output, status, duration_ms, error=None, blocked=False)
tool_error(message, **extra) -> str
tool_result(data=None, **kwargs) -> str
```

`dispatch` 是 `execute` 的别名。需要耗时、错误或阻断状态时调用详细接口。`execution_timeout` 控制处理器等待时间，超时后发出协作取消信号。同步代码可能继续运行，调用方应核对外部副作用。`max_result_size_chars` 控制工具结果长度，过长文本会截断，过大的 JSON 对象或数组会返回受限的错误结果。

### 10.3 定义组装与搜索

下列函数和 `ToolSearchConfig` 从 `hermes_core.tools` 导入。延迟检索支持英文词干与汉字单字、相邻双字匹配。

```text
resolve_tool_definitions(
    registry, *, ctx=None, enabled_toolsets=None, disabled_toolsets=None, enabled_tools=None,
    disabled_tools=None, defer_tool_search=False, tool_search_config=None, context_length=None,
    sanitize=True, skip_tool_search_assembly=False, extra_rewriters=None,
) -> list[dict[str, Any]]
resolve_tool_definitions_with_metadata(
    registry, *, ctx=None, enabled_toolsets=None, disabled_toolsets=None, enabled_tools=None,
    disabled_tools=None, defer_tool_search=False, tool_search_config=None, context_length=None,
    sanitize=True, skip_tool_search_assembly=False, extra_rewriters=None,
) -> ResolvedToolSurface
sanitize_tool_schemas(tools) -> list[dict[str, Any]]
unrename_tool_args(params_schema, args, root_schema=None) -> Any
apply_dynamic_schemas(tool_defs, *, extra_rewriters=None) -> list[dict[str, Any]]

ToolSearchConfig(
    enabled='off', threshold_pct=5.0, search_default_limit=5, max_search_limit=25, listing='auto',
    listing_max_tokens=4000, defer_tools=frozenset(),
)
assemble_tool_defs(tool_defs, *, registry=None, context_length=None, config=None) -> AssemblyResult
build_catalog(tool_defs, *, registry=None) -> list[CatalogEntry]
resolve_search(catalog, query, limit, *, loaded=None, services=None, stats=None) -> Resolution
dispatch_tool_search(args, *, current_tool_defs, registry=None, config=None, ledger=None) -> str
dispatch_tool_describe(args, *, current_tool_defs, registry=None, config=None) -> str
resolve_underlying_call(
    args, *, current_tool_defs, registry=None, config=None,
) -> tuple[list[dict[str, Any]], Optional[str]]
```

### 10.4 MCPClientManager

同步入口使用私有事件循环线程，异步入口在调用方的事件循环建立连接。连接与退出由同一长期任务管理。在所属事件循环内使用 `await aclose_all()`，避免同步等待当前循环。

```text
MCPClientManager(servers=(), registry=None, *, client_factory=None)
bind_registry(registry) -> None
add_server(config) -> None
remove_server(name) -> None
async aremove_server(name) -> None
list_servers() -> list[str]
get_client(name) -> Optional[MCPServerClient]
status() -> dict[str, MCPServerState]
list_registered_tools(server_name=None) -> list[str]
async aconnect_server(name) -> list[MCPToolInfo]
async aconnect_all(*, raise_on_error=False) -> dict[str, list[MCPToolInfo]]
async adisconnect_server(name) -> None
async aclose_all() -> None
async acall_tool(server_name, original_tool_name, arguments, *, timeout=None) -> str
connect_server(name) -> list[MCPToolInfo]
connect_all(*, raise_on_error=False) -> dict[str, list[MCPToolInfo]]
disconnect_server(name) -> None
close_all() -> None
```

`connect_all` 和 `aconnect_all` 默认记录单个服务的连接错误并为该服务返回空列表。需要显式失败时传 `raise_on_error=True`。同名配置发生变化会创建尚未连接的新客户端。`remove_server` 移除工具并安排清理，`aremove_server` 等待清理完成。动态调整后还应刷新 Agent 的工具列表。详见[工具与 MCP](./tools-and-mcp.md)。

[返回文档首页](./index.md) · [快速入门](./quickstart.md) · [配置与热更新](./configuration.md) · [会话存储](./persistence-skills-curator.md)
