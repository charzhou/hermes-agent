# 配置与运行时热更新

`AgentConfig` 组合模型、工作区、审批、工具和会话选项。宿主负责加载凭据和业务配置，通过构造参数传给 SDK。内核不读取 `.env`、`config.yaml` 或 `~/.hermes`，本地终端保留必要的 `PATH` 查询。

[快速入门](./quickstart.md) · [接口参考](./api-reference.md) · [运行架构](./architecture.md) · [SQLite 多进程调度](./local-sqlite-workers.md)

## 1. 配置的生命周期

| 时机 | 适合设置的内容 |
| --- | --- |
| 创建 `AgentConfig` | 选择主路由、备用路由、辅助模型、工作区、工具集合及各项策略 |
| 构造 `AIAgent` | 注入存储、客户端、终端和处理器。构造过程会创建或恢复会话 |
| 回合之间 | 用 `reconfigure()` 或 `await areconfigure()` 调整支持热更新的参数 |
| 提示词刷新 | 压缩成功、开启新会话或显式指定 `refresh_prompt=True` 后应用提示词和工具筛选变更 |
| 进程或会话交接 | 宿主先取得执行权，再从共享存储构造实例。正在运行的其他实例不会自动刷新历史 |

配置数据类使用 `frozen=True`。序列字段通常归一化为元组，字典字段只做浅拷贝。更新时请构造新配置或使用 `dataclasses.replace`，避免原地修改嵌套对象。

`ProviderConfig.api_key`、`ProviderConfig.default_headers`、`TerminalConfig.env`、`MCPServerConfig.env`、`MCPServerConfig.headers` 和 `AgentConfig.extra_secrets_to_redact` 均设有 `repr=False`。直接序列化配置时仍会包含这些值，日志与追踪应只输出需要的字段。

## 2. 八个配置类与 78 个字段

下表列出类型标注、默认值及生效时机。空容器和嵌套配置均按实例创建。类型标注中的别名可以从 `hermes_core.config` 导入。

### 2.1 `AgentConfig`（20 个字段）

只有 `provider` 必填。标为“刷新时”的字段可以调用热更新，已有缓存按第 5 节的规则生效。

| 字段 | 类型 | 默认值 | 用途与限制 | 热更新 |
| --- | --- | --- | --- | --- |
| `provider` | `ProviderConfig` | 必填 | 主模型路由，必须为 `ProviderConfig` | 支持 |
| `fallback_providers` | `tuple[ProviderConfig, ...]` | `()` | 可切换错误发生后的有序备用路由。同一回合沿用成功路由，下一回合从主路由开始 | 支持 |
| `auxiliary_providers` | `dict[str, ProviderConfig]` | `{}` | 按任务分配摘要、审批和技能蒸馏模型。解析顺序见第 3 节 | 支持 |
| `workspace_dir` | `str \| None` | `None` | 本地终端初始目录、项目指令发现位置和文件工具工作区根目录 | 仅构造时 |
| `max_iterations` | `int` | `90` | 正整数。限制常规模型迭代。刚获得工具结果时可另行请求一次无工具总结 | 支持 |
| `system_prompt` | `str \| None` | `None` | 替换默认身份文本。工具指导、项目规则和环境快照仍可追加 | 刷新时 |
| `system_prompt_append` | `str \| None` | `None` | 添加到会话提示词快照的定制内容 | 刷新时 |
| `enabled_toolsets` | `tuple[str, ...] \| None` | `None` | 允许的工具集。`None` 从已注册工具出发，随后按禁用项和可用性筛选 | 刷新时 |
| `disabled_toolsets` | `tuple[str, ...]` | `()` | 排除指定工具集，例如 `('clarify',)` | 刷新时 |
| `defer_tool_search` | `bool` | `False` | 启用延迟发现。BM25 检索支持英文词干、汉字单字和相邻双字 | 刷新时 |
| `compression` | `CompressionConfig` | `CompressionConfig()` | 上下文压缩策略 | 支持 |
| `terminal` | `TerminalConfig` | `TerminalConfig()` | 本地或自定义终端执行配置 | 仅构造时 |
| `approval` | `ApprovalConfig` | `ApprovalConfig()` | 命令、文件和代码审批策略 | 支持 |
| `delegation` | `DelegationConfig` | `DelegationConfig()` | 子任务的路由、深度和预算 | 支持 |
| `skill_curator` | `SkillCuratorConfig` | `SkillCuratorConfig()` | 技能蒸馏与提案写入策略 | 支持 |
| `mcp_servers` | `tuple[MCPServerConfig, ...]` | `()` | MCP 服务清单。进入上下文或调用 `connect_mcp()`、`aconnect_mcp()` 时连接 | 仅构造时 |
| `session_id` | `str \| None` | `None` | 已存在的 ID 用于恢复。省略时生成 `sess_` 加 16 位十六进制字符 | 仅构造时 |
| `metadata` | `dict[str, Any]` | `{}` | 传给会话存储和运行上下文的业务元数据。存储层保留 `_hermes_system_message` | 仅构造时 |
| `redact_secrets` | `bool` | `True` | 启用工具输出、部分事件字段和摘要轨迹的凭据脱敏。宿主仍应控制原始消息的访问权限 | 支持 |
| `extra_secrets_to_redact` | `tuple[str, ...]` | `()` | 额外需要匹配的敏感字符串 | 支持 |

`reset_session()` 可在实例内切换会话。切换后以 `agent.session_id` 为准。若要更换租户存储、工作区或终端后端，请构造新实例。

### 2.2 `ProviderConfig`（17 个字段）

通过 `reconfigure(provider=...)` 替换主路由。备用列表和辅助映射分别用 `fallback_providers` 与 `auxiliary_providers` 整体替换。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `api_mode` | `ApiMode` | `ApiMode.CHAT_COMPLETIONS` | 接受 `ApiMode` 或对应字符串。合法取值为 `chat_completions`、`responses`、`anthropic`、`google_genai` |
| `model` | `str` | `''` | 模型标识。`validate()` 和默认工厂要求非空白字符串 |
| `base_url` | `str \| None` | `None` | 使用兼容网关时指定协议端点。留空使用适配器默认地址 |
| `api_key` | `str \| None` | `None` | 由宿主注入。网关只用自定义请求头鉴权时可传 `None` 并配置 `default_headers` |
| `api_version` | `str \| None` | `None` | 内置工厂将其传给 Google GenAI 适配器。空白字符串转为 `None` |
| `default_headers` | `dict[str, str]` | `{}` | 附加请求头，例如网关或租户标识 |
| `extra_body` | `dict[str, Any]` | `{}` | 协议专用的额外 JSON 参数。最终有效字段受具体适配器约束 |
| `request_timeout` | `float` | `120.0` | 正数，单次模型请求超时秒数 |
| `stream_stale_timeout` | `float` | `180.0` | 正数，流式输出静默超时秒数。部分推理模型会提高实际下限 |
| `max_retries` | `int` | `3` | 非负整数。每条路由对可重试错误的重试次数。上下文溢出恢复另计 |
| `reasoning_effort` | `str \| None` | `None` | 请求的推理强度。各协议的映射和可用值见模型适配器文档 |
| `prompt_caching` | `bool` | `True` | 允许适配器应用提示词缓存优化。命中情况取决于服务端 |
| `context_length` | `int \| None` | `None` | 正整数。覆盖模型元数据中的窗口估算，供上下文管理器使用 |
| `max_output_tokens` | `int \| None` | `None` | 正整数。单次补全的输出上限 |
| `temperature` | `float \| None` | `None` | 采样温度。部分思考模式会覆盖或移除该字段 |
| `ssl_verify` | `bool \| str` | `True` | 默认验证证书。可传自定义 CA 文件路径，空白字符串归一化为 `True`。`False` 会关闭验证 |
| `client_cert` | `str \| tuple[str, str] \| None` | `None` | 客户端证书。传合并 PEM 路径或 `(cert_path, key_path)` |

四种协议及其模型参数差异见[模型与网关](./providers.md)。`max_retries`、`request_timeout` 和 `stream_stale_timeout` 作用于模型调用。一个回合可能包含多次推理、工具操作和审批，宿主可在外层另设总时限。

### 2.3 `CompressionConfig`（4 个字段）

用 `reconfigure(compression=...)` 替换。默认引擎比较最近一次请求的输入量与当前历史估算值，取较大者判断是否达到阈值。整轮累计量另用于统计。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `enabled` | `bool` | `True` | 是否在达到阈值时自动压缩。手动压缩和模型溢出时的强制恢复仍可执行 |
| `threshold_ratio` | `float` | `0.75` | 取值 `(0, 1]`。自动压缩的窗口占比阈值 |
| `target_ratio` | `float` | `0.5` | 取值 `(0, 1]`。用于估算保留内容的目标占比，实际结果受消息长度与工具配对影响 |
| `summary_max_tokens` | `int` | `4096` | 正整数，辅助模型生成摘要的输出上限 |

### 2.4 `TerminalConfig`（8 个字段）

构造 Agent 时配置。SDK 内置 `local` 后端。自定义后端可用 `TerminalBackendFactory` 创建，再以 `terminal_backend=...` 注入。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `backend` | `str` | `'local'` | 非空名称，自动去除首尾空白 |
| `env` | `dict[str, str]` | `{}` | 本地前台和后台命令的基础环境。单次调用的同名变量优先 |
| `timeout_seconds` | `float` | `120.0` | 正数，前台命令默认超时秒数 |
| `max_output_chars` | `int` | `50000` | 正整数。输出过长时保留首尾片段 |
| `daemon_term_grace_seconds` | `float` | `5.0` | 非负数。清理后台进程树时的退出宽限秒数 |
| `allow_host_home` | `bool` | `False` | 控制宿主 HOME 的使用。默认限制本地命令访问宿主主目录配置 |
| `allow_host_code_execution` | `bool` | `False` | 非本地后端是否允许 `execute_code` 在宿主 Python 中执行 |
| `backend_options` | `dict[str, Any]` | `{}` | 传给自定义后端构建器的配置，具体解释由构建器决定 |

本地命令以宿主进程权限运行。工作区路径检查只覆盖对应文件工具，配置 `workspace_dir` 或替换终端后端都无法自动隔离任意代码。见[终端与进程控制](./subagents-and-terminals.md)。

### 2.5 `ApprovalConfig`（6 个字段）

用 `reconfigure(approval=...)` 替换。需要审批的操作未配置处理器，或处理器抛错、超时，都会被拒绝。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `mode` | `ApprovalMode` | `'ask'` | 允许 `ask`、`deny`、`smart`、`auto`。内置硬拒绝检查独立执行 |
| `allow_patterns` | `tuple[str, ...]` | `()` | 命令允许规则，文件写入有独立配置 |
| `write_allow_patterns` | `tuple[str, ...]` | `()` | 文件写入的路径或 Glob 规则 |
| `deny_patterns` | `tuple[str, ...]` | `()` | 显式拒绝规则 |
| `check_file_writes` | `bool` | `True` | 是否检查常规文件写入。敏感路径等硬拒绝规则仍可生效 |
| `workspace_roots` | `tuple[str, ...]` | `()` | 工作区额外根目录，与 `AgentConfig.workspace_dir` 合并 |

`smart` 使用 `smart_approval` 辅助路由。具体判断顺序与授权作用域见[审批与脱敏](./security-and-approval.md)。

### 2.6 `DelegationConfig`（8 个字段）

用 `reconfigure(delegation=...)` 替换。子任务同时消耗自己的迭代预算和父级剩余预算。子任务的上下文窗口按实际路由设置。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `enabled` | `bool` | `True` | 允许派发子任务 |
| `max_concurrent_children` | `int` | `3` | 至少 1。单批任务超过上限会被拒绝 |
| `max_spawn_depth` | `int` | `2` | 非负整数。0 禁止派生，1 只允许第一层 |
| `child_timeout_seconds` | `float` | `300.0` | 正数。达到时限时触发子任务中断令牌 |
| `child_max_iterations` | `int` | `50` | 至少 1。子任务常规迭代上限，结构化输出校正也要占用预算 |
| `orchestrator_enabled` | `bool` | `False` | 允许符合深度条件的 `orchestrator` 子任务继续派发 |
| `inherit_mcp_toolsets` | `bool` | `False` | 允许子任务使用父级已启用的 MCP 工具 |
| `child_provider` | `ProviderConfig \| None` | `None` | 默认子路由。未指定时继承父级主路由，自定义委派提供者可另行选择 |

子任务的工具来自父级允许集合。变更委派相关工具说明或可见性时可同时传入 `refresh_prompt=True`。

### 2.7 `SkillCuratorConfig`（5 个字段）

用 `reconfigure(skill_curator=...)` 替换。自动蒸馏要求可用的技能库、至少 4 条非系统消息以及足够的工具调用，且只在符合条件的顶层会话结束时尝试。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `enabled` | `bool` | `False` | 开启自动蒸馏。`curate_skills(force=True)` 可手动跳过开关和数量门槛 |
| `auto_on_session_end` | `bool` | `True` | 允许重置或空闲关闭会话时尝试蒸馏。实例内通过轨迹指纹减少重复执行 |
| `auto_apply` | `bool` | `True` | 默认尝试写入已通过检查的提案。有审核处理器时仍要获准。设置为 `False` 时只返回草稿 |
| `min_tool_calls` | `int` | `3` | 非负整数，自动蒸馏所需的最少助手工具调用数 |
| `max_skills_per_session` | `int` | `3` | 至少 1，限制单次蒸馏采纳的提案数量 |

显式调用 `agent.curate_skills(apply=False)` 可读取草稿。希望宿主自行接管审核与发布时，建议同时关闭自动触发。

### 2.8 `MCPServerConfig`（10 个字段）

通过 `AgentConfig.mcp_servers` 声明服务。动态管理可用 `agent.mcp_manager`，连接或移除服务后注意刷新工具列表。

| 字段 | 类型 | 默认值 | 用途与限制 |
| --- | --- | --- | --- |
| `name` | `str` | 必填 | 非空白服务名，参与工具命名和工具集分组 |
| `transport` | `MCPTransport` | `'stdio'` | 允许 `stdio`、`streamable_http` 或 `sse` |
| `command` | `str \| None` | `None` | `stdio` 必填。要启动的可执行程序 |
| `args` | `tuple[str, ...]` | `()` | `stdio` 命令参数 |
| `env` | `dict[str, str]` | `{}` | 显式传入的子进程环境 |
| `url` | `str \| None` | `None` | HTTP 或 SSE 传输必填的服务地址 |
| `headers` | `dict[str, str]` | `{}` | HTTP 或 SSE 请求头 |
| `timeout_seconds` | `float` | `30.0` | 正数。连接、初始化和首次工具发现共用的时限。刷新工具或调用时另计时 |
| `allowed_tools` | `tuple[str, ...] \| None` | `None` | 允许的工具名。`None` 表示不通过此列表限制 |
| `blocked_tools` | `tuple[str, ...]` | `()` | 从可用集合中排除的工具 |

## 3. 辅助路由和工作区解析

`resolve_auxiliary_provider(task)` 先匹配任务名，再找别名，再找 `default`，最后使用主路由。`smart_approval` 与 `approval` 互为别名，`curator` 与 `skill_curator` 互为别名。

`resolve_workspace_roots()` 先加入 `workspace_dir`，再按声明顺序追加 `approval.workspace_roots` 内的非空路径并去除重复字符串。两者均为空时返回空元组，文件工具不限制工作区根目录。

```python
from hermes_core import AgentConfig, ApprovalConfig, ProviderConfig

primary = ProviderConfig(model="primary")
summary = ProviderConfig(model="summary")
judge = ProviderConfig(model="judge")
config = AgentConfig(
    provider=primary,
    auxiliary_providers={"default": summary, "approval": judge},
    workspace_dir="/workspace",
    approval=ApprovalConfig(workspace_roots=("/workspace", "/shared")),
)

assert config.resolve_auxiliary_provider("smart_approval") is judge
assert config.resolve_auxiliary_provider("compression") is summary
assert config.resolve_workspace_roots() == ("/workspace", "/shared")
```

## 4. 构造函数与资源所有权

`config` 可按位置或名称传入，其他公开参数只能按名称传入。宿主显式注入的模型客户端、会话存储、进程表和终端后端由宿主管理。

| 参数 | 类型 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `config` | `AgentConfig` | 必填 | 冻结配置对象 |
| `tool_registry` | `ToolRegistry \| None` | `None` | 默认每实例创建并注册内置工具。显式传入空表可只注册宿主需要的工具 |
| `hook_registry` | `HookRegistry \| None` | `None` | 默认每实例创建空钩子表 |
| `session_store` | `SessionStore \| None` | `None` | 默认 `InMemorySessionStore`。传入持久化实现后可按会话 ID 恢复 |
| `memory_store` | `MemoryStore \| None` | `None` | 顶层默认 `InMemoryMemoryStore`。委派任务不注入父级长期记忆 |
| `skill_source` | `SkillSource \| None` | `None` | 顶层默认 `InMemorySkillSource`，委派任务共享父级技能库 |
| `context_engine` | `ContextEngine \| None` | `None` | 默认 `DefaultContextEngine`，支持自定义上下文管理与压缩 |
| `delegation_provider` | `DelegationProvider \| None` | `None` | 默认 `DefaultDelegationProvider`，可覆盖子任务模型和路由 |
| `approval_handler` | `ApprovalHandler \| ApprovalCallable \| None` | `None` | 审批处理器，支持同步或异步调用 |
| `clarify_handler` | `ClarifyHandler \| ClarifyCallable \| None` | `None` | 澄清问答处理器。缺失时默认不启用内置澄清工具 |
| `curator_review_handler` | `CuratorReviewHandler \| CuratorReviewCallable \| None` | `None` | 技能写入前审核。未提供时不增加人工审核步骤 |
| `terminal_backend` | `TerminalBackend \| None` | `None` | 未传时按需通过内置工厂创建 |
| `process_registry` | `ProcessRegistry \| None` | `None` | 顶层默认独立创建，委派任务按任务 ID 共享 |
| `llm_client` | `LLMClient \| None` | `None` | 显式注入的主客户端，替换或关闭 Agent 时由宿主清理 |
| `client_factory` | `Callable[[ProviderConfig], LLMClient] \| None` | `None` | 按路由创建主、备用或辅助模型客户端。工厂返回的客户端由 SDK 管理 |
| `event_callback` | `EventCallback \| None` | `None` | 直接调用事件观察函数，可能来自工作线程或事件循环。应尽快返回 |
| `iteration_budget` | `IterationBudget \| None` | `None` | 未传时每个顶层回合重建。显式注入的共享预算不自动重置 |
| `interrupt_token` | `InterruptToken \| None` | `None` | 未传时创建实例根令牌。每个回合再创建子令牌 |
| `execution_pools` | `ExecutionPools \| None` | `None` | 按用途分配异步回合中的阻塞工作，默认不改变存储调用线程 |

其他构造项如 `HookRegistry(callback_timeout=...)`、`SQLiteSessionStore(busy_timeout_ms=...)` 和 `ToolSearchConfig` 见[接口参考](./api-reference.md)。

<a id="execution-pools"></a>

### 让阻塞工作使用独立线程池

`from hermes_core.runtime import ExecutionPools`。三个线程池字段都接收 `ThreadPoolExecutor`，可单独设置。线程池由宿主在每个 Worker 启动后创建，在该 Worker 的 Agent 和后台任务结束后关闭。子代理继承这份配置。容量要结合会话并发、工具运行时间、数据库连接数和上游限流选择。限制工作线程数之外，宿主还要控制等待队列长度。

| 字段 | 作用 | 未传入时 |
| --- | --- | --- |
| `model` | 仅有同步实现的模型请求、异步回合中的压缩计算 | 事件循环默认线程池 |
| `tools` | 未设执行超时的同步工具和上下文引擎的同步工具处理器 | 事件循环默认线程池 |
| `storage` | 异步回合中的提示词保存、消息追加或版本替换、用量入账 | 在调用线程执行 |

`storage_batch_size` 是每次调度最多携带的存储操作数，默认值为 1。要启用批量调度，先设置 `storage` 并让多个 Agent 共用同一个 `ExecutionPools` 实例。大于 1 时，同一事件循环在下一次调度时收集已经就绪的操作，每项使用自己的上下文、事务和结果。不会等待凑满一批。一个慢操作会延迟这一批的其他返回，建议从 4 或 8 开始做本机对照。

原生异步请求和异步工具仍在事件循环上运行，带超时的同步工具沿用独立的超时处理。构造 Agent、同步回合、会话重置与手动压缩等同步接口不会自动转到存储池。只给允许跨线程访问的存储配置 `storage`。单个 SQLite 连接可先试一个写线程，避免多个线程等待同一把锁。每次提交仍按顺序等待完成，强制取消要等待已提交到线程池的写操作结束。慢写影响同一会话，较快的内存操作可能因线程调度而变慢。

完整示例见 [local_worker_pool.py](../examples/local_worker_pool.py)，其中构造 Agent 也由宿主放在存储线程中。评估吞吐和事件循环延迟时可运行 [storage.py](../benchmarks/storage.py)。

## 5. 在回合之间更新

- **时机**。同步调用 `agent.reconfigure(...)`，异步调用 `await agent.areconfigure(...)`。它们都等待当前回合退出，请从回合外发起。默认实现按到达顺序排队，等待时不占用工作线程。排队期间取消会撤回更新。提交后取消会等待旧客户端清理完毕，已经生效的更新会保留。
- **输入校验**。更新前检查参数，构造替换配置并预建需要的迭代预算。`max_iterations=0` 或 `2.5` 会在替换前被拒绝。注入的自定义组件仍需自行处理运行时错误。
- **刷新边界**。已构建的提示词和工具列表默认保留，成功压缩或新会话开始时重新解析。传 `refresh_prompt=True` 让下一回合使用新的提示词与工具筛选。单独调用 `refresh_tools()` 只重新解析工具。
- **客户端**。更换 `provider` 时关闭由 SDK 创建的旧主客户端，按需重建。显式注入的主客户端会继续使用。切换这类客户端时请传新的 `llm_client`，或传 `llm_client=None` 恢复工厂创建。
- **清除选项**。省略参数会保留现值。可传 `None` 清除的参数有 `system_prompt`、`system_prompt_append`、`enabled_toolsets`、`approval_handler`、`clarify_handler`、`curator_review_handler`、`event_callback`、`llm_client`。要清空备用路由或辅助映射，分别传空元组或空字典。

下面的检查只修改配置，不会请求模型。

```python
from hermes_core import AIAgent, AgentConfig, ApprovalConfig, ProviderConfig, ToolRegistry

with AIAgent(AgentConfig(provider=ProviderConfig(model="demo")), tool_registry=ToolRegistry()) as agent:
    before = agent.config
    try:
        agent.reconfigure(max_iterations=0, system_prompt="invalid")
    except ValueError:
        assert agent.config is before

    updated = agent.reconfigure(
        max_iterations=40,
        approval=ApprovalConfig(mode="ask"),
        system_prompt_append="说明结论依据。",
        refresh_prompt=True,
    )
    assert updated.max_iterations == 40
```

独立调用 `ApprovalGate.reconfigure` 时默认保留会话授权。需要撤销已有授权时显式传 `clear_session_grants=True`。`ClarifyGate.reconfigure(handler=None)` 可清除澄清处理器。若通过 Agent 管理策略和工具可见性，优先调用 Agent 的热更新接口。

## 6. 单机与共享存储示例

**先取得执行权，再加载历史。** 桌面应用、任务队列和定时任务可以使用同一本地 SQLite 文件，每个进程各自打开连接。宿主按租户与会话串行调度，可能写入相同物理目录的任务还需共同协调工作区。无需在 `AgentConfig` 中加入调度表或锁字段。详见[单机多进程接入指南](./local-sqlite-workers.md)。

下面演示宿主已经取得执行权之后的装配步骤。传入独立的主路由和摘要路由，所有租户使用各自的存储视图。构造和关闭示例不会发送模型请求。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from hermes_core import (
    AIAgent, AgentConfig, ApprovalConfig, DirectorySkillSource, ProviderConfig,
    SQLiteSessionStore, ScopedSessionStore, SkillCuratorConfig, ToolRegistry,
)


def build_agent(store, tenant, session, workspace, main, summary):
    config = AgentConfig(
        provider=main,
        auxiliary_providers={"compression": summary},
        workspace_dir=str(workspace),
        session_id=session,
        approval=ApprovalConfig(mode="ask"),
        skill_curator=SkillCuratorConfig(enabled=True, auto_on_session_end=False, auto_apply=False),
    )
    return AIAgent(
        config,
        session_store=ScopedSessionStore(store, tenant),
        skill_source=DirectorySkillSource([workspace / "skills"]),
        tool_registry=ToolRegistry(),
    )


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    with SQLiteSessionStore(root / "sessions.db") as store:
        main = ProviderConfig(model="primary")
        summary = ProviderConfig(model="summary")
        with build_agent(store, "team-a", "help", root, main, summary) as agent:
            assert agent.session_id == "help"
            assert not agent.enabled_tool_names
```

在云端 Worker 中，根据授权结果提供模型凭证、工作区、工具表和执行后端。共享技能库与长期记忆的写入也需协调。跨主机部署应选用支持跨主机并发的存储与调度服务。

[宿主与会话池](./enterprise-harness-guide.md) · [会话与技能存储](./persistence-skills-curator.md) · [文档首页](./index.md)
