# 配置参考与运行时热更新（Configuration & Hot-Reconfiguration）

`hermes-core` 严格贯彻**零隐式环境读取（Zero Ambient Configuration）**原则：整个包内部绝不读取 `os.environ`、`.env`、`config.yaml` 或任何用户主目录（`~/.hermes` 等）。所有模型路由、凭据、安全策略、持久化路径、工具与协作者都通过不可变（`frozen=True`）配置 dataclass 和 `AIAgent` 构造函数显式依赖注入。

> 导航：[文档索引](./index.md) · [架构设计](./architecture.md) · [模型协议与网关](./providers.md) · [持久化、技能与自进化](./persistence-skills-curator.md) · [企业 Harness 实战](./enterprise-harness-guide.md) · [API 参考](./api-reference.md)

---

## 1. 配置体系总览

`hermes_core.config` 提供 **8 个不可变配置 dataclass（共 78 个字段）**，以 `AgentConfig` 为顶层根对象组合所有子系统配置：

```mermaid
flowchart TD
    AC["AgentConfig (20 fields)"]
    PC["ProviderConfig (17 fields)"]
    CC["CompressionConfig (4 fields)"]
    TC["TerminalConfig (8 fields)"]
    APC["ApprovalConfig (6 fields)"]
    DC["DelegationConfig (8 fields)"]
    SC["SkillCuratorConfig (5 fields)"]
    MC["MCPServerConfig (10 fields)"]

    AC -->|"provider / fallback_providers / auxiliary_providers"| PC
    AC -->|"compression"| CC
    AC -->|"terminal"| TC
    AC -->|"approval"| APC
    AC -->|"delegation"| DC
    AC -->|"skill_curator"| SC
    AC -->|"mcp_servers (tuple)"| MC
    DC -->|"child_provider (Optional)"| PC
```

所有配置对象在构造阶段（`__post_init__`）自动执行强类型归一化与边界校验：
- 序列字段（如 `fallback_providers`、`allow_patterns`、`mcp_servers`）自动转为不可变 `tuple`。
- 字典字段（如 `default_headers`、`extra_body`、`env`、`backend_options`）执行浅拷贝，避免外部引用意外污染。
- 含凭据或敏感数据的字段统一标记 `repr=False`，防止在日志与 traceback 中泄露：
  - `ProviderConfig.api_key`、`ProviderConfig.default_headers`
  - `TerminalConfig.env`
  - `MCPServerConfig.env`、`MCPServerConfig.headers`
  - `AgentConfig.extra_secrets_to_redact`

---

## 2. 全部 8 个配置 Dataclass 权威参考（78 个字段）

> **热更新列说明**：
> - **支持**：可通过 `agent.reconfigure(...)` / `await agent.areconfigure(...)` 在安全回合边界原子生效。
> - **支持（整块替换）**：通过向 `reconfigure()` 传入新的子配置对象（如 `provider=...`、`approval=...`、`compression=...`、`delegation=...`、`skill_curator=...`）生效。
> - **仅构造时**：与会话生命周期或底层资源绑定，需在创建 `AIAgent` 时指定。

### 2.1 `AgentConfig`（20 个字段）

顶层不可变配置对象，用于初始化单个 `AIAgent` 实例。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `provider` | `ProviderConfig` | **必填** | 必须是 `ProviderConfig` 实例，定义主模型路由 | 支持 |
| `fallback_providers` | `tuple[ProviderConfig, ...]` | `()` | 主路由失败时的有序回退路由列表 | 支持 |
| `auxiliary_providers` | `dict[str, ProviderConfig]` | `{}` | 辅助任务模型映射（`compression`、`smart_approval`/`approval`、`curator`/`skill_curator`、`default`） | 支持 |
| `workspace_dir` | `str \| None` | `None` | 工作目录；同时作为本地终端默认 `cwd` 与默认文件工作区边界 | 仅构造时 |
| `max_iterations` | `int` | `90` | 必须 `>= 1`；单次 `run_conversation` 允许的最大工具迭代轮次 | 支持 |
| `system_prompt` | `str \| None` | `None` | 完全覆盖默认系统提示词主体；`None` 表示使用内置默认提示词 | 支持（需 `refresh_prompt=True` 立即生效） |
| `system_prompt_append` | `str \| None` | `None` | 追加到静态系统提示词末尾的定制规则/上下文 | 支持（需 `refresh_prompt=True` 立即生效） |
| `enabled_toolsets` | `tuple[str, ...] \| None` | `None` | 允许启用的工具集白名单；`None` 表示启用所有已注册工具集 | 支持（需 `refresh_prompt=True` 重建工具面） |
| `disabled_toolsets` | `tuple[str, ...]` | `()` | 显式禁用的工具集黑名单（如非交互定时任务禁用 `("clarify",)`） | 支持（需 `refresh_prompt=True` 重建工具面） |
| `defer_tool_search` | `bool` | `False` | 开启后通过 Snowball BM25 按需检索并动态暴露大量工具 Schema | 支持（需 `refresh_prompt=True` 重建工具面） |
| `compression` | `CompressionConfig` | `CompressionConfig()` | 上下文压缩与剪枝策略 | 支持 |
| `terminal` | `TerminalConfig` | `TerminalConfig()` | 终端执行后端及沙箱选项 | 仅构造时 |
| `approval` | `ApprovalConfig` | `ApprovalConfig()` | 命令与文件写入审批策略 | 支持 |
| `delegation` | `DelegationConfig` | `DelegationConfig()` | 子智能体并发委派与深度预算控制 | 支持 |
| `skill_curator` | `SkillCuratorConfig` | `SkillCuratorConfig()` | 会话结束后自动技能蒸馏策略 | 支持 |
| `mcp_servers` | `tuple[MCPServerConfig, ...]` | `()` | 外部 MCP Server 连接清单（调用 `connect_mcp()` / `aconnect_mcp()` 连接） | 仅构造时 |
| `session_id` | `str \| None` | `None` | 指定会话 ID（用于恢复已有会话）；`None` 时自动生成 `sess_<16hex>` | 仅构造时 |
| `metadata` | `dict[str, Any]` | `{}` | 业务自定义透传元数据（如租户标签、trace ID） | 仅构造时 |
| `redact_secrets` | `bool` | `True` | 是否启用工具输出、事件载荷、压缩摘要与蒸馏轨迹的凭据脱敏 | 支持 |
| `extra_secrets_to_redact` | `tuple[str, ...]` | `()` | 额外必须强制脱敏的业务敏感字面量（`repr=False`，支持原文/Base64/URL 编码匹配） | 支持 |

---

### 2.2 `ProviderConfig`（17 个字段）

单个 LLM 模型路由配置，支持 4 种规范协议（`ApiMode`）：
- `ApiMode.CHAT_COMPLETIONS = "chat_completions"`（OpenAI Chat Completions 及兼容网关）
- `ApiMode.RESPONSES = "responses"`（OpenAI 无状态 Responses API）
- `ApiMode.ANTHROPIC = "anthropic"`（Anthropic Messages API）
- `ApiMode.GOOGLE_GENAI = "google_genai"`（Google GenAI SDK 协议）

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `api_mode` | `ApiMode` | `ApiMode.CHAT_COMPLETIONS` | 自动将合法字符串转为 `ApiMode` 枚举；非法值抛 `ValueError` | 支持（整块替换 `provider`） |
| `model` | `str` | `""` | 模型标识；调用 `validate()` 时要求非空字符串 | 支持（整块替换 `provider`） |
| `base_url` | `str \| None` | `None` | 企业 LLM 网关或自托管端点 URL；`None` 使用对应协议官方默认地址 | 支持（整块替换 `provider`） |
| `api_key` | `str \| None` | `None` | 显式注入的 API 密钥（`repr=False`）；网关纯 Header 鉴权时可留 `None` | 支持（整块替换 `provider`） |
| `api_version` | `str \| None` | `None` | 可选 API 版本号（如 Google GenAI `HttpOptions` 的 `"v1beta"` / `"v1"`）；空白自动归一化为 `None` | 支持（整块替换 `provider`） |
| `default_headers` | `dict[str, str]` | `{}` | 附加到每次请求的自定义 HTTP Header（`repr=False`），如企业网关鉴权头 | 支持（整块替换 `provider`） |
| `extra_body` | `dict[str, Any]` | `{}` | 透传给底层模型请求的额外 JSON 字段（例如 `{"service_tier": "priority"}`） | 支持（整块替换 `provider`） |
| `request_timeout` | `float` | `120.0` | 必须 `> 0`；单次 HTTP 请求超时秒数 | 支持（整块替换 `provider`） |
| `stream_stale_timeout` | `float` | `180.0` | 必须 `> 0`；流式 chunk 静默超时阈值（推理模型会自动应用保底下限） | 支持（整块替换 `provider`） |
| `max_retries` | `int` | `3` | 必须 `>= 0`；瞬时网络/限流错误重试次数 | 支持（整块替换 `provider`） |
| `reasoning_effort` | `str \| None` | `None` | 推理/思考强度（如 `"low"`、`"medium"`、`"high"`、`"minimal"`、`"none"`） | 支持（整块替换 `provider`） |
| `prompt_caching` | `bool` | `True` | 是否启用协议级 Prompt Caching 优化（如 Anthropic 4 断点缓存） | 支持（整块替换 `provider`） |
| `context_length` | `int \| None` | `None` | 若指定必须 `> 0`；覆盖离线 `ModelMetadataRegistry` 的默认上下文窗口大小 | 支持（整块替换 `provider`） |
| `max_output_tokens` | `int \| None` | `None` | 若指定必须 `> 0`；单次补全最大输出 token 上限 | 支持（整块替换 `provider`） |
| `temperature` | `float \| None` | `None` | 采样温度；`None` 表示遵循模型默认（Anthropic 开启 thinking 时自动剥离冲突采样参数） | 支持（整块替换 `provider`） |
| `ssl_verify` | `bool \| str` | `True` | `True`（使用 `truststore`/OS 根证书）、`False`（仅限本地开发禁用校验）或显式 CA 证书包路径（支持 `str` / `Path`，空白字符串归一化为 `True`） | 支持（整块替换 `provider`） |
| `client_cert` | `str \| tuple[str, str] \| None` | `None` | mTLS 客户端证书路径（单个合并 PEM 或 `(cert_path, key_path)` 元组） | 支持（整块替换 `provider`） |

---

### 2.3 `CompressionConfig`（4 个字段）

控制 `DefaultContextEngine` / `ContextCompressor` 的自动上下文压缩阈值与摘要长度。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `True` | 是否在达到上下文阈值时自动触发压缩 | 支持（整块替换 `compression`） |
| `threshold_ratio` | `float` | `0.75` | 必须在 `(0.0, 1.0]` 内；达到上下文窗口该比例时触发压缩 | 支持（整块替换 `compression`） |
| `target_ratio` | `float` | `0.50` | 必须在 `(0.0, 1.0]` 内；压缩后的目标上下文占用比例 | 支持（整块替换 `compression`） |
| `summary_max_tokens` | `int` | `4096` | 必须 `> 0`；辅助摘要模型生成的最大 token 上限 | 支持（整块替换 `compression`） |

> 压缩使用的辅助模型统一通过 `AgentConfig.auxiliary_providers["compression"]` 指定（未配置时依次回退到 `auxiliary_providers["default"]` 与 `provider`）。

---

### 2.4 `TerminalConfig`（8 个字段）

配置终端命令执行后端（默认内置 `"local"`，可通过 `TerminalBackendFactory.register(...)` 扩展自定义 K8s / MicroVM 沙箱后端）。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `backend` | `str` | `"local"` | 非空字符串，自动 `strip()`；`"local"` 或已注册的自定义后端名（如 `"k8s"`） | 仅构造时 |
| `env` | `dict[str, str]` | `{}` | 显式注入到终端进程的环境变量（`repr=False`）；绝不隐式继承宿主机密钥 | 仅构造时 |
| `timeout_seconds` | `float` | `120.0` | 必须 `> 0`；前台命令默认执行超时秒数 | 仅构造时 |
| `max_output_chars` | `int` | `50_000` | 必须 `> 0`；命令输出首尾 40/60 截断字符上限 | 仅构造时 |
| `daemon_term_grace_seconds` | `float` | `5.0` | 必须 `>= 0`；后台进程树父优先 `SIGTERM` 后等待 `SIGKILL` 的宽限秒数 | 仅构造时 |
| `allow_host_home` | `bool` | `False` | 默认 `False`，将 POSIX 子进程 `HOME` 隔离到工作目录而非宿主机真实主目录 | 仅构造时 |
| `allow_host_code_execution` | `bool` | `False` | 当使用非本地沙箱后端时，是否允许 `execute_code` 退回到宿主机 Python（默认 fail-closed 拒绝） | 仅构造时 |
| `backend_options` | `dict[str, Any]` | `{}` | 透传给自定义 `TerminalBackend` 工厂的后端专属参数（如 K8s `namespace`、`image`、资源配额） | 仅构造时 |

> 初始工作目录统一由 `AgentConfig.workspace_dir` 传入 `create_terminal_backend(..., cwd=config.workspace_dir)`。

---

### 2.5 `ApprovalConfig`（6 个字段）

控制 `ApprovalGate` 的命令执行、环境变量覆盖、代码执行及文件读写审批策略。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `mode` | `ApprovalMode` | `"ask"` | 仅允许 `"auto"`、`"ask"`、`"deny"`、`"smart"` | 支持（整块替换 `approval`） |
| `allow_patterns` | `tuple[str, ...]` | `()` | 锚定命令白名单（前缀/精确/`fullmatch`）；**绝不**适用于文件写入，且拒绝含 Shell 拼接符或解释器 `-c`/`eval` 的命令 | 支持（整块替换 `approval`） |
| `write_allow_patterns` | `tuple[str, ...]` | `()` | 专用于文件写入的锚定路径/Glob 白名单，与命令白名单严格隔离 | 支持（整块替换 `approval`） |
| `deny_patterns` | `tuple[str, ...]` | `()` | 不可绕过的硬拒绝规则底线（即使在 `mode="auto"` 或 `check_file_writes=False` 下依然强制生效） | 支持（整块替换 `approval`） |
| `check_file_writes` | `bool` | `True` | 是否对非硬拒绝的文件写/补丁操作执行审批检查（注：硬拒绝敏感路径与 `deny_patterns` 始终生效） | 支持（整块替换 `approval`） |
| `workspace_roots` | `tuple[str, ...]` | `()` | 额外允许读写的工作区根目录；与 `AgentConfig.workspace_dir` 合并去重形成最终沙箱边界 | 支持（整块替换 `approval`） |

> `mode="smart"` 所使用的裁判模型统一通过 `AgentConfig.auxiliary_providers["smart_approval"]`（或别名 `"approval"`）配置。

---

### 2.6 `DelegationConfig`（8 个字段）

控制 `DelegationRunner` / `delegate_task` 子智能体的并发度、递归深度与独立预算。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `True` | 是否允许当前智能体委派子智能体 | 支持（整块替换 `delegation`） |
| `max_concurrent_children` | `int` | `3` | 必须 `>= 1`；单批并行子智能体上限 | 支持（整块替换 `delegation`） |
| `max_spawn_depth` | `int` | `2` | 必须 `>= 0`；允许的最大嵌套派生深度（`0` 表示禁止派生） | 支持（整块替换 `delegation`） |
| `child_timeout_seconds` | `float` | `300.0` | 必须 `> 0`；单个子智能体执行超时秒数（超时自动触发子 `InterruptToken`） | 支持（整块替换 `delegation`） |
| `child_max_iterations` | `int` | `50` | 必须 `>= 1`；单个子智能体最大迭代轮次 | 支持（整块替换 `delegation`） |
| `orchestrator_enabled` | `bool` | `False` | 是否允许创建可继续派生子任务的 `role="orchestrator"` 子智能体 | 支持（整块替换 `delegation`） |
| `inherit_mcp_toolsets` | `bool` | `False` | 子智能体是否继承父智能体已连接的 MCP 工具集 | 支持（整块替换 `delegation`） |
| `child_provider` | `ProviderConfig \| None` | `None` | 子智能体专用默认模型路由；`None` 时继承父智能体 `provider` | 支持（整块替换 `delegation`） |

---

### 2.7 `SkillCuratorConfig`（5 个字段）

控制会话结束后的自动技能蒸馏引擎 `SkillCurator`。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `False` | 是否启用自动技能蒸馏（显式调用 `curate_skills(force=True)` 可忽略此开关） | 支持（整块替换 `skill_curator`） |
| `auto_on_session_end` | `bool` | `True` | 开启后在 `reset_session()`、`close()`、`aclose()` 时自动触发（带会话指纹幂等防重） | 支持（整块替换 `skill_curator`） |
| `auto_apply` | `bool` | `True` | `True` 自动通过审核并写入 `SkillSource`；`False` 仅返回 `status="draft"` 提案供业务审批 | 支持（整块替换 `skill_curator`） |
| `min_tool_calls` | `int` | `3` | 必须 `>= 0`；自动触发蒸馏所需的最低助手工具调用次数 | 支持（整块替换 `skill_curator`） |
| `max_skills_per_session` | `int` | `3` | 必须 `>= 1`；单次会话最多产出的技能提案数量上限 | 支持（整块替换 `skill_curator`） |

> 蒸馏使用的辅助模型统一通过 `AgentConfig.auxiliary_providers["curator"]`（或别名 `"skill_curator"`）配置；最小消息数（`4`）和轨迹截断上限（`60,000` 字符）由 `SkillCurator` 内置常量控制。

---

### 2.8 `MCPServerConfig`（10 个字段）

配置单个外部 MCP Server 连接，支持 `stdio`、`streamable_http` 和 `sse` 三种传输方式。

| 字段名 | Python 类型 | 默认值 | 校验规则 / 说明 | 支持 `reconfigure()` |
| :--- | :--- | :--- | :--- | :--- |
| `name` | `str` | **必填** | 非空字符串，用于工具命名前缀 `mcp_<name>_<tool>` 与工具集归属 | 仅构造时 |
| `transport` | `MCPTransport` | `"stdio"` | 仅允许 `"stdio"`、`"streamable_http"`、`"sse"` | 仅构造时 |
| `command` | `str \| None` | `None` | `transport="stdio"` 时**必填**；要启动的可执行命令 | 仅构造时 |
| `args` | `tuple[str, ...]` | `()` | `stdio` 子进程命令行参数列表 | 仅构造时 |
| `env` | `dict[str, str]` | `{}` | `stdio` 子进程显式环境变量（`repr=False`） | 仅构造时 |
| `url` | `str \| None` | `None` | `transport` 为 `"streamable_http"` 或 `"sse"` 时**必填**；远端 MCP 端点 URL | 仅构造时 |
| `headers` | `dict[str, str]` | `{}` | HTTP/SSE 连接自定义请求头（`repr=False`） | 仅构造时 |
| `timeout_seconds` | `float` | `30.0` | 必须 `> 0`；MCP 连接初始化与单次工具调用超时秒数 | 仅构造时 |
| `allowed_tools` | `tuple[str, ...] \| None` | `None` | 工具白名单；`None` 表示暴露该 Server 返回的全部工具 | 仅构造时 |
| `blocked_tools` | `tuple[str, ...]` | `()` | 工具黑名单，从该 Server 工具集合中排除 | 仅构造时 |

---

## 3. 路由解析与工作区合并规则

### 3.1 `AgentConfig.resolve_auxiliary_provider(task: str) -> ProviderConfig`

所有后台辅助 LLM 调用（上下文压缩摘要、Smart 审批裁判、会话后技能蒸馏）统一经此方法解析模型路由，按以下优先级严格查找：

1. **精确任务键及其双向别名**：查找 `self.auxiliary_providers`：
   - `"smart_approval"` 与 `"approval"` 互为别名（按请求键优先，其次查另一别名）。
   - `"curator"` 与 `"skill_curator"` 互为别名（按请求键优先，其次查另一别名）。
   - 其他任务名（如 `"compression"`）直接匹配 `auxiliary_providers[task]`。
2. **通用默认槽位**：若存在 `self.auxiliary_providers["default"]`，返回该配置。
3. **主模型回退**：最终回退到 `self.provider`。

```python
from hermes_core import AgentConfig, ApiMode, ProviderConfig

main_model = ProviderConfig(api_mode=ApiMode.ANTHROPIC, model="claude-sonnet-4-6", api_key="sk-ant-main")
fast_model = ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="gpt-4o-mini", api_key="sk-fast")
judge_model = ProviderConfig(api_mode=ApiMode.GOOGLE_GENAI, model="gemini-2.5-flash", api_key="AIza-judge")

cfg = AgentConfig(
    provider=main_model,
    auxiliary_providers={
        "default": fast_model,          # compression / 未指定任务均命中此路由
        "approval": judge_model,        # smart_approval 与 approval 均命中此路由
        "curator": fast_model,          # curator 与 skill_curator 均命中此路由
    },
)

assert cfg.resolve_auxiliary_provider("smart_approval") is judge_model
assert cfg.resolve_auxiliary_provider("skill_curator") is fast_model
assert cfg.resolve_auxiliary_provider("compression") is fast_model
```

### 3.2 `AgentConfig.resolve_workspace_roots() -> tuple[str, ...]`

用于文件读写边界检查与 `ApprovalGate` 沙箱判定：
1. 若 `self.workspace_dir` 非空，作为首个根目录加入结果列表。
2. 依次追加 `self.approval.workspace_roots` 中的每个非空路径，保持声明顺序并去除完全重复项。
3. 若两者均为空，返回空元组 `()`。

---

## 4. `AIAgent` 构造函数依赖注入与辅助配置类

### 4.1 `AIAgent.__init__` 注入参数总表

```python
from hermes_core import AIAgent
```

| 参数名 | 类型 | 默认值 | 作用与资源所有权说明 |
| :--- | :--- | :--- | :--- |
| `config` | `AgentConfig` | **必填（位置参数）** | 顶层不可变配置对象 |
| `tool_registry` | `ToolRegistry \| None` | `None` | 每实例独立工具注册表；`None` 时自动创建并注册全部内置工具 |
| `hook_registry` | `HookRegistry \| None` | `None` | 每实例独立生命周期钩子注册表；`None` 时创建空实例 |
| `session_store` | `SessionStore \| None` | `None` | 会话持久化存储；`None` 时默认使用 `InMemorySessionStore()`。**调用方注入的存储不会在 `agent.close()` 时被关闭**（由 `_owns_session_store` 保护） |
| `memory_store` | `MemoryStore \| None` | `None` | 长期记忆存储；根智能体默认 `InMemoryMemoryStore()`，子智能体默认 `None` |
| `skill_source` | `SkillSource \| None` | `None` | 技能加载与持久化源；根智能体默认 `InMemorySkillSource()`，子智能体默认 `None` |
| `context_engine` | `ContextEngine \| None` | `None` | 可插拔上下文管理与压缩引擎；默认 `DefaultContextEngine` |
| `delegation_provider` | `DelegationProvider \| None` | `None` | 自定义子任务路由提供者；默认 `DefaultDelegationProvider` |
| `approval_handler` | `ApprovalHandler \| ApprovalCallable \| None` | `None` | 人工审批回调（同步或异步）；需要审批但未注入时严格 **fail-closed 拒绝** |
| `clarify_handler` | `ClarifyHandler \| ClarifyCallable \| None` | `None` | 交互澄清问答回调（同步或异步） |
| `curator_review_handler` | `CuratorReviewHandler \| CuratorReviewCallable \| None` | `None` | 技能蒸馏提案审核回调（同步或异步，异常时 fail-closed 拒绝） |
| `terminal_backend` | `TerminalBackend \| None` | `None` | 终端执行后端；`None` 时延迟通过 `create_terminal_backend` 构建。调用方注入时不随 `close()` 销毁 |
| `process_registry` | `ProcessRegistry \| None` | `None` | 后台进程表；`None` 时每实例独立创建。调用方注入时不随 `close()` 清理 |
| `llm_client` | `LLMClient \| None` | `None` | 显式注入的主模型客户端（便于连接池复用或单元测试 Mock）；注入时不随 `close()` 或 `reconfigure()` 关闭 |
| `client_factory` | `Callable[[ProviderConfig], LLMClient] \| None` | `None` | 自定义客户端工厂，用于主路由、fallback 路由与辅助路由按需创建 `LLMClient` |
| `event_callback` | `EventCallback \| None` | `None` | 流式事件观察回调 `(StreamEvent) -> None` |
| `iteration_budget` | `IterationBudget \| None` | `None` | 外部共享或自定义迭代预算；未注入时每轮顶层对话自动重置 |
| `interrupt_token` | `InterruptToken \| None` | `None` | 外部可取消令牌；未注入时自动创建每实例根令牌 |

### 4.2 其他模块配置对象

| 配置类 / 构造签名 | 所在模块 | 关键参数与默认值 |
| :--- | :--- | :--- |
| `ToolSearchConfig(...)` | `hermes_core.tools.tool_search` | `enabled: Literal["auto", "on", "off"] = "off"`、`threshold_pct: float = 5.0`、`search_default_limit: int = 5`、`max_search_limit: int = 25`、`listing: Literal["auto", "on", "off"] = "auto"`、`listing_max_tokens: int = 4000`、`defer_tools: frozenset[str] = frozenset()` |
| `HookRegistry(...)` | `hermes_core.runtime` | `callback_timeout: float | None = None`、`fail_closed_hooks: frozenset[str] = frozenset({"pre_tool_call"})` |
| `SQLiteSessionStore(...)` | `hermes_core.persistence` | `db_path: str | Path`、`busy_timeout_ms: int = 5000` |
| `DirectorySkillSource(...)` | `hermes_core.persistence` | `directories: Sequence[str | Path]`、`writable_dir: str | Path | None = None`、`max_depth: int = 6` |
| `ScopedSessionStore(...)` | `hermes_core.persistence` | `inner: SessionStore`、`tenant_id: str` |

---

## 5. 运行时热更新（`reconfigure()` / `areconfigure()`）

长生命周期会话（如桌面常驻助手、云端多租户 Agent 池）常需在不中断会话历史与上下文缓存的前提下动态切换模型、调整审批等级、轮换网关 Token 或开关技能蒸馏。`AIAgent` 提供同步 `reconfigure(...)` 与异步 `areconfigure(...)` 方法。

### 5.1 核心语义保障

```mermaid
sequenceDiagram
    participant Caller as "业务调用方"
    participant Agent as "AIAgent"
    participant Locks as "_turn_lock + _state_lock"
    participant Sub as "子系统 (Aux/Approval/Context/Curator)"

    Caller->>Agent: "reconfigure(...) / await areconfigure(...)"
    Agent->>Locks: "等待当前活跃 Turn 结束并获取 _turn_lock"
    Note over Agent: "1. 校验全部参数类型与值，构造 new_config = replace(self.config, ...)"
    Note over Agent: "任一校验失败直接抛异常，零状态修改（原子回滚）"
    Agent->>Locks: "获取 _state_lock 原子切换 self.config"
    Agent->>Sub: "按变更范围刷新 Redactor / LLMClient / AuxiliaryClient / ContextEngine / ApprovalGate / ClarifyGate / SkillCurator"
    Note over Agent: "refresh_prompt=False (默认): 保留已有 _cached_system_prompt 保护 KV Cache"
    Note over Agent: "refresh_prompt=True: 清空缓存并在下一 Turn 重建提示词与工具面"
    Agent-->>Agent: "在锁外安全关闭被替换的内部自建 LLMClient"
    Agent-->>Caller: "返回新的不可变 AgentConfig"
```

1. **回合边界串行化与异步非阻塞**：`reconfigure()` 内部获取 `self._turn_lock`，保证绝不会撕裂正在执行的 LLM 请求或工具调用；异步服务请使用 `await agent.areconfigure(...)`（内部通过 `asyncio.to_thread` 等待回合边界，绝不阻塞事件循环）。已关闭的智能体调用热更新会抛出 `RuntimeError("AIAgent has been closed")`。
2. **原子校验与失败回滚**：所有类型检查以及 `replace(self.config, ...)` 构造均在修改任何运行期组件之前完成。例如传入 `max_iterations=0` 或非法 `ProviderConfig` 时，原 `agent.config` 与所有子系统状态纹丝不动。
3. **KV Prompt Cache 保护（`refresh_prompt` 默认 `False`）**：
   - `refresh_prompt=False`（默认）：即使更新了 `system_prompt`、`system_prompt_append` 或工具集过滤，也不会强行刷新当前会话已构建好的 `_cached_system_prompt`，避免击穿昂贵的 Prompt KV Cache；新值将在下一次 `reset_session()` 或压缩重建时生效。
   - `refresh_prompt=True`：显式清空系统提示词缓存与工具面解析标记，在下一轮对话立即重建。
4. **Owned vs Caller-Injected 客户端生命周期**：
   - 若原 `LLMClient` 由 `AIAgent` 内部自建（`_owns_llm_client=True`），热更新 `provider` 或传入新 `llm_client` 时会自动关闭旧客户端；若未传 `llm_client` 但变更了 `provider`，则清空旧客户端并在下一轮按新配置懒重建。
   - 若原 `LLMClient` 由调用方显式注入（`_owns_llm_client=False`），`reconfigure()` **绝不会**关闭它（避免破坏调用方连接池）。
   - 传入 `llm_client=None` 可将原本注入的客户端切回由 `AIAgent` 按当前 `provider` 自动管理。
5. **三态哨兵 `_UNSET`**：对于允许显式置空为 `None` 的参数（`system_prompt`、`system_prompt_append`、`enabled_toolsets`、`approval_handler`、`clarify_handler`、`curator_review_handler`、`event_callback`、`llm_client`），**省略参数表示保持原值不变**，**显式传入 `None` 表示清除该项**。

### 5.2 热更新代码示例

```python
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    ProviderConfig,
    SkillCuratorConfig,
)

agent = AIAgent(
    AgentConfig(
        provider=ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="gpt-4o-mini", api_key="sk-demo"),
        approval=ApprovalConfig(mode="deny"),
    )
)

# 1. 运行中切换主模型与审批策略（默认 refresh_prompt=False，不破坏 Prompt KV Cache）
updated_cfg = agent.reconfigure(
    provider=ProviderConfig(api_mode=ApiMode.ANTHROPIC, model="claude-sonnet-4-6", api_key="sk-ant-demo"),
    approval=ApprovalConfig(mode="ask", allow_patterns=("git status", "pytest")),
    approval_handler=lambda req: True,
    max_iterations=40,
    skill_curator=SkillCuratorConfig(enabled=True, auto_apply=False),
)
assert updated_cfg.provider.model == "claude-sonnet-4-6"

# 2. 显式刷新系统提示词（例如切换业务角色时主动重建）
agent.reconfigure(
    system_prompt_append="所有最终回复必须附带变更风险评估表。",
    refresh_prompt=True,
)
```

> **异步服务**：在 FastAPI / Starlette / 协程 Worker 中请始终使用 `await agent.areconfigure(...)`。

### 5.3 独立组件热更新：`ApprovalGate.reconfigure()` 与 `ClarifyGate.reconfigure()`

如果你在自定义 Harness 中直接操作闸门对象，也可单独调用线程安全的 `reconfigure()`：

- **`ApprovalGate.reconfigure(...)`**：切换策略并默认保留当前会话已授权项（`clear_session_grants=False`）；当 `mode` 或 `smart_evaluator` 发生变化时，自动重置 Smart 连续拒绝熔断计数器。
- **`ClarifyGate.reconfigure(*, handler=..., event_callback=...)`**：可在运行期无缝热替换同步或异步的澄清处理器（传 `handler=None` 清除处理器）。

```python
from hermes_core import ApprovalConfig, ApprovalGate

gate = ApprovalGate(ApprovalConfig(mode="ask"))
gate.allow_session("pytest")  # 已有会话级授权

# 默认 clear_session_grants=False：切换策略但保留当前会话已授权项
gate.reconfigure(
    config=ApprovalConfig(mode="auto", deny_patterns=(r"rm\s+-rf",)),
    workspace_roots=("/workspace/project",),
    clear_session_grants=False,
)
```

---

## 6. 双场景生产配置预设（可直接复用）

### 6.1 场景一：本地办公终端智能体（Local Office Desktop）

特点：单用户本地工作目录、SQLite WAL 本地持久化、本地目录技能库 + 会话后自动蒸馏、Smart 智能审批 + 人工兜底。

```python
from pathlib import Path
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    CompressionConfig,
    DirectorySkillSource,
    ProviderConfig,
    SQLiteSessionStore,
    SkillCuratorConfig,
    TerminalConfig,
)


def build_local_office_agent(workspace: Path, data_dir: Path, api_key: str) -> AIAgent:
    main_provider = ProviderConfig(
        api_mode=ApiMode.ANTHROPIC,
        model="claude-sonnet-4-6",
        api_key=api_key,
        reasoning_effort="medium",
        prompt_caching=True,
        ssl_verify=True,  # 自动复用系统 truststore 证书库
    )
    fast_aux = ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="gpt-4o-mini",
        api_key=api_key,
    )

    config = AgentConfig(
        provider=main_provider,
        auxiliary_providers={
            "default": fast_aux,
            "smart_approval": fast_aux,
            "curator": fast_aux,
        },
        workspace_dir=str(workspace),
        max_iterations=60,
        compression=CompressionConfig(enabled=True, threshold_ratio=0.75, target_ratio=0.50),
        terminal=TerminalConfig(
            backend="local",
            timeout_seconds=120.0,
            allow_host_home=False,  # 隔离 HOME，防止误读用户个人凭据
        ),
        approval=ApprovalConfig(
            mode="smart",
            allow_patterns=("git status", "git diff", "pytest"),
            write_allow_patterns=(str(workspace / "**"),),
            check_file_writes=True,
        ),
        skill_curator=SkillCuratorConfig(
            enabled=True,
            auto_on_session_end=True,
            auto_apply=True,
            min_tool_calls=3,
            max_skills_per_session=2,
        ),
        redact_secrets=True,
    )

    store = SQLiteSessionStore(data_dir / "sessions.db", busy_timeout_ms=5000)
    skills = DirectorySkillSource(
        directories=[data_dir / "skills"],
        writable_dir=data_dir / "skills",
    )
    return AIAgent(
        config,
        session_store=store,
        skill_source=skills,
        approval_handler=lambda req: False,  # 接入桌面端审批弹窗回调
    )
```

### 6.2 场景二：云端多租户智能体（Cloud Multi-Tenant Worker）

特点：企业 LLM 网关纯 Header 鉴权 + 私有 CA 证书、共享持久化存储经 `ScopedSessionStore` 强制租户隔离、自定义 K8s/MicroVM 沙箱后端、严格审批底线与草稿审核模式蒸馏。

```python
from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    CompressionConfig,
    DelegationConfig,
    ProviderConfig,
    SQLiteSessionStore,
    ScopedSessionStore,
    SkillCuratorConfig,
    TerminalConfig,
)


def build_cloud_tenant_agent(
    *,
    tenant_id: str,
    session_id: str,
    gateway_token: str,
    shared_store: SQLiteSessionStore,
    k8s_backend,
) -> AIAgent:
    gw_primary = ProviderConfig(
        api_mode=ApiMode.GOOGLE_GENAI,
        model="gemini-2.5-pro",
        base_url="https://llm-gateway.corp.internal/google",
        api_version="v1beta",
        api_key=None,  # 纯网关 Header 鉴权，SDK 自动屏蔽一切宿主机环境变量
        default_headers={
            "X-Gateway-Token": gateway_token,
            "X-Tenant-Id": tenant_id,
        },
        ssl_verify="/etc/ssl/certs/corp-root-ca.pem",
        request_timeout=90.0,
    )
    gw_fallback = ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="gpt-4o",
        base_url="https://llm-gateway.corp.internal/openai/v1",
        api_key=None,
        default_headers={"X-Gateway-Token": gateway_token},
        extra_body={"service_tier": "priority"},
        ssl_verify="/etc/ssl/certs/corp-root-ca.pem",
    )

    config = AgentConfig(
        provider=gw_primary,
        fallback_providers=(gw_fallback,),
        auxiliary_providers={"default": gw_fallback},
        session_id=session_id,
        workspace_dir="/workspace",
        max_iterations=40,
        disabled_toolsets=("clarify",),  # 后台无头任务禁用人工阻塞澄清
        compression=CompressionConfig(enabled=True, threshold_ratio=0.70, target_ratio=0.45),
        terminal=TerminalConfig(
            backend="k8s",
            timeout_seconds=60.0,
            allow_host_home=False,
            allow_host_code_execution=False,  # 禁止逃逸回宿主机 Python
            backend_options={"namespace": f"agent-{tenant_id}", "image": "registry.corp/sandbox:3.14"},
        ),
        approval=ApprovalConfig(
            mode="ask",
            deny_patterns=(r"curl\s+.*169\.254\.169\.254",),
            check_file_writes=True,
            workspace_roots=("/workspace",),
        ),
        delegation=DelegationConfig(
            enabled=True,
            max_concurrent_children=2,
            max_spawn_depth=1,
            child_timeout_seconds=120.0,
        ),
        skill_curator=SkillCuratorConfig(
            enabled=True,
            auto_on_session_end=False,
            auto_apply=False,  # 云端产出草稿提案，经运营审批后入库
        ),
        redact_secrets=True,
        extra_secrets_to_redact=(gateway_token,),
        metadata={"tenant_id": tenant_id},
    )

    # 通过 ScopedSessionStore 强制按 tenant_id 隔离读写与检索，且关闭 agent 不关闭 shared_store
    tenant_store = ScopedSessionStore(shared_store, tenant_id=tenant_id)
    return AIAgent(
        config,
        session_store=tenant_store,
        terminal_backend=k8s_backend,
    )
```

---

## 延伸阅读

- [架构设计（系统提示词缓存与 4 阶段压缩）](./architecture.md)
- [持久化、技能系统与会话后自动蒸馏](./persistence-skills-curator.md)
- [安全模型与审批闸门](./security-and-approval.md)
- [企业 Harness 实战蓝图（本地办公 + 云端多租户）](./enterprise-harness-guide.md)
- [完整 API 参考](./api-reference.md)
