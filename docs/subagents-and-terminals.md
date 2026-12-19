# 子代理委托与终端执行后端指南

本文档深入介绍 `hermes-core` 的两大核心执行子系统：

1. **子代理委托引擎**（`hermes_core.agent.subagents` 与 `delegate_task` 工具）：支持并发派发隔离的子 `AIAgent`、共享预算与级联中断、JSON Schema 契约校验、自定义路由以及后台进程所有权交接。
2. **终端执行与可插拔企业沙箱**（`hermes_core.terminal_backends`）：涵盖 `TerminalBackend` 抽象契约、`LocalTerminalBackend` 跨平台隔离实现、每实例 `ProcessRegistry` 与父进程优先的进程树清理，以及完整的 **Kubernetes / MicroVM 企业沙箱插件实战教程**。

> 相关阅读：[文档首页](index.md) · [配置参考](configuration.md) · [安全与审批](security-and-approval.md) · [工具与 MCP](tools-and-mcp.md) · [企业 Harness 指南](enterprise-harness-guide.md) · [完整桌面示例](../examples/local_office_harness.py)

---

## 第一部分：子代理委托（`hermes_core.agent.subagents` 与 `delegate_task`）

### 1.1 架构总览与并发执行时序

父 `AIAgent` 通过内置工具 `delegate_task`（注册在 `delegation` 工具集中）调用每实例的 `DelegationRunner`。`DelegationRunner` 将单个或批量任务派发到独立的子 `AIAgent` 实例，并通过 `ThreadPoolExecutor` 与 `contextvars.copy_context()` 并发执行（受 `max_concurrent_children` 上限约束）。

每个子代理拥有独立的对话历史、独立的 `ToolRegistry` 克隆、独立的终端句柄（通过 `clone_for_subagent`），但**共享**父代理的 `IterationBudget`（经由 `ScopedIterationBudget`）、受父级联动控制的 `InterruptToken` 以及同一个 `ProcessRegistry`（带严格的 `owner_task_id` 隔离）。

```mermaid
sequenceDiagram
    participant Parent as "Parent AIAgent"
    participant Tool as "delegate_task Tool"
    participant Runner as "DelegationRunner"
    participant Provider as "DelegationProvider"
    participant Child as "Child AIAgent (1..N)"
    participant Budget as "ScopedIterationBudget"
    participant Token as "Linked InterruptToken"
    participant Reg as "ProcessRegistry"

    Parent->>Tool: "delegate_task(tasks=[...])"
    Tool->>Runner: "__call__(tasks, ctx, config)"
    Runner->>Budget: "check parent.iteration_budget.exhausted"
    loop "For each task (ThreadPoolExecutor + copy_context)"
        Runner->>Provider: "resolve_route(task, DelegationConfig)"
        Provider-->>Runner: "DelegationRoute(model, toolsets, timeout, ...)"
        Runner->>Token: "child_token = parent_token.create_child()"
        Runner->>Parent: "emit SUBAGENT_START + clone_for_subagent(subagent_id)"
        Runner->>Child: "child_agent.run_conversation(prompt, task_id=subagent_id)"
        Child->>Budget: "consume() / refund() (atomic local + parent)"
        opt "output_schema configured and 1st attempt misses"
            Runner->>Child: "1 bounded correction retry (same history)"
        end
        Runner->>Reg: "handoff(persist_on_release procs -> parent_task_id)"
        Runner->>Reg: "cleanup(task_id=subagent_id, include_persisted=not handoff_completed)"
        Runner->>Child: "child_agent.close()"
        Runner->>Parent: "emit SUBAGENT_END"
    end
    Runner-->>Tool: "{success, partial_success, results: [SubagentTaskOutcome]}"
    Tool-->>Parent: "Aggregated JSON report"
```

### 1.2 `DelegationConfig` 配置项详解

所有子代理行为均通过不可变配置 `DelegationConfig` 显式注入，不读取任何环境变量：

| 字段 | 类型 | 默认值 | 校验与说明 |
| :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `True` | 总开关。设为 `False` 时 `delegate_task` 不可用且直接拒绝派发。 |
| `max_concurrent_children` | `int` | `3` | 单次 `delegate_task` 调用允许的最大并发子任务数（必须 `>= 1`），同时动态写入 `delegate_task` 的 `tasks.maxItems` Schema。 |
| `max_spawn_depth` | `int` | `2` | 允许的最大嵌套派发深度（必须 `>= 0`）。设为 `0` 等同禁止派发；设为 `1` 仅允许一层叶子子代理；设为 `>= 2` 配合 `orchestrator_enabled=True` 允许编排型子代理继续派发下一层。 |
| `child_timeout_seconds` | `float` | `300.0` | 单个子代理的硬超时时间（秒，必须 `> 0`）。超时后定时器触发 `child_token.trigger(..., hard_cancel=True)`，同时中止子代理的 LLM 调用、工具执行与上下文压缩。 |
| `child_max_iterations` | `int` | `50` | 单个子代理的最大迭代轮数上限（必须 `>= 1`）。即使任务参数或路由请求更大值，也会被截断到 `min(requested, child_max_iterations)`。 |
| `orchestrator_enabled` | `bool` | `False` | 是否允许子代理以 `role="orchestrator"` 身份继续向下委托。默认为 `False`，保证权限最小化。 |
| `inherit_mcp_toolsets` | `bool` | `False` | 子代理默认**不继承** `mcp` / `mcp-*` 工具集；仅在显式设为 `True` 时才允许子代理调用父代理已连接的 MCP 工具（子代理自身永不新建 `mcp_servers` 连接）。 |
| `child_provider` | `ProviderConfig \| None` | `None` | 为子代理指定的默认模型路由（例如父代理用推理旗舰模型，子代理统一走高性价比快速模型）；若为 `None` 则继承父代理的 `ProviderConfig`。 |

```python
from hermes_core import (
    AgentConfig,
    ApiMode,
    DelegationConfig,
    ProviderConfig,
)

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.ANTHROPIC,
        model="claude-sonnet-4-5",
        api_key="sk-ant-...",
    ),
    workspace_dir="/srv/workspace/project-a",
    delegation=DelegationConfig(
        enabled=True,
        max_concurrent_children=4,
        max_spawn_depth=2,
        child_timeout_seconds=180.0,
        child_max_iterations=25,
        orchestrator_enabled=True,
        inherit_mcp_toolsets=False,
        child_provider=ProviderConfig(
            api_mode=ApiMode.CHAT_COMPLETIONS,
            model="gpt-4.1-mini",
            api_key="sk-...",
        ),
    ),
)
```

### 1.3 `leaf` 与 `orchestrator` 角色及注册表级工具隔离

`delegate_task` 为每个任务提供 `role` 字段，支持两种角色：

- **`leaf`（默认）**：专注执行具体研究、编码或验证任务的叶子工作节点，**永远禁用** `delegate_task`、`clarify` 与 `memory`（`DELEGATE_BLOCKED_TOOLS`）。
- **`orchestrator`**：仅在 `DelegationConfig.orchestrator_enabled=True` **且** `child_depth < max_spawn_depth` 时才真正获得嵌套派发能力；否则自动降级或被工具校验拒绝。即便成为 `orchestrator`，仍然禁止 `clarify` 与 `memory`（`ORCHESTRATOR_BLOCKED_TOOLS`）。

**严格的权限交集与注册表级隔离**：

1. `resolve_child_tool_surface(...)` 先按 `toolsets`（若任务或 `DelegationRoute` 指定）筛选工具，再与父代理的 `parent_agent.enabled_tool_names` 取**严格交集**，确保子代理绝不可能通过参数提权访问父代理未启用的工具。
2. 当 `inherit_mcp_toolsets=False` 时，自动剔除所有 `toolset == "mcp"` 或前缀为 `"mcp-"` 的工具。
3. `DelegationRunner` 会克隆父代理的 `ToolRegistry`（`parent.tool_registry.clone()`），并**直接调用 `child_registry.unregister(name)` 移除未授权工具**，从底层注册表彻底消除越权调用面。
4. 此外，子 `AIAgent` 固定注入 `memory_store=None`、`clarify_handler=None`、`mcp_servers=()`，避免子代理污染父级长期记忆、卡在人类提问或重复拉起外部 MCP 进程。

### 1.4 `output_schema` 结构化契约校验与有界重试

调用 `delegate_task` 时可为单个任务传入 JSON Schema 对象 `output_schema`：

1. **提示词注入**：`append_output_contract(prompt, schema)` 自动在子任务提示末尾附加严格的 JSON Schema 输出要求。
2. **解析与校验**：子代理完成后，`validate_output(raw_summary, output_schema)` 会依次尝试直接 `json.loads`、提取最后一个 ```` ```json ... ``` ```` 代码块、或匹配最外层 `{...}` / `[...]` 区间，并使用 `jsonschema.Draft7Validator`（缺省回退内置标准库校验器）执行校验。
3. **1 次有界自动纠正重试**：若首次输出未通过校验，且子代理尚未超时，系统会在**同一子对话上下文**内发送包含具体校验错误列表的纠正提示，执行**最多 1 次**重试，并将重试消耗的 `api_calls` 与 `usage` 累加计入 `SubagentTaskOutcome`。
4. **绝不丢弃原始文本**：即便重试仍未满足 Schema，系统仍保留子代理的原始文本在 `SubagentTaskOutcome.summary` 中，同时标记 `schema_valid=False` 并附带 `schema_errors` 列表，让父代理自行决策或人工介入。

每个子任务的返回结构为 `SubagentTaskOutcome.to_dict()`：

- `task_index`、`subagent_id`、`goal`、`role`、`depth`
- `status`：`"completed"` | `"failed"` | `"interrupted"` | `"timed_out"` | `"rejected"`
- `summary`（始终保留最终文本）、`error`（仅失败/中断/超时/拒绝时存在）
- `iterations_used`、`duration_ms`、`usage`
- `schema_valid`、`parsed_output`、`schema_errors`（仅当传入 `output_schema` 时按需输出）
- `handed_off_processes`（仅当子代理成功交接后台进程给父代理时输出）

### 1.5 共享预算、级联停止扇出、终端隔离与后台进程交接

- **共享预算（`ScopedIterationBudget`）**：每个子代理的预算同时受限于本地上限 `child_max_iterations` 与父代理的剩余 `IterationBudget`。每次 `consume()` / `refund()` 都在锁保护下原子同步更新子预算与父预算；若父代理预算已耗尽（`parent.iteration_budget.exhausted`），`DelegationRunner` 会直接拒绝拉起新子代理，杜绝“免费额外调用”。
- **联动中断与停止扇出（Stop Fan-out）**：
  - 每个子代理持有 `child_token = parent_token.create_child()`，并在运行期间注册到 `parent._active_children`。
  - 父代理调用 `agent.interrupt(...)` 或 `agent.close()` 时，会立即向所有活跃子代理扇出 `hard_cancel=True`，同时子代理的 `context_engine` 也通过 `clone_for_agent(interrupt_token=child_token)` 绑定到子令牌，确保 `child_timeout_seconds` 超时或父级取消都能即时打断正在进行的压缩/辅助 LLM 请求与终端命令。
- **子代理终端隔离（`clone_for_subagent`）**：
  - 并发子代理绝不共享父代理可变的 `self.cwd` 或 shell 环境变量快照文件。
  - `DelegationRunner` 调用 `parent.terminal_backend.clone_for_subagent(subagent_id)` 为每个子代理生成独立句柄，拥有独立的工作目录副本、独立 `hermes-snap-<task_id>-<hex>.sh` 快照路径与独立 `ForegroundTracker`。子代理退出清理时只终止自身前台命令和临时目录，绝不影响父代理或其他并发子代理。
- **后台进程交接（`handoff`）与防孤儿清理**：
  - 若子代理在共享的 `ProcessRegistry` 中启动了标记 `persist_on_release=True` 的长驻后台服务（如本地测试服务器），子代理正常结束前会通过 `_handoff_child_processes()` 调用 `registry.handoff(...)` 将其 `owner_task_id` 原子转移给父代理，并将进程 ID 写入 `handed_off_processes`。
  - 随后的 `finally` 块调用 `parent.process_registry.cleanup(task_id=subagent_id, include_persisted=not handoff_completed)`：
    - 正常完成时：清理子代理未交接的临时后台进程，保留已成功交接给父代理的进程。
    - 子代理异常崩溃且未完成交接时：`include_persisted=True`，强制清理该子代理名下的全部后台进程，保证零孤儿进程泄漏。

### 1.6 自定义 `DelegationProvider` 实现指南

企业平台通常需要根据任务标签、成本分级或合规域，动态把不同子任务路由到不同模型、工具集或超时预算，并向模型暴露自定义的每任务 Schema 字段（例如 `tier` 或 `domain`）。只需继承 `DelegationProvider` 并注入到 `AIAgent`：

- **必须实现**：`name` 属性与 `resolve_route(task, config) -> DelegationRoute`（遇到不合法参数时抛出 `DelegationRouteError`，错误消息会安全地返回给父模型）。
- **可选覆写**：
  - `extra_task_schema_params(config)`：返回合并进 `delegate_task.parameters.tasks.items.properties` 的额外 JSON Schema 字段。
  - `description(config)`：返回追加到 `delegate_task` 工具描述中的确定性说明。
- **重要约束**：
  - `extra_task_schema_params` 与 `description` 对同一 `DelegationConfig` 必须是**确定性的**（保证系统提示词与工具 Schema 字节级稳定，不破坏 Prompt Cache）。
  - 禁止覆写 `RESERVED_TASK_PARAMETERS` 中的保留字段（`goal`、`context`、`index`、`output_schema`、`images`、`group`、`role`、`toolsets`、`provider`、`model`、`base_url`、`api_key`、`api_mode`），系统会自动忽略并记录告警。

```python
from collections.abc import Mapping
from typing import Any

from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    DelegationConfig,
    DelegationProvider,
    ProviderConfig,
)
from hermes_core.runtime.protocols import DelegationRoute, DelegationRouteError


class TieredDelegationProvider(DelegationProvider):
    """按任务成本档位动态路由子代理模型、工具集与超时预算。"""

    def __init__(self, fast_provider: ProviderConfig, deep_provider: ProviderConfig) -> None:
        self._fast = fast_provider
        self._deep = deep_provider

    @property
    def name(self) -> str:
        return "tiered-enterprise-router"

    def extra_task_schema_params(self, config: DelegationConfig) -> dict[str, dict[str, Any]]:
        return {
            "tier": {
                "type": "string",
                "enum": ["fast", "deep"],
                "default": "fast",
                "description": "选择路由档位：'fast' 用于快速检索/摘要，'deep' 用于复杂推理/代码审计。",
            }
        }

    def description(self, config: DelegationConfig) -> str:
        return "使用 tier='fast' 处理并行信息收集；仅对高复杂度分析任务指定 tier='deep'。"

    def resolve_route(
        self,
        task: Mapping[str, Any],
        config: DelegationConfig,
    ) -> DelegationRoute:
        tier = str(task.get("tier") or "fast").strip().lower()
        if tier == "fast":
            return DelegationRoute(
                provider=self._fast,
                toolsets=("file", "search"),
                max_iterations=min(15, config.child_max_iterations),
                timeout_seconds=min(90.0, config.child_timeout_seconds),
                label="fast-worker",
            )
        if tier == "deep":
            return DelegationRoute(
                provider=self._deep,
                reasoning_effort="high",
                max_iterations=config.child_max_iterations,
                timeout_seconds=config.child_timeout_seconds,
                label="deep-analyst",
            )
        raise DelegationRouteError(f"不支持的 tier 值: {tier!r}（仅支持 'fast' 或 'deep'）")


# 装配到 AIAgent
fast_route = ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="gpt-4.1-mini", api_key="sk-...")
deep_route = ProviderConfig(api_mode=ApiMode.ANTHROPIC, model="claude-sonnet-4-5", api_key="sk-ant-...")

agent = AIAgent(
    AgentConfig(
        provider=deep_route,
        workspace_dir="/srv/workspace/project-a",
        delegation=DelegationConfig(enabled=True, max_concurrent_children=3),
    ),
    delegation_provider=TieredDelegationProvider(fast_route, deep_route),
)
```

---

## 第二部分：终端执行与可插拔企业沙箱（`hermes_core.terminal_backends`）

`hermes-core` 的终端层采用“**开箱即用的安全本地执行 + 可插拔企业沙箱工厂**”架构：核心包内置经过全面安全加固的 `LocalTerminalBackend` 和每实例 `ProcessRegistry`，同时通过 `TerminalBackend` ABC 与 `TerminalBackendFactory` 让企业宿主按需接入 Kubernetes Pod、Firecracker MicroVM、Kata Containers 或内部远程执行网关。

### 2.1 `TerminalBackend` 抽象契约与 `CommandResult`

所有终端后端均继承自 `hermes_core.terminal_backends.base.TerminalBackend`（结构化满足 `hermes_core.runtime.protocols.TerminalBackend` 协议）：

| 成员 | 类型 / 签名 | 职责与安全契约 |
| :--- | :--- | :--- |
| `name` | `@property -> str` | 短名称标识（如 `"local"`、`"k8s"`、`"microvm"`）。 |
| `is_local` | `bool = False` | 标识命令是否直接在当前宿主机 OS 执行。非本地后端应保持 `False`。 |
| `uses_host_filesystem` | `bool = False` | 标识命令是否直接读写宿主机文件系统。 |
| `is_ephemeral_sandbox` | `bool = False` | **关键安全标记**：仅当后端是**隔离且阅后即焚的临时沙箱**（如一次性 K8s Pod / MicroVM）时才设为 `True`。`terminal` 工具会将其作为 `is_sandboxed` 传给 `ApprovalGate`；切勿在宿主机或持久化生产主机上设为 `True`！ |
| `cleanup_stops_processes` | `bool = True` | 后端 `cleanup()` 销毁环境时是否同时终止其内部后台进程（供 `ProcessRegistry.settle_env_closed()` 结算状态）。 |
| `execute(...)` | `execute(command, *, cwd=None, timeout=None, env=None, interrupt_token=None, max_output_chars=None, stdin_data=None, ...) -> CommandResult` | 前台执行命令，内置 CWD 追踪、有界 40/60 截断、超时终止与 `InterruptToken` 协作取消。 |
| `start_background(...)` | `start_background(command, *, cwd=None, env=None, use_pty=False, owner_task_id="", session_key="", notify_on_complete=False, persist_on_release=False) -> BackgroundProcessHandle` | 启动后台命令并注册到实例绑定的 `ProcessRegistry`。 |
| `clone_for_subagent(task_id)` | `clone_for_subagent(task_id: str) -> TerminalBackend` | 为并发子代理返回独立句柄（独立 `cwd` 与环境变量快照路径，不修改父实例，且子句柄 `cleanup()` 不销毁父级共享沙箱或 `ProcessRegistry`）。 |
| `cleanup()` | `cleanup() -> None` | 终止所有在途前台命令，释放实例独占资源（临时目录、沙箱容器/Pod、自有 `ProcessRegistry`）。支持上下文管理器 `with backend:`。 |
| `_run_bash(...)` | `@abstractmethod _run_bash(cmd_string, *, login=False, timeout=120.0, stdin_data=None, env_override=None) -> ProcessHandle` | 子类需实现的核心执行原语，返回满足 `ProcessHandle`（`poll`、`kill`、`wait`、`stdout`、`returncode`）的对象；同步阻塞型 SDK 可用 `ThreadedProcessHandle` 快速适配。 |

`CommandResult` 标准化返回结构：

```python
from hermes_core.runtime.protocols import CommandResult

# 字段清单与默认值
sample = CommandResult(
    stdout="ok\n",
    stderr="",
    output="ok\n",
    exit_code=0,
    timed_out=False,
    interrupted=False,
    truncated=False,
    duration_ms=12.4,
    cwd="/workspace",
)
```

### 2.2 `LocalTerminalBackend` 跨平台安全设计

`LocalTerminalBackend` 支持 **Linux、macOS 与 Windows**，严格遵守零隐式环境读取与最小暴露面原则：

- **跨平台执行与进程组清理**：
  - **POSIX（Linux / macOS）**：通过 `find_bash()` 定位 `bash`，以**非登录 shell**（`bash -c`）运行，避免意外加载宿主机 dotfiles 中的敏感变量；启用 `start_new_session=True` 独立进程组，终止时执行带 PID 复用指纹校验（`get_process_start_time`）的 `SIGTERM -> 宽限等待 -> SIGKILL` 清理，并清扫通过 `setsid` 逃逸的子孙进程。
  - **Windows**：自动适配 Git Bash / MSYS 盘符路径转换（`msys_drive_to_windows`），超过 8,000 字符的脚本自动落盘到私有临时目录执行以规避命令行截断，终止时使用 `taskkill /PID <pid> /T /F` 清理整棵进程树。
  - **交互式后台 PTY**：支持 `use_pty=True`（POSIX 使用 `ptyprocess`，Windows 使用 `pywinpty`），内置 `PtyQueryResponder` 自动响应终端尺寸/光标查询转义序列（防止全屏 TUI 程序假死），并提供 `strip_ansi()` 清理 ECMA-48 控制码。若未安装 PTY 依赖则自动优雅降级为管道模式并记录原因。
- **纯净最小环境变量策略（`build_minimal_env`）**：
  - **永不复制宿主机 `os.environ`**（全库唯一获批的宿主读取仅限 `local.py` 中用于查找可执行文件的最小 `PATH` 解析），确保宿主 API Key、云凭证、虚拟环境标记（`VIRTUAL_ENV`、`PYTHONPATH` 等）绝不泄漏到子命令。
  - **默认隔离 `HOME`**：POSIX 下默认将子进程 `HOME` 设为当前工作区 `cwd`（若 `cwd` 恰好等于真实宿主家目录，则自动回退到私有临时目录），防止命令探测宿主真实 `~/.ssh`、`~/.aws` 等目录；仅当显式配置 `TerminalConfig(allow_host_home=True)` 时才暴露宿主家目录。
  - **敏感变量自动脱敏（`scrub_sensitive_env`）**：`build_minimal_env(..., scrub_secrets=True)` 默认过滤 `SENSITIVE_ENV_NAMES` 及编号变体（如 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`AWS_SECRET_ACCESS_KEY`、`GITHUB_TOKEN` 等），除非调用方通过 `allow_sensitive_env` 显式放行。
  - **零密钥入参（`preserve_env_names`）**：快照恢复时通过 shell 变量间接保留显式环境变量，避免任何密钥明文出现在 `bash -c` 的进程命令行（`ps`）或快照文件中。
- **40/60 首尾有界截断与零 `FD_SETSIZE` 限制**：
  - `BoundedOutputCollector` 采用 **40% 头部 + 截断提示 + 60% 尾部**（`HEAD_RATIO = 0.4`）策略，严格将输出控制在 `TerminalConfig.max_output_chars`（默认 `50,000`）以内，并在进入窗口前剥离内部 CWD/PIPESTATUS 控制标记。
  - `drain_process_streams` 在 POSIX 下使用 `selectors.DefaultSelector`（epoll/kqueue，不受 `select()` 1024 FD 上限限制），配合 `drain_stop` 事件在超时或 `InterruptToken` 触发时立即唤醒退出并干净关闭管道与 `stdin_thread`。

### 2.3 每实例 `ProcessRegistry` 与父进程优先清理

`ProcessRegistry` 是**严格每实例隔离且线程安全**的后台进程注册表（零进程级全局单例），遵循全局锁序 `self._lock -> session._lock` 以杜绝死锁。

#### 核心 API 一览

| 方法 | 说明 |
| :--- | :--- |
| `spawn_local(command, *, cwd=None, task_id="", owner_task_id="", env_vars=None, use_pty=False, persist_on_release=False, notify_on_complete=False, allow_host_home=False)` | 使用最小隔离环境启动本地后台进程（管道或 PTY），返回 `ProcessSession`。 |
| `adopt_local(proc, *, command, cwd=None, task_id="", owner_task_id="", ...)` | 接管已启动的 `subprocess.Popen` 纳入统一追踪与清理。 |
| `spawn_via_env(env, command, *, cwd=None, task_id="", owner_task_id="", env_vars=None, persist_on_release=False)` | 在非本地沙箱后端内部通过 `nohup` 封装启动后台进程，并采用增量字节偏移协议（`log_delta_command`）轮询日志与退出码。 |
| `poll(session_id, *, acknowledge=False, caller_task_id=None, allowed_owner_ids=None)` | 查询运行状态、PID、运行时长与尾部预览。 |
| `read_log(session_id, *, offset=None, limit=200, caller_task_id=None, allowed_owner_ids=None)` | 读取滚筒环形缓冲（默认上限 `200,000` 字符）中的指定行区间或尾部日志。 |
| `wait(session_id, *, timeout=None, interrupt_token=None, caller_task_id=None, allowed_owner_ids=None)` | 阻塞等待进程退出、超时或 `InterruptToken` 中断。 |
| `write_stdin` / `submit_stdin` / `close_stdin` | 向交互式进程（PTY 或管道）写入原始输入、写入并换行回车，或发送 EOF。 |
| `kill_process(session_id, *, source="process.kill", consume_output=True, caller_task_id=None, allowed_owner_ids=None)` | 执行父进程优先的进程树终止，并运行 `_post_kill_survivors()` 验证无存活子孙进程；在 POSIX 下先通知并 join `_reader_thread` 再关闭 `proc.stdout`（避免与 `FdWaiter` 竞争）。 |
| `transfer_ownership`（别名 `handoff`） | 原子地将运行中进程的 `owner_task_id` 从 `from_owner` 转移到 `to_owner`（用于子代理向父代理交接长驻进程）。 |
| `list_sessions(*, task_id=None, session_key=None, caller_task_id=None, allowed_owner_ids=None)` | 列出当前注册表内符合作用域权限的运行中及近期已退出进程。 |
| `kill_all` / `cleanup(task_id=None, *, include_persisted=True)` | 会话或子代理结束时的批量清理。 |

#### 跨所有者访问隔离（`caller_task_id` / `allowed_owner_ids`）

当父代理与多个子代理共享同一个 `ProcessRegistry` 时，`process_manage` 工具会自动传入 `caller_task_id=ctx.task_id`：

- 无论是完整 `session_id` 还是 `>= 4` 字符的前缀模糊查询，`get()` 都仅在授权所有者集合（`{caller_task_id} | set(allowed_owner_ids)`）内匹配。
- 越权访问其他租户、父代理或兄弟子代理的进程时，统一返回 `{"status": "not_found", ...}`，不暴露任何进程存在性信息。

#### 父进程优先的进程树清理流程（`terminate_host_pid`）

对于 Chromium、Electron、开发服务器、进程监管器等自管理子进程的程序，如果先杀子进程再杀父进程，父进程往往会立即拉起新子进程或留下损坏状态。因此 `ProcessRegistry` 严格保留 Hermes 的**父进程优先（Parent-First）**终止算法：

```mermaid
flowchart TD
    S0["Start terminate_host_pid(pid, expected_start, grace_seconds)"] --> S1{"Host PID start-time fingerprint matches?"}
    S1 -- "No (PID recycled)" --> ABORT["Abort safely without signalling"]
    S1 -- "Yes" --> S2["Snapshot recursive descendants via psutil before signalling"]
    S2 --> S3["Send SIGTERM to parent PID alone"]
    S3 --> S4["Wait up to grace_seconds for parent orderly shutdown"]
    S4 --> S5["Filter surviving snapshotted descendants"]
    S5 --> S6["Send SIGTERM to surviving descendants"]
    S6 --> S7["Wait up to grace_seconds across parent and descendants"]
    S7 --> S8["If parent still alive, re-snapshot late-spawned children"]
    S8 --> S9["Escalate all remaining survivors to SIGKILL"]
    S9 --> S10["Verify zero live survivors via _post_kill_survivors()"]
```

### 2.4 企业沙箱插件实战教程：接入 Kubernetes / MicroVM 后端

`hermes-core` 的 `TerminalBackendFactory` 采用**每实例注册**设计（无全局可变注册表）。内置仅包含 `"local"`；当 `TerminalConfig(backend="k8s")` 等自定义后端名未注册时，`create_terminal_backend` 会抛出清晰的 `ValueError`，指引宿主通过 `factory.register(...)` 注册实现。

以下完整示例演示如何编写一个基于 `kubectl exec`（同理可替换为 Firecracker / Kata / 内部 RPC SDK）的临时沙箱 `TerminalBackend`，读取 `TerminalConfig.backend_options`，启用 `is_ephemeral_sandbox=True`，并安全地与 `AIAgent` 和 `execute_code` 协同工作：

```python
from __future__ import annotations

import contextlib
import subprocess
from collections.abc import Mapping
from typing import Any

from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    ProcessRegistry,
    ProviderConfig,
    TerminalBackendFactory,
    TerminalConfig,
    create_terminal_backend,
)
from hermes_core.terminal_backends.base import (
    ProcessHandle,
    TerminalBackend,
    popen_bash,
    prepend_exports,
)


class KubernetesPodTerminalBackend(TerminalBackend):
    """基于 Kubernetes Pod 的临时隔离沙箱终端后端示例。"""

    # 非本地宿主机、不暴露宿主机文件系统、属于一次性隔离沙箱
    is_local: bool = False
    uses_host_filesystem: bool = False
    is_ephemeral_sandbox: bool = True

    def __init__(
        self,
        config: TerminalConfig,
        *,
        cwd: str | None = None,
        task_id: str | None = None,
        process_registry: ProcessRegistry | None = None,
        _owns_pod: bool = True,
    ) -> None:
        opts = config.backend_options
        self._namespace = str(opts.get("namespace") or "agent-sandboxes")
        self._pod_name = str(opts.get("pod_name") or "").strip()
        if not self._pod_name:
            raise ValueError("TerminalConfig.backend_options 必须提供非空的 'pod_name'")
        self._container = str(opts.get("container") or "runner")
        self._kubeconfig = opts.get("kubeconfig")
        self._kubectl = str(opts.get("kubectl_bin") or "kubectl")
        self._task_id = task_id or ""
        self._owns_pod = _owns_pod
        self._owns_registry = process_registry is None

        super().__init__(
            cwd=cwd or "/workspace",
            timeout=config.timeout_seconds,
            max_output_chars=config.max_output_chars,
            env=config.env,
            persist_env=True,
            process_registry=process_registry,
        )

    @property
    def name(self) -> str:
        return "k8s"

    def _base_kubectl_argv(self) -> list[str]:
        argv = [self._kubectl, "-n", self._namespace]
        if self._kubeconfig:
            argv.extend(["--kubeconfig", str(self._kubeconfig)])
        return argv

    def _run_bash(
        self,
        cmd_string: str,
        *,
        login: bool = False,
        timeout: float = 120.0,
        stdin_data: str | None = None,
        env_override: Mapping[str, str] | None = None,
    ) -> ProcessHandle:
        combined_env = {**self.env, **(dict(env_override) if env_override else {})}
        script = prepend_exports(cmd_string, combined_env) if combined_env else cmd_string
        argv = [
            *self._base_kubectl_argv(),
            "exec",
            *(["-i"] if stdin_data is not None else []),
            self._pod_name,
            "-c",
            self._container,
            "--",
            "bash",
            *(["-l"] if login else []),
            "-c",
            script,
        ]
        return popen_bash(argv, stdin_data=stdin_data)

    def clone_for_subagent(self, task_id: str) -> KubernetesPodTerminalBackend:
        """为并发子代理克隆独立工作目录与快照路径，共享同一 Pod 但不拥有其生命周期。"""
        with self._state_lock:
            parent_cwd = self.cwd
        clone = KubernetesPodTerminalBackend(
            TerminalConfig(
                backend="k8s",
                env=dict(self.env),
                timeout_seconds=self.timeout,
                max_output_chars=self.max_output_chars,
                backend_options={
                    "namespace": self._namespace,
                    "pod_name": self._pod_name,
                    "container": self._container,
                    "kubeconfig": self._kubeconfig,
                    "kubectl_bin": self._kubectl,
                },
            ),
            cwd=parent_cwd,
            task_id=task_id,
            process_registry=self._process_registry,
            _owns_pod=False,
        )
        clone._owns_registry = False
        clone._apply_session_id(self._make_clone_session_id(task_id))
        return clone

    def cleanup(self) -> None:
        self._foreground.kill_all(self._kill_process, self._force_kill_process, close=True)
        if not self._owns_pod:
            return
        if self._process_registry is not None:
            self._process_registry.settle_env_closed(self)
            if self._owns_registry:
                self._process_registry.cleanup()
        # 销毁一次性沙箱 Pod（实际生产环境可改用 Kubernetes Python Client 异步回收）
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [*self._base_kubectl_argv(), "delete", "pod", self._pod_name, "--ignore-not-found=true"],
                capture_output=True,
                timeout=15.0,
                check=False,
            )


# 1. 注册到每实例 TerminalBackendFactory
factory = TerminalBackendFactory()
factory.register(
    "k8s",
    lambda cfg, reg, *, cwd=None, task_id=None, **kw: KubernetesPodTerminalBackend(
        cfg,
        cwd=cwd,
        task_id=task_id,
        process_registry=reg,
    ),
)

# 2. 通过 TerminalConfig.backend_options 注入沙箱参数并构造实例
term_cfg = TerminalConfig(
    backend="k8s",
    timeout_seconds=60.0,
    allow_host_code_execution=False,  # 默认即为 False：禁止非本地沙箱绕过并在宿主机运行 execute_code
    backend_options={
        "namespace": "tenant-acme-sandboxes",
        "pod_name": "hermes-sandbox-sess-001",
        "container": "runner",
    },
)
registry = ProcessRegistry(daemon_term_grace_seconds=3.0)
k8s_backend = create_terminal_backend(
    term_cfg,
    process_registry=registry,
    cwd="/workspace",
    task_id="sess-001",
    factory=factory,
)

# 3. 注入到 AIAgent
agent = AIAgent(
    AgentConfig(
        provider=ProviderConfig(
            api_mode=ApiMode.CHAT_COMPLETIONS,
            model="gpt-4.1",
            api_key="sk-...",
        ),
        workspace_dir="/workspace",
        terminal=term_cfg,
        approval=ApprovalConfig(mode="ask"),
    ),
    terminal_backend=k8s_backend,
    process_registry=registry,
)
```

#### 安全注意事项：`execute_code` 与 `allow_host_code_execution`

内置的 `execute_code` 工具会在当前宿主进程所在机器拉起独立 Python 子进程并通过本地 UDS/TCP RPC 桥接有限工具。为了防止启用远程/容器沙箱后出现“**沙箱逃逸回宿主机**”的安全漏洞：

- 当检测到活跃的 `terminal_backend` 为非本地后端（`is_local is False` 或 `backend != "local"`）时，`execute_code` **默认拒绝执行**，并返回明确错误提示。
- 仅当业务架构确认宿主机本身已处于强隔离沙箱（例如整个 `AIAgent` 进程运行在独立 MicroVM/Pod 内部）时，才显式设置 `TerminalConfig(allow_host_code_execution=True)` 放行。

---

## 第三部分：本地桌面办公 Harness 完整示例

仓库提供了可直接离线运行的完整桌面端参考实现：[examples/local_office_harness.py](../examples/local_office_harness.py)。该示例无需任何 API Key 或外网连接，即可完整演练：

1. 工作区隔离的 `LocalTerminalBackend`（`allow_host_home=False`）+ 每实例 `ProcessRegistry`；
2. WAL + FTS5 全文检索的 `SQLiteSessionStore` 与本地可写 `DirectorySkillSource`；
3. `ApprovalConfig(mode="smart")` 搭配 `auxiliary_providers={"smart_approval": ...}`（自动审批安全缓存清理，高风险删除自动升级到人类 `approval_handler`）；
4. 会话中热更新 `agent.reconfigure(...)`（在线切换主模型与审批模式 `smart -> ask`，同时保持对话历史连续与系统提示词字节级稳定以保护 Prompt Cache）；
5. 退出 `with AIAgent(...)` 时自动触发 `SkillCurator`（`min_tool_calls=1`）经 `curator_review_handler` 审核后将沉淀技能原子写入 `SKILL.md` 并由 `DirectorySkillSource` 重新加载验证。

运行方式：

```bash
uv run python examples/local_office_harness.py
```
