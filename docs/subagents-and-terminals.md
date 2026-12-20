# 子代理委托、终端与后台进程

[文档索引](./index.md) · [配置参考](./configuration.md) · [审批与脱敏](./security-and-approval.md) · [工具与 MCP](./tools-and-mcp.md) · [单机多进程](./local-sqlite-workers.md)

`delegate_task` 适合把有独立输入、可验证结果的工作交给子代理。每个子代理有自己的会话和工具集合，父子共用迭代预算、会话存储和后台进程注册表。宿主需要单独决定哪些任务可以并行写入、在哪台机器上执行以及谁负责资源回收。

## 1. 派发任务

### 1.1 从一次工具调用到子任务结果

[delegate_task 工具](../hermes_core/tools/builtin/delegate.py) 属于 `delegation` 工具集。模型通常传入 `tasks` 数组，每项至少包含非空的 `goal`，按需附加 `context`、`role`、`toolsets`、`max_iterations` 和 `output_schema`。单任务也兼容顶层 `goal`。自定义路由字段放在 `tasks` 元素内。

父会话历史不会自动复制到子任务提示词。把目标、路径、约束和需要返回的证据写到 `goal` 和 `context`。共享的 `SessionStore`、`SkillSource` 及父配置仍可能提供额外信息，涉及不同权限的任务应采用独立的资源视图。

```mermaid
flowchart TD
    P["父 Agent 发起 delegate_task"] --> V["检查批大小、深度与预算"]
    V --> R["按任务解析 DelegationRoute"]
    R --> T["裁剪工具、建立子会话和中断令牌"]
    T --> S["父回合发出 SUBAGENT_START"]
    S --> C["子 Agent 执行回合"]
    C --> J{"需要校正且预算充足？"}
    J -->|是| K["同一子会话最多再请求一次"]
    J -->|否| H["尝试交接待保留的后台进程"]
    K --> H
    H --> E["清理资源并发出 SUBAGENT_END"]
    E --> F["按 task_index 汇总 results"]
```

[DelegationRunner](../hermes_core/agent/subagents.py) 在单任务时直接执行。多任务通过 `ThreadPoolExecutor` 并发运行，每项复制当前 `contextvars`。批量结果按输入顺序排列。父回合发出的子任务开始和结束事件包含 `subagent_id`、`task_index` 和父级 `turn_id`。路由阶段已被拒绝的任务可能没有开始事件，最终状态以 `results` 为准。

### 1.2 委托配置

| `DelegationConfig` 字段 | 默认值 | 实际约束 |
| --- | --- | --- |
| `enabled` | `True` | 关闭后，Agent 不提供可用的委托处理器 |
| `max_concurrent_children` | `3` | 每次调用的批大小上限。超限直接拒绝，宿主可拆分任务。工具 Schema 同步设置 `tasks.maxItems` |
| `max_spawn_depth` | `2` | 根代理深度为 0。设为 0 可禁止委托，设为 1 只允许第一层 |
| `child_timeout_seconds` | `300.0` | 每项默认计时秒数。定时器触发子令牌硬取消，执行结束时间取决于处理器响应取消的能力 |
| `child_max_iterations` | `50` | 限制子任务局部预算。任务或路由指定的更小上限也生效 |
| `orchestrator_enabled` | `False` | 允许请求能继续委托的编排角色。嵌套还受深度、工具集合和共享预算限制 |
| `inherit_mcp_toolsets` | `False` | 默认去掉 `mcp` 和 `mcp-*` 工具。开启后仅能复用符合范围的已注册工具，不启动新的 MCP 连接 |
| `child_provider` | `None` | 默认使用父模型配置。可以指定子模型，也可以让路由器按任务选择 |

`max_concurrent_children` 约束单次委托。多个根 Agent、不同层级和不同进程可能同时产生更多任务。平台总并发与费用限额由宿主另行控制。

### 1.3 角色与资源共享

- `leaf` 是默认角色，移除 `delegate_task`、`clarify` 和 `memory`。子代理没有用户澄清处理器，也不注入父级长期记忆。
- 请求 `role="orchestrator"` 时，工具入口先检查 `orchestrator_enabled`。若未开启则拒绝该请求。已开启但子任务达到深度上限时，执行角色降为 `leaf`。允许继续委托的子代理同样移除 `clarify` 和 `memory`。
- 路由给出非空 `toolsets` 时优先使用路由集合，否则读取任务中的工具集。非空请求与父级已启用工具取交集，再移除不允许继承的项。**省略工具集或给空列表时，会沿用父级允许的范围再裁剪。** 若要限制能力，应在父级注册表和路由中明确选取工具。
- 子级克隆 `ToolRegistry` 与 `HookRegistry`，注册项会裁剪，处理器对象仍可能共享。与父配置相同的路由还可能复用父模型客户端。注入的对象需支持并发访问。
- 子会话 ID 采用 `父会话ID:子任务ID` 的形式，`parent_session_id` 指向父会话。共享的技能库、文件目录和外部系统不会自动复制。内置写入工具的事务锁在注册表及其克隆之间共享，外部写入与独立进程仍由宿主协调。
- 内置压缩器按子模型的协议和窗口运行，并使用子会话自己的辅助客户端。任务退出时释放自建客户端，借用的父级资源归原所有者管理。

### 1.4 预算、中断与结构化输出

`ScopedIterationBudget` 的剩余额度取子任务局部余额与父级余额中的较小值。每次消费或退还同时更新两侧计数。父预算已耗尽时拒绝新任务。迭代预算计量模型循环的进度，费用核对还要参考实际 `usage`、重试、辅助调用和子任务记录。

`agent.interrupt(reason, hard_cancel=True)` 会把取消信号传递给当前回合及活动子任务。`close()` 和 `aclose()` 在回合运行中关闭接收入口并触发取消，由活动回合退出时释放资源。宿主在移交工作区或关闭外部客户端前应确认正在运行的请求已经结束。

传入非空 `output_schema` 后，SDK 在子任务提示词末尾加入 JSON 输出约束。`validate_output` 按顺序尝试完整 JSON、由后向前的围栏代码块、最外层对象或数组。正常路径使用 `jsonschema.Draft7Validator`，导入或验证器异常时回退到支持部分规则的标准库实现。宿主宜先校验自己提供的 Schema。

| 结果 | 如何处理 |
| --- | --- |
| 首次即符合 | `schema_valid=True`。读取 `parsed_output`，JSON 的 `null` 可能对应字段缺省 |
| 首次不符且预算充足 | 在同一子会话中带上校验错误，最多再调用一次。用量和调用次数计入子结果 |
| 校正成功 | `correction_status="corrected"` 并返回有效结果 |
| 校正请求完成，格式仍不符 | 可出现 `status="completed"`、`schema_valid=False` 和 `correction_status="invalid"`。查看 `schema_errors`，`summary` 优先保留最后一段非空文本 |
| 无可用预算 | `status="failed"`，`correction_status="budget_exhausted"`。跳过校正并保留首答 |
| 校正请求失败 | `error` 保留原因，`correction_status` 标明失败类型。超时与中断按执行状态另行报告 |

汇总对象的 `success` 和 `partial_success` 依据各子任务的运行状态计算。消费结构化结果时同时检查 `status` 与 `schema_valid`。`results` 各项包含 `task_index`、`subagent_id`、`goal`、`role`、`depth`、`summary`、`iterations_used` 和 `duration_ms`。根据执行情况还会附上 `usage`、`error`、`handed_off_processes` 等字段。状态可取 `completed`、`failed`、`interrupted`、`timed_out`、`rejected`。

下面直接用本地模型替身驱动 `DelegationRunner`，让首答格式错误、第二次校正成功。示例没有外部请求。

```python
from hermes_core import AIAgent, AgentConfig, DelegationConfig, LLMClient, LLMResponse, ProviderConfig, ToolRegistry
from hermes_core.agent.subagents import DelegationRunner


class ScriptedClient(LLMClient):
    model = "fixture"
    api_mode = "chat_completions"
    provider_name = "offline"

    def __init__(self):
        self.answers = iter(["请校正格式", '{"count": 2}'])

    def complete(self, messages, **options):
        return LLMResponse(content=next(self.answers), finish_reason="stop")


config = AgentConfig(
    provider=ProviderConfig(model="fixture", max_retries=0),
    max_iterations=3,
    delegation=DelegationConfig(child_max_iterations=2),
)
schema = {
    "type": "object",
    "required": ["count"],
    "properties": {"count": {"type": "integer"}},
}
with AIAgent(config, llm_client=ScriptedClient(), tool_registry=ToolRegistry()) as parent:
    batch = DelegationRunner(parent)([{"goal": "返回条目数量", "output_schema": schema}])
    item = batch["results"][0]
    assert item["status"] == "completed" and item["schema_valid"]
    assert item["correction_status"] == "corrected"
    assert item["parsed_output"]["count"] == 2
    assert parent.iteration_budget.used == 2
```

### 1.5 自定义路由

实现 `DelegationProvider.name` 和 `resolve_route(task, config)`。无法接受任务时抛出 `DelegationRouteError`，错误信息会反馈给父模型。路由可覆盖 `provider`、`model`、`reasoning_effort`、`toolsets`、`max_iterations`、`timeout_seconds`。需要严格限制时由路由器主动裁剪超时时间。返回 `label` 或 `metadata` 不会自动改变权限。

`extra_task_schema_params` 和 `description` 可以扩展任务参数与说明。相同配置应生成相同描述。SDK 会忽略与 [RESERVED_TASK_PARAMETERS](../hermes_core/runtime/protocols.py) 冲突的参数。建议只让模型填写受限的业务枚举，由宿主解析为预先批准的路由。

```python
from hermes_core import AIAgent, AgentConfig, DelegationConfig, DelegationProvider, ProviderConfig
from hermes_core.runtime import DelegationRoute, DelegationRouteError


class ReportRouter(DelegationProvider):
    name = "reports"

    def extra_task_schema_params(self, config):
        return {"tier": {"type": "string", "enum": ["brief", "full"]}}

    def description(self, config):
        return "在 tasks 元素中用 tier 指定简报或完整报告。"

    def resolve_route(self, task, config):
        tier = task.get("tier", "brief")
        if tier not in {"brief", "full"}:
            raise DelegationRouteError("不支持的报告类型")
        brief = tier == "brief"
        return DelegationRoute(
            model="summary-model" if brief else "analysis-model",
            toolsets=("todo",),
            max_iterations=min(8 if brief else 20, config.child_max_iterations),
            timeout_seconds=min(90.0, config.child_timeout_seconds),
        )


router = ReportRouter()
policy = DelegationConfig(max_concurrent_children=2)
config = AgentConfig(
    provider=ProviderConfig(model="primary"),
    enabled_toolsets=("todo", "delegation"),
    delegation=policy,
)
with AIAgent(config, delegation_provider=router) as agent:
    assert "delegate_task" in agent.enabled_tool_names
    assert router.resolve_route({"tier": "brief"}, policy).max_iterations == 8
```

## 2. 终端执行

### 2.1 选择执行位置

| 操作 | 执行位置与边界 |
| --- | --- |
| `terminal` | 当前终端后端。SDK 只内置 `local`，自定义后端通过工厂创建并注入 |
| `process_manage` | 查询或操作本进程内的 `ProcessRegistry`。远程执行还需要后端正确实现远端进程管理 |
| `read_file`、`write_file`、`patch`、`search_files` | 访问运行 SDK 的主机文件系统，使用显式工作区根目录做路径限制 |
| `execute_code` | 在 SDK 所在机器启动 Python 子进程。检测到非本地终端时默认拒绝。`allow_host_code_execution=True` 会允许进入宿主执行审批流程 |

仅替换终端不会将文件工具、技能目录或 Python 子进程迁入远端。云端应用可移除不需要的本地工具，并为远程文件访问注册对应的业务工具。`TerminalBackend.execute` 是低层执行接口，直接调用时由宿主完成授权。使用内置 `terminal` 工具时会经过 [ApprovalGate](./security-and-approval.md)。

### 2.2 本地前台命令

`TerminalConfig` 默认后端为 `local`，`timeout_seconds=120.0`，`max_output_chars=50000`，`daemon_term_grace_seconds=5.0`，`allow_host_home=False`，`allow_host_code_execution=False`。`env` 和 `backend_options` 默认空字典。通过 `terminal` 工具显式传入的前台 `timeout` 上限为 1800 秒。

```python
from tempfile import TemporaryDirectory
from hermes_core import LocalTerminalBackend, TerminalConfig

with TemporaryDirectory() as workspace:
    config = TerminalConfig(env={"REPORT_FORMAT": "csv"}, timeout_seconds=5)
    with LocalTerminalBackend(config, cwd=workspace) as terminal:
        result = terminal.execute('printf "%s" "$REPORT_FORMAT"')
        assert result.exit_code == 0 and result.output.strip() == "csv"
        assert not result.timed_out and not result.interrupted
```

`CommandResult` 提供 `stdout`、`stderr`、`output`、`exit_code`、`timed_out`、`interrupted`、`truncated`、`duration_ms` 与 `cwd`。调用方应同时检查退出码、超时、中断和截断标志，避免把部分输出当作完整结果。

- 本地前台命令通过非登录 Bash 执行。后端可跟踪工作目录及导出的环境变量，默认启用环境快照。`clone_for_subagent` 创建独立的目录状态和快照路径，物理目录仍可能共享。
- `build_minimal_env` 构造子进程基础环境。POSIX 默认将 `HOME` 指向工作目录，在缺少工作目录或其指向宿主家目录时使用临时目录。随后合并宿主注入的环境变量与单次覆盖，按键名筛除已知敏感项。执行器查找可执行程序会读取 `PATH`。这些设置不会限制 OS 账户的实际权限。
- 本地前后台命令均合并 `TerminalConfig.env` 和单次 `env`，同名变量以单次覆盖为准。后台进程单独启动，不依赖前台 Shell 上一次的导出状态。
- `BoundedOutputCollector` 按约 40% 头部与 60% 尾部保留文本。POSIX 下通过选择器排空管道。Windows 路径支持 Git Bash / MSYS 盘符转换和长命令暂存。

### 2.3 后台进程的所有权

`terminal(background=True)` 返回的 `session_id` 指向后台进程。模型通过 `process_manage` 调用 `list`、`poll`、`log`、`wait`、`write`、`submit`、`close`、`handoff` 或 `kill`。其中 `close` 关闭标准输入，结束进程使用 `kill`。

下例在临时目录中启动一个本地短任务，按所有者等到结束。`ProcessRegistry` 负责退出时清理残留任务。

```python
from tempfile import TemporaryDirectory
from hermes_core import ProcessRegistry

with TemporaryDirectory() as workspace, ProcessRegistry() as registry:
    job = registry.spawn_local(
        "printf ready",
        cwd=workspace,
        task_id="report",
        owner_task_id="report",
        session_key="chat-01",
    )
    assert registry.get(job.id, caller_task_id="other") is None
    result = registry.wait(job.id, caller_task_id="report", timeout=5)
    assert result["status"] == "exited" and result["output"].strip() == "ready"
```

| API | 操作要点 |
| --- | --- |
| `spawn_local` / `adopt_local` | 启动本地进程或接管已有 `Popen`。普通后台管道的输入默认关闭，交互任务可使用 `use_pty=True`。工具参数名为 `pty`，不可用时检查 `pty_fallback` |
| `spawn_via_env` | 通过远程后端的 `execute` 启动 Bash 后台包装命令，并轮询日志、PID 和退出码。后端需要匹配的 Shell 与临时目录能力 |
| `get` / `poll` / `list_sessions` | 按完整进程 ID 查询，也支持 `proc_` 后至少 4 字符的唯一前缀。查询时传 `caller_task_id`，可用 `allowed_owner_ids` 扩充授权集合。两者均未传入时不做所有者过滤 |
| `read_log` / `wait` | 默认读取末尾 200 行。默认输出缓冲 200,000 字符，等待上限默认 180 秒。等待超时或中断时进程可能仍在运行 |
| `write_stdin` / `submit_stdin` / `close_stdin` | 分别写入文本、提交一行、结束输入。需底层进程具备交互通道 |
| `transfer_ownership` / `handoff` | 校验 `from_owner`，转交给 `to_owner`，可同步设置任务和会话标识。适用于运行中的任务 |
| `kill_process` / `kill_all` / `cleanup` | 结束指定进程、批量结束或进行生命周期清理。`cleanup(task_id=None, include_persisted=True)` 默认包含标记为保留的进程 |

`ProcessRegistry` 默认 `max_processes=64`、`finished_ttl_seconds=1800`。近期完成记录会按容量及时间清理。需要长期审计的任务要把最终状态和必要日志交给宿主存储。

子任务结束时，运行器尝试把仍在运行且标记 `persist_on_release=True` 的进程交接给父任务，并在 `handed_off_processes` 中报告已交接的 ID。清理按子任务所有者过滤。若在完成交接前发生异常，清理也会包含标记保留的进程。交接不会把进程表写入 SQLite，另一 Worker 不能凭对话 ID 直接控制这些进程。

### 2.4 进程树回收

本地后台清理使用 [terminate_host_pid](../hermes_core/terminal_backends/process_registry.py)。在 POSIX 上，能核对启动时间时先排除 PID 复用。随后通过 `psutil` 获取后代快照，先通知父进程退出，等待宽限期，再向尚存的后代发送终止信号。仍未退出时再检查后代并强制终止。Windows 使用 `taskkill` 并有备用终止路径。前台命令由后端维护的 `ForegroundTracker` 和平台进程组逻辑负责。

权限不足、连接中断或自定义进程实现可能影响回收。宿主应核对 `kill_process` 的结果和后端状态。给 Agent 外部注入的后端和进程表由宿主关闭。先等在途命令退出，再按资源依赖顺序清理。

## 3. 接入自定义终端

`hermes_core.TerminalBackend` 是结构协议。希望沿用内置命令封装和进程处理时，从 `hermes_core.terminal_backends` 导入同名抽象基类。子类需要实现 `name`、`_run_bash` 和 `cleanup`。如果直接覆盖 `execute`，也要实现抽象方法。基类的 `clone_for_subagent` 默认返回当前对象，包含可变工作目录、会话或连接状态的后端应自行克隆。

下例使用只返回固定结果的离线后端，演示工厂注册与所有权。它不会启动容器或执行真实命令。

```python
from hermes_core import (
    AIAgent, AgentConfig, CommandResult, ProcessRegistry, ProviderConfig,
    TerminalBackendFactory, TerminalConfig, create_terminal_backend,
)
from hermes_core.terminal_backends import TerminalBackend


class DemoBackend(TerminalBackend):
    name = "demo"
    is_local = False
    uses_host_filesystem = False
    is_ephemeral_sandbox = False

    def __init__(self, config, registry, *, cwd=None, task_id=None):
        super().__init__(
            cwd=cwd or "/workspace", timeout=config.timeout_seconds,
            max_output_chars=config.max_output_chars, env=config.env,
            process_registry=registry, persist_env=False,
        )
        self.config = config
        self.registry = registry
        self.target = config.backend_options["target"]
        self.closed = False

    def execute(self, command, **kwargs):
        if self.closed:
            raise RuntimeError("后端已关闭")
        if command != "status":
            raise ValueError("示例仅支持 status")
        return CommandResult(output=self.target, cwd=self.cwd)

    def _run_bash(self, cmd_string, **kwargs):
        raise NotImplementedError("示例不提供 Shell")

    def start_background(self, command, **kwargs):
        raise NotImplementedError("示例不支持后台任务")

    def clone_for_subagent(self, task_id):
        return DemoBackend(self.config, self.registry, cwd=self.cwd, task_id=task_id)

    def cleanup(self):
        self.closed = True


factory = TerminalBackendFactory()
factory.register("demo", DemoBackend)
cfg = TerminalConfig(backend="demo", backend_options={"target": "test-runner"})
with ProcessRegistry() as registry, create_terminal_backend(
    cfg, registry, factory=factory, task_id="job-1"
) as backend:
    config = AgentConfig(provider=ProviderConfig(model="offline"), terminal=cfg, enabled_toolsets=("terminal",))
    with AIAgent(config, terminal_backend=backend, process_registry=registry) as agent:
        assert agent.terminal_backend.execute("status").output == "test-runner"
    assert not backend.closed
assert backend.closed
```

`TerminalBackendFactory.register` 只作用于当前工厂。`factory.create` 和 `create_terminal_backend(..., factory=factory)` 将配置、进程表及可接受的 `cwd`、`task_id` 传给构造器。`custom_backends` 可提供单次覆盖。自行创建并通过 `terminal_backend=...` 注入实例，避免让 Agent 在默认工厂中查找未注册名称。

接入 Kubernetes、MicroVM 或内部执行服务时，宿主实现以下行为并在目标环境验收。

1. 依据已认证的租户与任务身份分配执行目标，限制网络、挂载卷、凭据、CPU、内存和磁盘用量。
2. `is_local` 表示是否在宿主执行，`uses_host_filesystem` 描述文件系统关系。只有确定环境已隔离且可销毁才设置 `is_ephemeral_sandbox=True`，这个标志会参与命令审批判定。
3. 传递工作目录、环境与超时，转发中断并核对远端任务退出。直接覆盖 `execute` 时自行实现输出上限和错误映射。使用 `_run_bash` 时返回满足 `ProcessHandle` 的对象，提供 `poll`、`kill`、`wait`、`stdout` 和 `returncode`。
4. 区分资源拥有者和借用者。子代理只释放自己的句柄，实际执行环境由拥有者回收。远程服务异常时由宿主补偿清理，进程失联后先确认旧工作已经停止。

## 4. 离线验收

- [本地办公示例](../examples/local_office_harness.py) 使用本地终端、临时工作区、SQLite、审批回调和技能蒸馏。
- [云端多租户示例](../examples/cloud_multitenant_harness.py) 使用模拟 Kubernetes 后端，展示租户存储、工具注册和审计流程。需要另行验证真实集群接入。
- [生命周期回归](../tests/test_lifecycle_regressions.py) 覆盖委托事件、子模型窗口与校正预算。[终端回归](../tests/test_terminal.py) 和 [工具回归](../tests/test_tool_regressions.py) 覆盖所有者、进程树回收、本地环境变量及文件写入。

```bash
uv run --frozen python examples/local_office_harness.py
uv run --frozen python examples/cloud_multitenant_harness.py
```
