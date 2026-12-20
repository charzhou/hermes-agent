# 审批、工作区与密钥脱敏

[文档索引](./index.md) · [配置与热更新](./configuration.md) · [工具与 MCP](./tools-and-mcp.md) · [子代理与终端](./subagents-and-terminals.md) · [宿主集成](./enterprise-harness-guide.md)

`AIAgent` 默认使用 `ApprovalConfig(mode="ask")`。只有需要审批的操作才会进入回调。普通工作区写入和通过分析的命令可以直接执行。**如需只读，先按工具名收窄注册表，再用宿主权限限制实际可访问的资源。** `file` 工具集包含写入和补丁，`mode="deny"` 也会放行未触发审批的操作。

## 1. 一次调用会经过哪些检查

```mermaid
flowchart TD
    M["模型返回工具请求"] --> E["解析工具名和参数，核对可用工具"]
    E --> H["pre_tool_call 按顺序处理参数"]
    H -->|阻止或失败| X["返回阻止结果"]
    H -->|继续| T{"工具类型"}
    T -->|本地文件| F["检查工作区、敏感路径与读写类型"]
    F -->|需审批的写入| G["ApprovalGate"]
    F -->|允许读取| R["文件处理器"]
    T -->|终端或宿主代码| G
    T -->|业务工具或 MCP| A["宿主策略与对应处理器"]
    G -->|拒绝| X
    G -->|允许| R2["执行操作"]
    R --> O["处理结果及 post_tool_call"]
    R2 --> O
    A --> O
```

| 接入位置 | 负责的检查 | 宿主需要做的事 |
| --- | --- | --- |
| `ToolRegistry` 与 `ToolExecutor` | 按可用工具、参数和执行上下文处理调用 | 只注册允许当前身份使用的工具。直接调用后端方法时，自行执行相应检查 |
| `pre_tool_call` | 前置钩子依次接收已更新的参数。异常、超时和阻止指令会中止调用 | 返回 `None` 表示继续，返回 `{"action": "block", "reason": "..."}` 表示拒绝。设置 `HookRegistry(callback_timeout=...)` 限制等待 |
| `ApprovalGate` | 命令、写入、宿主 Python 和显式提交的通用审批 | 自定义工具与 MCP 需要宿主定义授权策略。业务权限可放入前置钩子或处理器，敏感操作可显式请求审批 |
| 执行后端 | 本地进程、宿主注入的远程执行环境 | 划分文件、进程、网络、凭据及资源配额。工作区路径检查只约束相应文件工具 |
| 输出与存储 | 常规工具结果、部分事件和审批请求按配置脱敏 | 分别审查日志、模型原文、历史存档、钩子改写后的输出和媒体载荷 |

策略按实例持有。复用 `AIAgent` 或注入共享对象时，宿主须明确每个对象的访问范围和生命周期。`ScopedSessionStore` 仅约束会话存储调用。终端、技能、长期记忆与自定义服务的隔离要分别配置。

## 2. 审批接口与求值顺序

### 2.1 选择入口

| 同步与异步方法 | 目标与判定依据 |
| --- | --- |
| `check_command` / `acheck_command` | 命令文本、单次 `env` 覆盖、沙箱标志、风险分析与规则 |
| `check_write` / `acheck_write` | 文件路径、工作区、写入类型及可选内容扫描 |
| `check_execute_code` / `acheck_execute_code` | 代码文本、拒绝规则及单次确认，内置工具按宿主执行处理 |
| `request_approval` / `arequest_approval` | 业务方提供的动作、目标、理由和风险键。通用入口不解析命令或文件路径 |

判定结果 `GateResult` 以 `approved` 表示是否允许，`source` 表示依据。常见值包括 `safe`、`deny_pattern`、`hardline`、`write_guard`、`allowlist`、`session`、`smart`、`handler`、`no_handler` 和 `error`。需要审计时另存 `action`、`risk_level`、`pattern_key` 和 `pre_approved`。记录前检查是否含敏感数据。

### 2.2 模式控制的范围

| 模式 | 仍需审批时的处理 |
| --- | --- |
| `ask`，默认 | 调用宿主处理器。缺少处理器、处理器异常、超时或未返回 `ApprovalDecision` 时拒绝 |
| `deny` | 拒绝剩余待审批操作，不发起人工确认。已有匹配授权可能已在此前生效 |
| `smart` | 可自动评估的操作先请求辅助模型。无法判定或仅允许人工确认时进入宿主回调 |
| `auto` | 自动批准普通待审批操作。仍执行相应的拒绝规则与适用的硬拒绝检查 |

命令和文件写入的求值路径不同，具体见 [gate.py](../hermes_core/approval/gate.py)。

1. **命令**先检查配置和会话的显式拒绝模式，再分析命令与环境变量。默认 `enforce_hardline=True` 且未标记为临时沙箱时，灾难级操作直接拒绝。没有剩余风险项时返回允许。
2. **文件写入**先分类并检查硬拒绝，再核对原始和解析后的路径是否匹配拒绝模式。`check_file_writes=False` 会放行通过以上检查的写入。安全写入也会立即通过。内置文件工具在调用 Gate 前另行检查工作区边界。
3. **剩余风险项**先检查会话拒绝键，再检查自动批准、适用的允许规则和会话授权。`deny` 只拒绝此前仍未获得批准的请求。`ask` 和 `smart` 则按上表继续。
4. **人工处理**接受实现 `approve(request)` 的对象或可调用对象，支持同步或异步返回值。使用 `ApprovalDecision.allow_once()`、`allow_session()`、`allow_pattern(pattern)` 或 `deny(reason)`。请求的 `details` 包含 `allow_session` 和 `allow_pattern` 提示，单次确认不会写入长期授权。

下面用独立 Gate 演练策略，示例只做判定，不执行命令或导出数据。

```python
from hermes_core import ApprovalConfig, ApprovalDecision, ApprovalGate

gate = ApprovalGate(ApprovalConfig(mode="ask"))
assert gate.check_command("echo ready").approved
args = ("export_report", "export", "draft.csv", "需要人工确认")
assert gate.request_approval(*args, session_id="s").source == "no_handler"

gate.reconfigure(handler=lambda request: ApprovalDecision.allow_once("已确认演示文件"))
decision = gate.request_approval(*args, session_id="s", one_shot=True)
assert decision.approved and decision.source == "handler"

gate.reconfigure(config=ApprovalConfig(mode="deny"), clear_session_grants=True)
assert not gate.request_approval(*args, session_id="s").approved
assert gate.check_command("echo ready").approved
```

### 2.3 智能审批与人工升级

启用 `ApprovalConfig(mode="smart")` 后，Agent 通过 `auxiliary_providers` 解析 `smart_approval`，也支持 `approval` 别名。未匹配时依次尝试 `default` 和主模型。确认该路由可处理待审文本及相关环境信息。直接创建 `ApprovalGate` 时，需另行传入 `smart_evaluator` 才有自动评估。

`SmartApprovalEvaluator` 将目标作为独立内容传给评估器，`strip_shell_comments` 对部分简单命令去掉未加引号的注释，复杂展开会保留。评估器可以接收同步或异步函数。返回结果的处理如下。

- `APPROVE` 仅批准本次操作，设置 `smart_approved=True`。
- `DENY` 默认直接拒绝，按会话累计智能拒绝次数。默认到第 3 次会附加停止重试提示，计数本身不锁定会话。`smart_deny_allows_override=True` 且有处理器时可升级为单次人工决定。
- `ESCALATE`、空返回、无法识别的输出、调用异常和超时均转交人工处理。无人可处理时拒绝。
- 命令分析标记 `manual_only`、扫描不完整、写入分类为 `threat_content` 或通用审批指定 `one_shot=True` 时，进入人工阶段的请求跳过智能评估。

以下示例用确定性评估器检查升级路径，不调用外部模型。

```python
from hermes_core import ApprovalConfig, ApprovalDecision, ApprovalGate, SmartApprovalEvaluator

events = []
gate = ApprovalGate(
    ApprovalConfig(mode="smart"),
    smart_evaluator=SmartApprovalEvaluator(lambda messages: "ESCALATE", timeout=2),
    handler=lambda req: ApprovalDecision.deny("待主管复核"),
    handler_timeout=3,
    event_callback=events.append,
)
result = gate.request_approval("archive", "publish", "report", "确认发布范围")
assert not result.approved and result.source == "handler"
assert events[0].type.value == "approval_required"
```

### 2.4 回调超时与取消

`ApprovalGate` 和 `ClarifyGate` 构造函数的 `handler_timeout` 以秒为单位，默认 `None`。时限覆盖单次处理器调用和返回值的等待。`SmartApprovalEvaluator` 单独使用 `timeout`，默认 30 秒。审批超时拒绝，澄清超时返回 `outcome="error"`。直接向 `AIAgent` 注入处理器时，内置的人工审批和澄清 Gate 沿用无时限默认值，宿主应限制 UI、网络和队列等待。

设置时限后，SDK 能停止等待并丢弃迟到的结果。Python 无法强制终止已经运行的同步函数，超时也无法回滚其副作用。处理器应只返回决定，把实际业务操作放在批准之后。异步回调需要让出事件循环并传播取消信号。设置 `execution_timeout` 的工具可检查 `ctx.interrupt_token` 并主动清理资源。

## 3. 命令、文件与宿主代码

### 3.1 命令与环境变量

[命令分析器](../hermes_core/approval/detection.py) 使用规则识别递归删除、系统卷写入、破坏性数据库操作、解释器执行和敏感凭据传输等风险。可用 Rust 扩展时部分匹配在原生代码中完成。规则匹配无法证明一段任意脚本安全。命令超过 65,536 个字符会标记 `scan_incomplete`，不使用命令允许规则或智能评估。默认本地硬拒绝设置下，自动批准也会拒绝这种请求。

`terminal` 把本次调用传入的 `env` 一并交给 `check_command`。`analyze_env_overrides` 区分启动脚本、动态加载器等关键设置，以及路径、代理和证书等高风险设置。配置级 `TerminalConfig.env` 属于宿主输入，宿主在注入前应独立检查。前台与后台执行会合并基础变量和本次覆盖，并应用本地环境筛选。

| 规则 | 匹配方式 |
| --- | --- |
| `deny_patterns` | 命令检查原文与规范化文本，也检查本次环境覆盖。写入检查路径，代码执行检查脚本文本。通配模式和正则的匹配方式见 `match_text_deny_patterns` |
| `allow_patterns` | 命令专用。支持字面命令前缀、通配模式与正则。普通字面项可匹配后接空白和参数的命令。复合命令、重新解释命令及环境风险项受到额外限制 |
| `write_allow_patterns` | 写入专用，匹配解析后的路径。`threat_content` 类别不使用写入允许规则或会话放行键 |

### 3.2 文件工具与工作区

`AgentConfig.resolve_workspace_roots()` 合并 `workspace_dir` 与 `approval.workspace_roots`，保序去重。**没有配置根目录时，文件工具不会执行工作区包含检查。** 建议传绝对路径。文件工具使用当前宿主的文件系统，自定义远程终端不会自动改变它们的访问目标。

| 检查 | 当前行为 |
| --- | --- |
| `classify_file_read` | 对受保护的设备、系统权限文件、凭据配置、私钥和环境文件返回拒绝原因，允许时返回 `None`。部分家目录相对规则依赖显式 `home_dirs` |
| `classify_file_write` | 返回 `WriteCheckResult`，类别可能是 `safe`、`hard_deny`、`sensitive_approval`、`outside_workspace` 或 `threat_content` |
| 工作区与符号链接 | 文件工具检查目标真实路径与目录入口。越界目标可在进入 Gate 前被拒绝，单独调用分类函数得到的“需审批”不代表工具可执行 |
| 可选内容扫描 | `check_write` 和 `classify_file_write` 的 `scan_content` 默认关闭。传入 `content` 不会自行打开扫描。需要该能力时在宿主的写入策略里显式调用并检查分类 |
| 并发写入 | 同一工具注册表及其克隆协调文件读改写与补丁回滚。独立进程、编辑器和直接执行的命令需要额外协调 |

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from hermes_core import AgentConfig, ProviderConfig
from hermes_core.approval import classify_file_read, classify_file_write

with TemporaryDirectory() as folder:
    workspace = Path(folder) / "workspace"
    workspace.mkdir()
    config = AgentConfig(provider=ProviderConfig(model="offline"), workspace_dir=str(workspace))
    roots = config.resolve_workspace_roots()
    assert classify_file_read("notes.txt", cwd=workspace, workspace_roots=roots) is None
    assert classify_file_read(".env", cwd=workspace, workspace_roots=roots) is not None
    check = classify_file_write(Path(folder) / "notes.txt", workspace_roots=roots)
    assert check.category == "outside_workspace" and check.requires_approval
```

### 3.3 宿主代码执行

内置 `execute_code` 在运行 SDK 的主机上创建 Python 子进程，按 `is_sandboxed=False` 请求 `check_execute_code`。默认 `one_shot=True`。脚本经认证的本地 RPC 可以访问 `read_file`、`write_file`、`patch`、`search_files`、`terminal` 与当前授权集合的交集。RPC 工具集约束只覆盖该桥接接口。进程级别的文件和网络权限取决于实际运行环境。

使用非本地终端时，`allow_host_code_execution=False` 默认阻止在宿主机执行此类 Python 代码。只有业务明确允许宿主执行且宿主环境已具备所需隔离时才考虑打开。本地终端下要禁用这项能力，可移除 `code_execution` 工具集。详情见[终端与自定义后端](./subagents-and-terminals.md)。

## 4. 会话授权、热更新与澄清

### 4.1 授权的生命周期

- `allow_session` 记录风险键，`allow_pattern` 和 `allow_write_pattern` 分别记录命令与路径规则，`deny_pattern` 添加会话拒绝规则。按 `session_id` 分开保存。
- `enable_yolo`、`disable_yolo` 和 `is_yolo_enabled` 管理会话自动批准标志。需要收紧权限时同时检查既有规则和会话标志。
- `clear_session(session_id)` 清理一个会话，`reset()` 清理全部。`clone()` 保留配置和协作者，授权状态从空开始。这些授权不随 SQLite 会话恢复。
- `ApprovalGate.reconfigure(...)` 默认保留授权，切换模式或智能评估器会清理连续拒绝计数。省略处理器表示保留，显式传 `None` 表示清除。`clear_session_grants=True` 同时清理会话授权、拒绝规则与自动批准标志。
- Agent 配置通过 `agent.reconfigure(...)` 或 `await agent.areconfigure(...)` 在回合边界更新。更换身份或收紧策略时，宿主先暂停新请求并等待在途请求结束，再更新策略、清除旧授权或创建独立 Agent。

```python
from hermes_core import ApprovalConfig, ApprovalGate

gate = ApprovalGate()
gate.allow_session("reviewed-draft", session_id="s1")
assert gate.is_session_allowed("reviewed-draft", session_id="s1")
assert not gate.is_session_allowed("reviewed-draft", session_id="s2")
gate.reconfigure(config=ApprovalConfig(mode="deny"), clear_session_grants=True)
assert not gate.is_session_allowed("reviewed-draft", session_id="s1")
```

下例演示热实例撤权。切换为 `deny` 后，允许复用的通用审批仍可能命中已有会话授权。先暂停该会话的新请求，等在途请求结束，在同一段独占操作中更新配置并清理会话授权。清理也会移除会话级拒绝记录，长期拒绝策略应由宿主重新装配。可对照[官方 main 的授权撤回改动](./main-tracking.md#delta)。

```python
from hermes_core import AIAgent, AgentConfig, ApprovalConfig, ProviderConfig, ToolRegistry

config = AgentConfig(provider=ProviderConfig(model="offline"), session_id="review")
with AIAgent(config, tool_registry=ToolRegistry()) as agent:
    gate = agent.approval_gate
    request = dict(tool_name="reports", action="export", target="draft",
                   reason="导出草稿", session_id=agent.session_id)
    gate.allow_session("reports:export", session_id=agent.session_id)
    agent.reconfigure(approval=ApprovalConfig(mode="deny"))
    assert gate.request_approval(**request).source == "session"
    gate.clear_session(agent.session_id)
    assert not gate.request_approval(**request).approved
```

### 4.2 澄清与交互事件

`ClarifyGate.ask` 和 `aask` 接收单个问题，返回 `ClarifyResult`。`ask_batch` 和 `aask_batch` 依次处理 1 至 5 个问题并返回字典。每题保留前 4 个非空选项，单个选项最多 8,000 个字符。`mark_recommended` 与 `strip_recommended` 管理推荐标签。无处理器时直接调用 Gate 返回 `unavailable`，内置 `clarify` 工具也会依据可用性筛选。宿主取消时可返回 `ClarifyResponse(answer="", cancelled=True)`。

安装处理器后，人工审批和澄清请求会触发 `APPROVAL_REQUIRED` 和 `CLARIFY_REQUIRED`。活动回合支持实例回调、单轮回调和 `astream()` 消费者。界面按 `session_id`、`turn_id`、`tool_call_id` 关联请求。事件用于通知，处理器负责提交结果。回调可能在工作线程执行，宿主应通过线程安全接口转交 UI 或事件循环。

```python
from hermes_core import ClarifyGate, ClarifyResponse

gate = ClarifyGate()
assert gate.ask("选择输出语言").outcome == "unavailable"
gate.reconfigure(handler=lambda req: ClarifyResponse(answer=req.choices[0]))
result = gate.ask("选择输出语言", choices=("中文", "English"), session_id="s")
assert result.answered and result.answer == "中文"
```

## 5. 密钥脱敏范围

[SecretRedactor](../hermes_core/runtime/redaction.py) 支持显式密钥、常见供应商凭据、PEM 私钥、认证头、敏感键值、命令参数和 URL 凭据的模式识别。`AgentConfig.redact_secrets` 默认开启。`extra_secrets_to_redact` 可补充业务密钥，长度至少 6 个字符的显式值还会匹配常见 Base64 和 URL 编码形式。日志侧可单独构造 `SecretRedactor(extra_patterns=...)`。

| 入口 | 说明 |
| --- | --- |
| `redact` / `redact_text` | 普通令牌掩码在长度不足 18 时使用 `***`，较长时保留前 6 和后 4 个字符。独立函数 `mask_secret` 的默认参数为 `head=4, tail=4, floor=12` |
| `redact_structured` | 递归处理结构化数据及名称敏感的字段。审批请求的目标、理由与详情强制启用脱敏和 URL 凭据处理 |
| `redact_terminal` / `redact_terminal_output` | 根据命令及输出类型选择处理方式。文件工具使用 `file_read=True`，对已识别密钥使用专门的替代标记 |
| `redact_egress(text, urls=True)` / `redact_for_egress` | 面向外发日志与遥测，再清理认证残留。处理异常时返回 `REDACTION_UNAVAILABLE` |

`ToolExecutor` 对识别出的多模态结果递归清理文本，保留媒体数据。`TOOL_CALL_START` 的参数与审批请求有专门的处理路径。用户消息、模型流、澄清问题、Hook 输入和持久化记录仍应按敏感数据管理。`repr=False` 只影响对象表示，不能阻止序列化字段。不要记录完整配置、原始模型请求或可复用的密钥。

```python
from hermes_core.runtime import SecretRedactor

marker = "demo-value-for-redaction"
redactor = SecretRedactor(extra_secrets=(marker,))
text = f"job={marker}\nhttps://example.invalid/guide"
safe = redactor.redact_egress(text, urls=True)
assert marker not in safe
assert "https://example.invalid/guide" in safe
```

## 6. 接入验收

1. 在桌面和后台分别测试无处理器、处理器报错、超时、明确拒绝与授权清理。确认超时后没有迟到授权写入会话。
2. 用临时目录覆盖普通读取、目录外访问、敏感写入、符号链接和多文件回滚。核对实际文件内容、模式与审批结果。
3. 用模拟敏感标记分别检查事件、日志、工具输出和外发内容。确认宿主按权限保存历史和审计数据。
4. 多进程场景由宿主协调同一会话和共享写入资源，交接前核对在途工具与后台任务。参见[单机多进程示例](./local-sqlite-workers.md)。

相关回归见 [审批](../tests/test_approval.py)、[工具与回调时限](../tests/test_tool_regressions.py)、[Agent 事件与生命周期](../tests/test_lifecycle_regressions.py) 和 [运行时脱敏](../tests/test_runtime.py)。
