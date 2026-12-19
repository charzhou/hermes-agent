# 工具系统、外部 MCP 与 Hook 中间件

本文档详细介绍 `hermes-core` 的每实例工具运行时（`hermes_core.tools`）、内置工具集、Snowball BM25 延迟工具发现、外部 MCP 服务器集成以及 Fail-Closed 生命周期 Hook 机制。

相关文档：[文档首页](./index.md) · [配置与热更新](./configuration.md) · [安全与审批体系](./security-and-approval.md) · [子智能体与终端沙箱](./subagents-and-terminals.md) · [完整 API 参考](./api-reference.md)

---

## 1. 架构概览与执行管线

与传统全局单例注册表不同，`hermes-core` 的整个工具子系统严格保持**每实例隔离与线程安全**：

- **`ToolRegistry`**：每个 `AIAgent` 拥有独立的线程安全注册表（`threading.RLock`），支持 `register` / `unregister` / `register_toolset` / `clone`，绝无进程级全局可变工具缓存，多租户并发部署可安全使用完全不同的工具面。
- **`ToolEntry`**：封装单个工具的元数据（`name`、`toolset`、`schema`、`handler`、`check_fn`、`is_async`、`execution_timeout`、`max_result_size_chars`、`deferrable`、`is_builtin` 等）。
- **`ToolExecutionContext`**：单次调用的依赖注入上下文容器，携带当前实例的 `session_id`、`turn_id`、`tool_call_id`、`task_id`、`workspace_dir`、`terminal_backend`、`process_registry`、`approval_gate`、`clarify_gate`、`session_store`、`memory_store`、`skill_source`、`hook_registry`、`interrupt_token`、`delegation_runner`、`todo_store`、`redactor`、`registry`、`agent_config` 等全部协作者。
- **`ToolExecutor`**：统一的执行引擎，同时提供同步（`execute` / `execute_detailed`）和异步（`aexecute` / `aexecute_detailed`）入口，透明兼容同步和 `async def` 处理器，并在调用前后串联类型强转、Schema 校验、Fail-Closed 钩子、错误截断与敏感信息脱敏。

```mermaid
flowchart LR
    A["LLM ToolCall (name, raw_args)"] --> B["JSON 解析与参数键还原 (unrename_tool_args)"]
    B --> C["类型强转与 Schema 校验 (coerce_tool_args / check_tool_args)"]
    C --> D["pre_tool_call 链式 Hook (顺序传递修改后的 args / 异常超时 Fail-Closed)"]
    D -->|被拦截| E["返回 blocked 错误 JSON"]
    D -->|参数被 Hook 修改| F["二次强转与 Schema 复验"]
    D -->|未修改放行| G["Handler 执行 (sync / async + 中断与超时保护)"]
    F --> G
    G --> H["结果归一化与错误体有界截断 (MAX_TOOL_ERROR_CHARS=2048)"]
    H --> I["SecretRedactor 脱敏 (含多模态 JSON 递归脱敏)"]
    E --> J["post_tool_call 通知 Hook"]
    I --> J
    J --> K["回传给 Agent Turn Loop"]
```

### 核心安全与一致性保障

1. **联合类型字符串保真**：`coerce_tool_args` 在参数 Schema 允许 `"string"`（例如 `type: ["string", "null"]`、`["string", "integer"]` 或 `anyOf: [{"type": "string"}, {"type": "null"}]`）时严格保留原始字符串，不会把 `"null"`、`"0123"`、`"true"` 误转为 `None`、`123`、`True`。
2. **`pre_tool_call` 链式传递与 Fail-Closed**：多个 `pre_tool_call` 钩子按 `(priority, seq)` 顺序串联执行，Hook N+1 始终看到 Hook N 改写后的参数；任何钩子抛出异常、超过 `callback_timeout` 或返回非法非 `None`/非 `Mapping` 值（如 `False`）都会立即 Fail-Closed 阻断调用。
3. **桥接工具同样受控**：延迟工具发现的内置桥接调用 `tool_search` 与 `tool_describe` 同样走 `pre_tool_call` / `post_tool_call` 中间件，无法绕过策略审计。
4. **全链路错误截断与脱敏**：工具输出和错误消息受 `max_error_chars`（默认 2,048 字符）截断；`SecretRedactor` 会对普通文本以及多模态信封（`{"_multimodal": True, ...}` / `{"__hermes_multimodal__": True, ...}`）内的所有字符串字段执行递归脱敏（同时豁免 Base64 媒体数据字段避免破坏图片内容）。

---

## 2. 编写与注册自定义企业工具

宿主业务层可以直接向 `ToolRegistry` 注册同步或异步工具，再注入给 `AIAgent(config, tool_registry=registry)`。若希望在保留默认内置工具的前提下追加企业工具，先调用 `register_builtin_tools(registry)`。

### 2.1 同步工具、异步工具与模板克隆

```python
import json
from typing import Any

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ProviderConfig,
    ToolExecutionContext,
    ToolRegistry,
    register_builtin_tools,
)
from hermes_core.tools.registry import tool_error, tool_result


def query_order_sync(args: dict[str, Any], ctx: ToolExecutionContext | None = None) -> str:
    order_id = str(args.get("order_id", "")).strip()
    if not order_id:
        return tool_error("'order_id' is required.")
    tenant = ctx.metadata.get("tenant_id", "default") if ctx else "default"
    return tool_result({"order_id": order_id, "tenant": tenant, "status": "SHIPPED"})


async def fetch_ticket_async(args: dict[str, Any], ctx: ToolExecutionContext | None = None) -> str:
    ticket_id = args["ticket_id"]
    # 异步处理器在 AIAgent.run_conversation() 和 arun_conversation() 中均可无缝执行
    return json.dumps({"ticket_id": ticket_id, "priority": "P1"}, ensure_ascii=False)


# 1. 构建模板注册表（可在启动时构建一次）
template_registry = ToolRegistry()
register_builtin_tools(template_registry)

template_registry.register(
    name="erp_query_order",
    toolset="erp",
    schema={
        "name": "erp_query_order",
        "description": "按订单号查询企业 ERP 订单状态。",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单编号，例如 ORD-2026-001"},
            },
            "required": ["order_id"],
        },
    },
    handler=query_order_sync,
    description="查询 ERP 订单",
    execution_timeout=15.0,
)

template_registry.register(
    name="itsm_fetch_ticket",
    toolset="itsm",
    schema={
        "name": "itsm_fetch_ticket",
        "description": "异步查询 ITSM 工单详情。",
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "工单编号"},
            },
            "required": ["ticket_id"],
        },
    },
    handler=fetch_ticket_async,
    description="查询 ITSM 工单",
)

# 2. 注册自定义工具集（供 AgentConfig.enabled_toolsets / disabled_toolsets 精确控制）
template_registry.register_toolset(
    name="enterprise_ops",
    description="ERP 与 ITSM 企业工具合集",
    includes=("erp", "itsm"),
)

# 3. 为单个租户/会话克隆隔离副本，按需移除或追加工具
tenant_registry = template_registry.clone()
tenant_registry.unregister("execute_code")  # 单工具精细裁剪直接操作 ToolRegistry

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="gpt-4.1",
        api_key="sk-placeholder",
    ),
    enabled_toolsets=("file", "enterprise_ops"),
)
agent = AIAgent(config, tool_registry=tenant_registry)
# 使用完毕后释放每实例资源（或使用 with AIAgent(...) as agent:）
agent.close()
```

> **提示（如何按单工具裁剪）**：`AgentConfig` 通过 `enabled_toolsets` / `disabled_toolsets` 按工具集粒度控制开关；如需在某个会话中精确启用或禁用单个工具，请克隆 `ToolRegistry` 后直接调用 `registry.unregister("tool_name")` 或只注册目标工具。

### 2.2 工具返回值契约与多模态信封

`ToolRegistry.normalize_handler_result` 支持三类返回值：

1. **JSON 字符串**（推荐，如 `tool_result(...)` / `tool_error(...)` / `json.dumps(...)`）：自动对超过 `MAX_TOOL_ERROR_CHARS`（2,048 字符）的 `error` 字段执行有界截断。
2. **普通 `dict`**：自动序列化为 JSON 字符串。
3. **多模态结果信封**：当工具需要向支持视觉的模型返回图文混合内容时，返回包含 `"_multimodal": True` 与 `"content": [...]` 的字典：

```python
from typing import Any

from hermes_core import ToolExecutionContext


def render_chart_tool(args: dict[str, Any], ctx: ToolExecutionContext | None = None) -> dict[str, Any]:
    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "已生成 Q4 营收趋势图。"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
        ],
    }
```

### 2.3 动态描述重写与跨工具引用卫生

`resolve_tool_definitions` 在发送给模型之前会执行两步加工：

1. **动态交叉引用重写（`apply_dynamic_schemas`）**：仅当对应兄弟工具实际启用时才注入引导提示（例如只有 `patch` 启用时 `write_file` 描述才提示优先使用 `patch`；`execute_code` 描述仅列出当前会话中实际启用的沙箱桥接函数）。确保**不会向模型提及任何已禁用的工具**。
2. **四协议兼容 Schema 清洗（`sanitize_tool_schemas`）**：自动归一化 `type: [...]` 数组、展开可空 `anyOf`/`oneOf`、合并顶层 `allOf`/`anyOf`/`oneOf` 属性后剥离顶层组合子、将非规范参数键（如 `$filter`、`a/b`）确定性重命名为合法键（如 `_filter`、`a_b`）并在调用执行前通过 `unrename_tool_args`（递归覆盖嵌套 `anyOf`/`oneOf`/`allOf` 与数组元素）还原为原始线协议键名。输出兼容 OpenAI Chat Completions、OpenAI Responses、Anthropic Messages 与 Google GenAI 四大协议。

---

## 3. 内置工具集与 9 组内置工具

`hermes_core.tools.toolsets.BUILTIN_TOOLSETS` 定义了全部 **13 个内置工具集**（11 个原子/运行时工具集 + 2 个组合包）：

| 工具集名称 | 包含工具 / 组合 | 说明 |
| --- | --- | --- |
| `file` | `read_file`, `write_file`, `patch`, `search_files` | 工作区感知的文件读/写/补丁/搜索 |
| `terminal` | `terminal`, `process_manage` | 前台/后台命令执行与后台进程生命周期管理 |
| `code_execution` | `execute_code` | 隔离 Python 子进程脚本执行与受控工具 RPC 桥接 |
| `delegation` | `delegate_task` | 并行/分层子智能体委派 |
| `skills` | `skills_list`, `skill_view`, `skill_manage` | 过程性技能文档检索、完整查看与增删改 |
| `todo` | `todo_list` | 每 Agent 隔离的带版本号任务规划清单 |
| `memory` | `memory` | 绑定注入 `MemoryStore` 的跨会话结构化记忆 |
| `session_search` | `session_search` | 绑定注入 `SessionStore` 的历史会话检索与召回 |
| `clarify` | `clarify` | 绑定注入 `ClarifyHandler` 的结构化澄清问答 |
| `mcp` | 动态发现（`mcp_<server>_<tool>`） | 来自外部 MCP 服务器的全部已注册工具 |
| `context_engine` | 动态暴露（由当前 `ContextEngine` 提供） | 上下文引擎注册的运行时工具 |
| `coding` | 组合：`file`, `terminal`, `code_execution`, `skills`, `todo`, `delegation`, `memory`, `session_search` | 面向软件工程/研发任务的预置工具包 |
| `core` | 组合：全部 9 组内置工具 + `context_engine` + `mcp` | 默认企业工具包（当 `enabled_toolsets=None` 时生效） |

### 9 组内置工具能力与安全边界速查

1. **`file`（`hermes_core/tools/builtin/files.py` + `patch_engine.py`）**
   - `read_file`：专注源码与纯文本读取（`N|content` 行号格式、支持正/负 `offset` 尾读与目录列表）。强制工作区 `realpath` 与符号链接入口边界校验、`classify_file_read` 拦截 `.env`/`.env.*`/私钥/凭据文件、拒绝 FIFO/设备文件与 Windows NT 命名空间路径；对 `.pdf`/`.docx`/`.xlsx`/`.sqlite`/含空字节等二进制文件直接明确拒绝（不再内嵌重型二进制提取器，如需 Office/PDF 解析请通过 MCP 或自定义工具接入）。
   - `write_file`：原子临时文件替换写入，自动保留已有文件权限（`st_mode`，新文件默认 `0o644`）与工作区内符号链接目标；拦截误粘贴 `read_file` 行号前缀（`1|...`）；通过 `ApprovalGate.check_write` 审批（无 Gate 时依然 Fail-Closed 执行工作区与硬拒绝底线）。
   - `patch`：支持 `mode="replace"`（10 级有序模糊匹配，但相似度策略 `block_anchor`/`context_aware` 强制至少 3 行且固定 0.75 阈值防止误改无关单行，匹配到相似度策略时显式输出 `strategy` 与 `warning`）与 `mode="patch"`（V4A 多文件补丁，验证阶段检查父路径是否为常规文件并模拟纯新增 hunk，写入阶段具备完整逆向事务回滚）。读取前即执行 `classify_file_read` 防止不匹配提示泄漏敏感文件内容，并严格保持 UTF-8（拒绝静默损坏非 UTF-8 文件）与 CRLF/LF 原有行尾；跨文件系统移动自动回退 `shutil.move`。
   - `search_files`：优先调用最小隔离环境的 `rg`（带 `--` 防止参数注入），不可用时回退纯 Python 正则/glob 搜索；无论是搜索根路径、遍历目录还是 `rg` 输出过滤，均逐文件执行工作区边界与 `classify_file_read` 过滤。
2. **`terminal`（`hermes_core/tools/builtin/terminal.py`）**
   - `terminal`：支持前台执行（超时与 40/60 头尾截断）与 `background=true` 后台进程启动；在执行前将 `command` 与显式 `env` 一并送入 `ApprovalGate.check_command(..., env=env)`；依据后端的 `is_ephemeral_sandbox` 标志判断是否属于临时沙箱。
   - `process_manage`：支持 `list`、`poll`、`log`、`wait`、`kill`、`write`、`submit`、`close`、`handoff`；所有操作均传递 `caller_task_id=ctx.task_id` 强制归属隔离，防止子智能体窥探或终止父智能体进程。
3. **`code_execution`（`hermes_core/tools/builtin/code_execution.py`）**
   - `execute_code`：在最小无密钥环境（不读 `os.environ`，无 `~/.hermes`）的子 Python 进程中运行脚本，通过每调用独立的 256-bit 令牌鉴权本地 UDS/loopback RPC 桥接 `hermes_tools`（仅暴露 `SANDBOX_ALLOWED_TOOLS` 与当前会话启用工具的交集，并统一回流 `ToolExecutor` 走完整 Hook/审批/脱敏）。
   - **非本地后端安全守卫**：当激活的 `terminal_backend` 非本地（如自定义 K8s / MicroVM 沙箱）时默认拒绝在宿主机运行未沙箱化的 Python，除非显式设置 `TerminalConfig(allow_host_code_execution=True)`。
   - 每次调用绑定独立子 `InterruptToken`，超时或中断时优先取消在途嵌套 RPC 调用并借助 `drain_process_streams` 安全排空管道，避免孙进程持有管道导致的卡顿或线程/FD 泄漏。
4. **`skills`（`hermes_core/tools/builtin/skills.py`）**
   - `skills_list`：列出当前 `SkillSource` 中可用技能摘要（含分类与标签过滤）。
   - `skill_view`：完整返回技能正文或支持文件（如 `references/...`）。**硬不变量**：绝不暴露 `offset`/`limit` 分页截断参数，确保指令型技能文档始终完整送达模型。
   - `skill_manage`：支持 `create`、`edit`、`patch`、`write_file`、`remove_file`、`delete`；写盘时正文与 YAML Frontmatter 严格分离，与 `DirectorySkillSource` 协同仅写入单份标准 Frontmatter。
5. **`todo`（`hermes_core/tools/builtin/todo.py`）**：`todo_list` 绑定每 Agent 独立的 `TodoStore` 实例（带修订号与线程锁），绝无全局状态。
6. **`memory`（`hermes_core/tools/builtin/memory.py`）**：`memory` 工具支持 `read`/`list`/`search`/`add`/`replace`/`delete` 批量操作，严格读写注入的 `ctx.memory_store`。
7. **`session_search`（`hermes_core/tools/builtin/session_search.py`）**：`session_search` 严格查询注入的 `ctx.session_store`（多租户下自动受 `ScopedSessionStore` 隔离）。
8. **`clarify`（`hermes_core/tools/builtin/clarify.py`）**：`clarify` 严格路由至 `ctx.clarify_gate` / `ClarifyHandler`，支持单题（最多 4 选项）或最多 5 题批量结构化澄清。
9. **`delegation`（`hermes_core/tools/builtin/delegate.py`）**：`delegate_task` 路由至 `ctx.delegation_runner`，支持单任务与批量并发任务、`leaf`/`orchestrator` 角色、`output_schema` 结构化校验以及 `DelegationProvider` 动态扩展参数。

---

## 4. Snowball BM25 延迟工具发现（Tool Search）

当企业 Agent 同时挂载数十上百个业务工具或大型 MCP 服务器时，将所有工具 Schema 一次性塞入首轮请求会消耗大量 Prompt Token 并降低工具选择准确率。启用 `defer_tool_search=True`（或传入自定义 `ToolSearchConfig`）即可激活基于 Snowball 词干提取的 BM25 延迟发现机制：

- **工作模式**：核心常驻工具（`CORE_TOOL_NAMES` 与 `deferrable=False` 工具）保持直出；其余大型扩展/MCP 工具被折叠，仅向模型暴露 3 个极轻量的桥接工具：
  1. `tool_search(query, limit=...)`：基于 Snowball 词干 + BM25 检索候选工具（例如查询 `"create github issues"` 可准确命中 `github_create_issue`），内置每轮 `SearchLedger` 防止死循环空搜。
  2. `tool_describe(names=[...])`：按需拉取目标工具清洗后的完整 JSON Schema。
  3. `tool_call(name, arguments={...})`：代理执行延迟工具；在校验必填参数之前自动调用 `unrename_tool_args` 还原重命名后的参数键（如 `_filter` -> `$filter`），并完整触发目标工具的 `pre_tool_call`/`post_tool_call` Hook、审批与脱敏。

```python
from hermes_core import AgentConfig, ApiMode, ProviderConfig, ToolRegistry, register_builtin_tools
from hermes_core.tools import (
    SearchLedger,
    ToolSearchConfig,
    assemble_tool_defs,
    dispatch_tool_describe,
    dispatch_tool_search,
)

# 方式 A：在 AgentConfig 中一键开启延迟工具发现
agent_cfg = AgentConfig(
    provider=ProviderConfig(api_mode=ApiMode.CHAT_COMPLETIONS, model="gpt-4.1", api_key="sk-placeholder"),
    defer_tool_search=True,
)

# 方式 B：精细配置 ToolSearchConfig（例如按上下文占比 threshold_pct 自动触发）
ts_cfg = ToolSearchConfig(
    enabled="auto",            # "auto" | "on" | "off"
    threshold_pct=5.0,         # 工具 Schema 超过上下文窗口 5% 时自动折叠
    search_default_limit=5,
    max_search_limit=25,
    listing="auto",            # 在系统提示中附带紧凑工具目录
    listing_max_tokens=4000,
)

reg = ToolRegistry()
register_builtin_tools(reg)
all_defs = reg.get_definitions()
assembly = assemble_tool_defs(all_defs, registry=reg, config=ToolSearchConfig(enabled="on"))
search_json = dispatch_tool_search(
    {"query": "read files"},
    current_tool_defs=all_defs,
    registry=reg,
    config=ts_cfg,
    ledger=SearchLedger(),
)
describe_json = dispatch_tool_describe(
    {"names": ["read_file"]},
    current_tool_defs=all_defs,
    registry=reg,
    config=ts_cfg,
)
```

---

## 5. 外部 MCP 服务器集成

`hermes-core` 已在核心依赖中内置官方 `mcp` SDK（无需任何额外 `[extra]` 安装），并保持**按需懒加载**以维持零导入副作用。`MCPServerConfig` 与 `MCPClientManager` 严格由调用方显式注入配置，支持全部三种标准传输协议：

| 传输方式 (`transport`) | 必填字段 | 适用场景 | 安全与实现细节 |
| --- | --- | --- | --- |
| `stdio` | `command`（可选 `args`, `env`） | 本地办公插件、Sidecar 进程 | 通过 `StdioServerParameters` 启动子进程，显式传递 `env` |
| `streamable_http` | `url`（可选 `headers`） | 云端微服务、企业 MCP 网关 | 适配 `mcp 2.x` 的 `httpx2.AsyncClient`，强制 `trust_env=False`（不读环境变量代理）与 `follow_redirects=False` |
| `sse` | `url`（可选 `headers`） | 传统 SSE MCP 服务 | 自动注入 `httpx_client_factory`（`trust_env=False`、`follow_redirects=False`） |

### 关键特性

- **自动命名空间与过滤**：发现的工具按 `mcp_<server>_<tool>`（规范化并防长度溢出/碰撞）注册到对应 `ToolRegistry` 的 `mcp`（及 `mcp-<server>`）工具集；支持在 `MCPServerConfig` 上通过 `allowed_tools` / `blocked_tools` 做白名单或黑名单过滤，并对工具描述执行提示注入风险扫描（`scan_mcp_description`）。
- **跨事件循环安全（`connect_all` 与 `aconnect_all`）**：`MCPClientManager` 记录每个客户端归属的 `asyncio` 事件循环：
  - 异步应用调用 `await agent.aconnect_mcp()`（底层 `await manager.aconnect_all()`）时，客户端绑定在主事件循环；即使后续同步 `ToolExecutor.execute()` 在工作线程中运行，也会通过 `asyncio.run_coroutine_threadsafe(...).result()` 安全回调主循环，彻底杜绝跨循环 `RuntimeError`。
  - 同步应用调用 `agent.connect_mcp()`（底层 `manager.connect_all()`）时，管理器在私有后台事件循环线程中维护长连接；同步调用与 `await ToolExecutor.aexecute()` 均可安全调度。
- **分页自动拉取**：自动兼容 `mcp 2.x` 的 `list_tools(params=PaginatedRequestParams(cursor=...))` 与 `mcp 1.x` 的 `list_tools(cursor=...)` 游标分页。

```python
import asyncio

from hermes_core import AgentConfig, AIAgent, ApiMode, MCPServerConfig, ProviderConfig

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.ANTHROPIC,
        model="claude-sonnet-4-6",
        api_key="sk-ant-placeholder",
    ),
    mcp_servers=(
        MCPServerConfig(
            name="jira",
            transport="streamable_http",
            url="https://mcp.internal.example.com/jira",
            headers={"Authorization": "Bearer corp-mcp-token"},
            timeout_seconds=30.0,
            allowed_tools=("search_issues", "get_issue"),
        ),
        MCPServerConfig(
            name="local_docs",
            transport="stdio",
            command="python3",
            args=("-m", "my_company.docs_mcp_server"),
            env={"DOCS_INDEX": "/opt/company/docs"},
            blocked_tools=("delete_index",),
        ),
    ),
)


async def run_with_mcp() -> None:
    agent = AIAgent(config)
    try:
        discovered = await agent.aconnect_mcp(raise_on_error=False)
        print("已发现 MCP 工具:", {k: [t.registered_name for t in v] for k, v in discovered.items()})
        result = await agent.arun_conversation("查询近期高优先级 Jira 工单")
        print(result.final_response)
    finally:
        await agent.aclose()


# asyncio.run(run_with_mcp())
```

---

## 6. `HookRegistry` 生命周期中间件深度指南

每个 `AIAgent` 拥有独立的 `HookRegistry` 实例（可通过构造参数注入），支持同步和 `async def` 回调、优先级排序（`priority` 数值越小越先执行，同优先级按注册顺序 `seq`）以及按 `owner` 批量注销（`unregister_owner("audit-plugin")`）。

### 全部 9 个官方 Hook（`KNOWN_HOOKS`）

| Hook 名称 | 触发时机 | Fail-Closed | 典型用途 |
| --- | --- | --- | --- |
| `pre_llm_call` | 主对话轮次每次调用 `LLMClient.complete` 之前 | 否 | 审计请求日志、统计上下文规模 |
| `post_llm_call` | 主对话轮次每次 `LLMClient.complete` 返回之后 | 否 | Token 计费、延迟指标上报 |
| `pre_tool_call` | 每次工具执行前（含 `tool_search`/`tool_describe`/`context_engine` 工具） | **是** | **策略拦截、动态改写参数、租户鉴权** |
| `post_tool_call` | 每次工具执行后（含被拦截结果） | 否 | 审计工具输入输出、耗时监控 |
| `pre_auxiliary_call` | 辅助 LLM 调用前（压缩、智能审批、技能蒸馏） | 否 | 区分辅助任务监控，**绝不污染主轮次 Hook** |
| `post_auxiliary_call` | 辅助 LLM 调用后 | 否 | 辅助模型成本核算与审计 |
| `on_session_start` | 会话首次初始化或重置后 | 否 | 初始化业务侧 Trace / 审计会话 |
| `on_session_end` | 会话关闭或重置前 | 否 | 刷盘指标、通知外部工作流 |
| `on_event` | 每次发出 `StreamEvent` 时（与 `event_callback` 并行） | 否 | 统一事件总线转发 |

### 签名容错与 `pre_tool_call` 返回指令协议

- **签名容错（Additive Payload Evolution）**：回调函数若声明 `**kwargs` 则接收完整载荷字典；若仅声明部分具名参数（如 `def guard(tool_name, args):`），框架会自动裁剪仅传入其声明的参数，确保未来新增载荷字段不会破坏存量回调。`on_event` 亦支持单参数 Lambda（如 `lambda event: ...`）。
- **`pre_tool_call` 返回值协议**：
  - `None` 或 `True`：放行且不修改参数。
  - `{"action": "block", "message": "原因"}`（或 `{"blocked": True, "reason": "原因"}`）：阻断执行，返回结构化错误 JSON 给模型。
  - `{"args": {...}}`：用新参数字典替换当前 `args`；**下一个 `pre_tool_call` 钩子将收到改写后的 `args`**，且在进入 Handler 前重新执行类型强转与 Schema 校验。
  - **任何其他非 `None`/非 `Mapping` 返回值（如 `False`、`"block"`）、抛出异常或超出 `HookRegistry(callback_timeout=...)` 超时**：一律 **Fail-Closed 阻断执行**！

```python
from typing import Any

from hermes_core import HookRegistry

hooks = HookRegistry(callback_timeout=5.0)


@hooks.on("pre_tool_call", priority=10, owner="security-policy")
def enforce_read_limit(tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
    # 1. 动态改写参数（后续 priority=20 的策略钩子将看到改写后的 limit）
    if tool_name == "read_file" and int(args.get("limit", 500)) > 200:
        return {"args": {**args, "limit": 200}}
    return None


@hooks.on("pre_tool_call", priority=20, owner="security-policy")
def block_forbidden_tables(tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
    # 2. 策略阻断
    if tool_name == "erp_query_order" and str(args.get("order_id", "")).startswith("RESTRICTED-"):
        return {"action": "block", "message": "无权查询受限订单前缀 RESTRICTED-"}
    return None


@hooks.on("post_tool_call", owner="telemetry")
def record_tool_metrics(tool_name: str, duration_ms: float = 0.0, blocked: bool = False) -> None:
    print(f"[audit] tool={tool_name} duration_ms={duration_ms:.1f} blocked={blocked}")


@hooks.on("post_auxiliary_call", owner="billing")
def track_aux_usage(task: str = "", usage: dict[str, int] | None = None) -> None:
    # 仅捕获 compression / smart_approval / curator 等辅助调用，与主对话 post_llm_call 严格隔离
    print(f"[aux-billing] task={task} usage={usage}")
```

---

下一步推荐阅读：[安全与审批体系](./security-and-approval.md) · [子智能体与终端沙箱](./subagents-and-terminals.md) · [完整 API 参考](./api-reference.md)
