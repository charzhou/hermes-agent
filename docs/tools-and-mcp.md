# 工具系统、MCP 与生命周期钩子

宿主通过 `ToolRegistry` 注册工具，用 `AgentConfig` 选择每个会话可用的工具集，再由 `ToolExecutor` 解析参数并调用处理器。接入外部服务时，先限制服务端权限与工具清单，再决定哪些声明需要常驻模型上下文。

[文档首页](./index.md) · [配置与热更新](./configuration.md) · [安全与审批](./security-and-approval.md) · [模型协议](./providers.md) · [API 参考](./api-reference.md)

## 1. 选择会话工具

未传 `tool_registry` 时，`AIAgent` 建立独立注册表并注册 9 组共 15 个内置工具。传入注册表后直接使用该对象，包括空注册表。需要在现有业务工具之外增加内置能力时，显式调用 `register_builtin_tools(registry, include_toolsets=...)`。

工具能否出现在模型请求中取决于四个步骤。

1. `enabled_toolsets=None` 从注册表中所有工具开始选择，包含自定义业务工具。空元组 `()` 从空集合开始。指定名称时，递归展开工具集及其 `includes`。`all` 和 `*` 也包含自定义工具。
2. 扣除 `disabled_toolsets` 对应的工具。这里会跳过组合包 `core` 和 `coding`，需要禁用终端时应写 `disabled_toolsets=("terminal",)`。只裁剪一个工具时，可克隆注册表再 `unregister(name)`。
3. 检查 `check_fn` 等可用条件，生成动态描述，清洗参数 Schema，按需折叠延迟工具。没有 `clarify_handler` 时，默认注册的 `clarify` 会被过滤。
4. `AIAgent` 追加自定义 `ContextEngine.get_tools()` 返回的定义。该步骤独立于注册表筛选。若要彻底关闭工具，应同时确认自定义引擎没有暴露工具。引擎工具名应与注册表工具名分开，避免同名时派发到引擎。

`agent.enabled_tool_names` 返回解析后的实际工具名称，包含已折叠的工具。手工增删注册项后，在两轮之间调用 `agent.refresh_tools()`。该方法刷新工具定义，已缓存的系统提示保持不变。需要同时更新提示时，使用 `agent.reconfigure(..., refresh_prompt=True)`。

### 13 个预定义工具集

| 工具集 | 工具或组成 | 接入要点 |
| --- | --- | --- |
| `file` | `read_file`、`write_file`、`patch`、`search_files` | 配置工作区与文件策略 |
| `terminal` | `terminal`、`process_manage` | 本地或注入的终端后端及后台进程表 |
| `code_execution` | `execute_code` | 启动宿主 Python 子进程 |
| `delegation` | `delegate_task` | 受委派开关、深度和共享迭代预算限制 |
| `skills` | `skills_list`、`skill_view`、`skill_manage` | 读取或修改 `SkillSource` 中的文档和附件 |
| `todo` | `todo_list` | 按实例维护任务清单与修订号 |
| `memory` | `memory` | 读写注入的 `MemoryStore` |
| `session_search` | `session_search` | 检索 `SessionStore` 中可见的会话 |
| `clarify` | `clarify` | 由宿主提供澄清回调 |
| `mcp` | 所有已注册的 MCP 工具 | 可按 `mcp-<服务名>` 进一步限定 |
| `context_engine` | 上下文工具集合名 | 自定义引擎也可直接提供定义和处理器 |
| `coding` | `file`、`terminal`、`code_execution`、`skills`、`todo`、`delegation`、`memory`、`session_search` | 研发工具组合 |
| `core` | 九组内置工具及 `context_engine`、`mcp` | 显式选择此包时，独立的业务工具集需另加 |

下面的例子离线验证 `None`、空集合和显式白名单三种配置。

```python
from hermes_core import AgentConfig, AIAgent, ProviderConfig, ToolRegistry, register_builtin_tools

template = ToolRegistry()
register_builtin_tools(template, include_toolsets=("todo",))
template.register("order_status", "orders", {"description": "查订单状态"}, lambda: {"status": "sent"})

for selected, expected in [
    (None, {"todo_list", "order_status"}),
    ((), set()),
    (("core",), {"todo_list"}),
    (("orders",), {"order_status"}),
]:
    cfg = AgentConfig(provider=ProviderConfig(model="offline"), enabled_toolsets=selected)
    with AIAgent(cfg, tool_registry=template.clone()) as agent:
        assert agent.enabled_tool_names == expected
```

实现入口见 [toolsets.py](../hermes_core/tools/toolsets.py)、[schemas.py](../hermes_core/tools/schemas.py) 和 [AIAgent](../hermes_core/agent/core.py)。

## 2. 注册和执行自定义工具

`ToolRegistry.register` 接受工具名、工具集、声明和处理器。同一工具集内重复注册会替换旧条目。跨工具集替换需要 `override=True`。`clone()` 复制工具条目和 Schema，复用处理器及其闭包。不要把某个租户的连接、凭据或可变状态捕获到共享模板中。

`ToolExecutionContext` 包含 `session_id`、`turn_id`、`tool_call_id`、`task_id`、`metadata`、中断令牌和本次调用可用的协作者。业务身份应来自宿主验证后的上下文。下面的例子用内存字典模拟订单查询，并验证异步处理器收到的是宿主指定的租户。

```python
import asyncio
import json

from hermes_core import ToolExecutionContext, ToolRegistry
from hermes_core.tools import ToolExecutor, tool_error

orders = {("team-a", "001"): "shipped", ("team-b", "001"): "pending"}


async def query_order(args, ctx: ToolExecutionContext):
    order_id = args.get("order_id")
    if not isinstance(order_id, str) or not order_id.isdigit():
        return tool_error("订单号应为数字字符串")
    status = orders.get((ctx.metadata["tenant_id"], order_id))
    return {"status": status} if status else tool_error("找不到订单")


registry = ToolRegistry()
registry.register(
    name="orders.lookup",
    toolset="orders",
    schema={
        "description": "查询订单状态",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    handler=query_order,
    execution_timeout=5,
    max_result_size_chars=4096,
)
registry.register_toolset("support", includes=("orders",))
ctx = ToolExecutionContext(registry=registry, metadata={"tenant_id": "team-a"})
executor = ToolExecutor(registry)
result = asyncio.run(executor.aexecute_detailed("orders.lookup", {"order_id": "001"}, ctx))
assert result.status == "ok" and json.loads(result.output)["status"] == "shipped"
assert executor.execute_detailed("orders.lookup", {}, ctx).status == "error"
```

在已有事件循环中直接 `await executor.aexecute_detailed(...)`。改为同步函数 `def query_order(args, ctx)` 也可以。独立调用 `ToolExecutor` 时，宿主要显式传入所需的 `enabled_tools`、钩子和审批协作者。若省略 `ctx`，执行器只构建默认上下文，不会读取某个 Agent 的配置。

### 参数校验和调用顺序

```mermaid
flowchart TD
    A["解析 JSON 对象或字典"] --> B["解析桥接工具和目标名称"]
    B --> C["检查注册状态、启用范围和参数"]
    C -->|失败| D["立即返回错误"]
    C -->|继续| E["按顺序执行 pre_tool_call"]
    E -->|改写参数| F["重新转换并检查参数"]
    E -->|阻断| G["返回 blocked 并通知后置钩子"]
    E -->|放行| H["执行目标处理器"]
    F -->|通过| H
    F -->|拒绝| G
    H --> I["归一化、脱敏、限制输出长度"]
    I --> J["通知 post_tool_call 并接收可选替换结果"]
```

- **发给模型的声明**会根据兄弟工具调整描述，例如仅在有 `patch` 时给 `write_file` 增加相关提示。清洗器处理部分联合类型、顶层组合子和不规范的参数键。执行时 `unrename_tool_args` 会尝试把 `_filter` 等键还原为原始值。
- **工具名称**与参数键分别处理。适配器在请求内把 `orders.lookup` 等名称转换成合法别名，再把模型返回的别名映射回注册名。钩子和执行器使用注册名。
- **类型转换**依据声明尝试转换数字、布尔值和 JSON 容器。允许字符串时，`"001"`、`"true"` 等值保留原样。
- **校验范围**包括可检查的内置工具必填项，以及显式设置 `additionalProperties=False` 的简单自定义对象中的未知字段。延迟调用另有必填项检查。执行器不会完整执行每条 JSON Schema 约束，业务处理器仍需校验必填值、格式、权限和资源归属。
- **调用结果**中，`execute` 和 `aexecute` 返回字符串。对应的 `*_detailed` 方法返回 `ToolExecutionResult`，包含 `tool_name`、`output`、`status`、`duration_ms`、`error` 和 `blocked`。状态包括 `ok`、`error`、`blocked`、`interrupted`。

### 超时、输出与并发

`execution_timeout` 以秒为单位，默认不限时。异步执行器通过工作线程调度同步处理器，原生协程在当前事件循环执行。配置超时后，执行器为本次处理器建立子中断令牌。超时会取消该令牌并舍弃迟到结果。同步函数可能继续运行，外部写入也不会自动撤回。写操作应在提交前检查 `ctx.interrupt_token`，由业务系统提供幂等保证。

处理器可返回字符串或字典，`tool_result(...)` 和 `tool_error(...)` 可用于构造 JSON 字符串。其他类型会触发返回值契约错误。默认对 JSON 中的长 `error` 字符串保留前 2,048 字符并追加截断标记。`max_result_size_chars` 单独限制处理器结果，超长文本截断，超长对象或数组转成有界错误。设置上限时应为图像数据和错误说明留出空间。

同一批调用只要包含 `clarify`、`delegate_task`、`todo_list`、`memory`、`skill_manage`、`write_file`、`patch`、`terminal`、`process_manage` 或 `execute_code`，整批按顺序执行。其他批次最多同时执行 8 项，结果按原始调用顺序回填。自定义工具和 MCP 调用可能并发，宿主需按资源协调写操作。

### 多模态结果

回合识别带 `_multimodal=True` 或 `__hermes_multimodal__=True` 标记且 `content` 为列表的结果。执行器先返回序列化字符串，`build_tool_result_message` 再恢复内容块。下面用单像素 PNG 验证 Responses 请求中图像和文字仍是独立块。

```python
from hermes_core import OpenAIClient, ToolRegistry
from hermes_core.agent.message_flow import build_tool_result_message
from hermes_core.tools import ToolExecutor

png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
registry = ToolRegistry()
registry.register(
    "preview", "images", {"description": "生成预览", "parameters": {"type": "object"}},
    lambda: {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "单像素预览"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
        ],
    },
)
raw = ToolExecutor(registry).execute("preview")
row = build_tool_result_message("preview", raw, "call_1")
history = [
    {"role": "user", "content": "预览图片"},
    {"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "preview", "arguments": "{}"}}
    ]},
    row,
]
with OpenAIClient(model="offline", api_mode="responses") as client:
    request = client.build_responses_request_kwargs(history, tools=registry.get_definitions())
assert [part["type"] for part in request["input"][-1]["output"]] == ["input_text", "input_image"]
```

Anthropic 将图片放进 `tool_result` 内容，Gemini 将函数结果与图片块放在同一用户轮。Chat 工具消息仅保留文本并为非文本块写入省略提示。媒体数据本身不会经过文本脱敏，发送前由宿主确认可见范围。普通 JSON 即使带有 `content` 字段，也需要上述标记才能展开。MCP 原生结果和批量 `tool_call` 使用各自的结果包装，不能假定会恢复成上述图像块。

## 3. 内置工具的使用边界

| 入口 | 行为与限制 |
| --- | --- |
| `read_file`、`search_files` | 根目录来自 `workspace_dir` 及 `approval.workspace_roots`。配置后检查解析路径和符号链接入口。未配置时没有工作区包含检查。文本读取带行号，拒绝特定敏感文件、特殊设备和二进制文件。内容搜索可使用 `rg` 或 Python 回退路径 |
| `write_file`、`patch` | 写入受审批策略控制。单文件写入使用临时文件替换，保留已有文件权限。`patch` 支持替换和 V4A 多文件补丁，先校验操作，失败时尝试回滚。检查返回的匹配策略、警告和回滚结果 |
| `terminal`、`process_manage` | 前台和后台命令均使用终端后端。后台会话按任务归属管理，支持 `list`、`poll`、`log`、`wait`、`kill`、`write`、`submit`、`close`、`handoff`。`close` 关闭标准输入，终止进程使用 `kill` |
| `execute_code` | 在宿主子进程执行 Python，默认 120 秒，最多 300 秒。`hermes_tools` 桥接仅提供已启用的文件工具和 `terminal`，每次脚本最多 50 次桥接调用。非本地终端后端默认拒绝宿主 Python，开启 `allow_host_code_execution` 前需评估宿主隔离 |
| `skills_list`、`skill_view`、`skill_manage` | 指令正文整体读取，`skill_view` 不接受 `offset` 或 `limit`。`operations` 支持 `create`、`edit`、`patch`、`write_file`、`remove_file`、`delete`。编辑正文时保留未修改的附件 |
| `memory`、`todo_list` | 记忆可使用 `list`、`read`、`search` 查询，写入支持 `add`、`patch`、`remove`、`write`、`append`。待办清单保存在独立的 `TodoStore` 中 |
| `session_search` | 只检索所注入的存储。`ScopedSessionStore` 划分租户，同一租户内的成员可见范围由宿主在[存储视图](./persistence-skills-curator.md)统一限制 |
| `clarify` | 支持单题或最多 5 题，单题最多 4 个选项。通过 `ClarifyHandler` 获取宿主答复 |
| `delegate_task` | 可传单个任务或一批任务。`leaf` 与 `orchestrator` 的权限由委派策略控制。`output_schema` 用于检查子任务结果 |

文件修改锁由同一注册表及其克隆共享。独立注册表、外部编辑器、终端和其他进程不会自动加入这把锁。共享工作目录时，参阅[单机多进程工作区协调](./local-sqlite-workers.md)。涉及执行环境和读写策略时，参阅[子智能体与终端](./subagents-and-terminals.md)、[安全与审批](./security-and-approval.md) 和[持久化与技能](./persistence-skills-curator.md)。

## 4. 延迟工具发现

当工具声明占用较多上下文时，设置 `AgentConfig(defer_tool_search=True, ...)`。这会让解析器采用 `ToolSearchConfig(enabled="on")`。默认保留内置工具，业务和 MCP 工具通常可以折叠。仅启用内置工具时，可能不会生成桥接声明。注册时用 `deferrable=False` 保持直接展示。底层 `defer_tools` 显式点名的工具优先折叠。延迟展示仅控制发送给模型的声明，权限应在工具集、钩子和处理器中控制。

`ToolSearchConfig` 供底层组装函数和 `ToolExecutor` 使用。默认 `enabled="off"`。当前 `"auto"` 与 `"on"` 在存在可折叠声明时都会启用。`threshold_pct` 默认 5%，与 `listing_max_tokens` 默认 4,000 共同限制目录长度。目录附在 `tool_search` 的描述中，`listing="off"` 可省略它。

| 模型调用 | 参数与结果 |
| --- | --- |
| `tool_search` | `queries` 最多 7 个查询，`limit` 默认 5，上限 25。结果中 `matches` 给出候选名，`loaded` 表示可直接调用。兼容单个 `query` |
| `tool_describe` | `names` 最多 10 项，返回候选工具的描述与参数。直接展示的工具无需再查询 |
| `tool_call` | `calls` 为含 `name` 和 `arguments` 的对象列表。仅可调用延迟工具。单项返回目标结果，多项返回 `results` 数组，需逐项检查 |

搜索会拆分驼峰名称，对英语做 Snowball 词干处理，对连续汉字生成单字和相邻双字。匹配综合工具名称、说明、`search_hint`、动作词和 BM25 评分。`SearchLedger` 在每轮开始时重置。连续 3 个查询未发现新名称会收到提示，连续 6 个之后该轮后续搜索会被拒绝，出现新名称则清零。

下面的例子展示底层组装与执行。搜索和执行都使用折叠前的完整目录，只有 `assembly.tool_defs` 用于发送给模型。

```python
import json
from hermes_core.tools import (
    SearchLedger, ToolExecutor, ToolRegistry, ToolSearchConfig, assemble_tool_defs,
    resolve_tool_definitions,
)

registry = ToolRegistry()
registry.register(
    "orders_lookup", "orders",
    {
        "description": "查看订单状态",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    lambda args: {"order_id": args["order_id"], "status": "open"},
)
catalog = resolve_tool_definitions(registry)
cfg = ToolSearchConfig(enabled="auto")
assembly = assemble_tool_defs(catalog, registry=registry, context_length=128_000, config=cfg)
assert assembly.activated and assembly.deferred_count == 1
executor = ToolExecutor(registry, tool_search_config=cfg)
ledger = SearchLedger()


def call(name, args):
    return json.loads(executor.execute(name, args, catalog=catalog, search_ledger=ledger))


hits = call("tool_search", {"queries": ["订单状态"]})
assert "orders_lookup" in hits["results"][0]["matches"]
schema = call("tool_describe", {"names": ["orders_lookup"]})
assert "order_id" in schema["tools"]["orders_lookup"]["parameters"]["required"]
reply = call("tool_call", {"calls": [{"name": "orders_lookup", "arguments": {"order_id": "001"}}]})
assert reply["status"] == "open"
```

更多细节见 [tool_search.py](../hermes_core/tools/tool_search.py) 与 [原生加速一致性测试](../tests/test_native_parity.py)。

## 5. 接入 MCP

`MCPServerConfig` 指定一个服务。配置传给 `AIAgent` 时只会创建管理器。进入 `with` 或 `async with` 后自动尝试连接，也可手动调用 `connect_mcp()` 或 `await aconnect_mcp()`。两种入口在正常返回后都会刷新 Agent 的工具定义。

| 传输 | 配置 | 运行时行为 |
| --- | --- | --- |
| `stdio` | `command` 必填，按需提供 `args` 和 `env` | 由 MCP SDK 启动子进程。空 `env` 会转成 `None`，实际子进程环境还取决于 SDK |
| `streamable_http` | `url` 必填，按需提供 `headers` | 优先向支持的 SDK 传入独立异步 HTTP 客户端，旧版接口使用地址、超时及请求头 |
| `sse` | `url` 必填，按需提供 `headers` | 若 SDK 支持 `httpx_client_factory`，注入匹配的客户端工厂 |

适配器自行构建的 MCP HTTP 客户端使用 `trust_env=False` 和 `follow_redirects=False`。SDK 兼容分支可能采用自身默认值。`timeout_seconds` 默认为 30 秒，首次打开、初始化和分页发现共用这个时限。单次工具调用另有相应超时。

### 发现、筛选与调用

服务端原始名称经小写化和字符清洗后生成 `mcp_<server>_<tool>`。过长名称截断并附加摘要，同一服务内的重复名称会加数字后缀。用 `MCPToolInfo.registered_name` 获取最终注册名。管理器把工具注册到 `mcp-<服务名>` 并添加服务名别名。某台服务发生名称冲突时，撤销该服务本次注册。

`blocked_tools` 优先于 `allowed_tools`。两者支持原始名称和规范化名称的区分大小写通配匹配。`allowed_tools=None` 表示不设允许列表，空元组表示不允许任何工具。`MCPToolInfo.warnings` 记录描述扫描命中的规则。扫描告警和 `read_only`、`destructive`、`idempotent` 提示仅提供参考，宿主应自行实施授权和审批。

`format_mcp_tool_result` 优先读取内容块，其次读取结构化结果，默认以 50,000 字符为正文截断预算。原生图像、音频块会转成文字说明。若需要把原始媒体交给模型，请让宿主工具显式构造第 2 节的多模态结果。

下面仅定义连接函数。调用方提供实际服务地址、认证信息和模型路由后再运行。必需服务建议启用 `raise_on_error=True`，并单独确认所需工具已被发现。

```python
from hermes_core import AgentConfig, AIAgent, MCPServerConfig, ProviderConfig


async def discover_tickets(url: str, token: str, route: ProviderConfig) -> list[str]:
    service = MCPServerConfig(
        name="tickets",
        transport="streamable_http",
        url=url,
        headers={"Authorization": f"Bearer {token}"},
        allowed_tools=("get_ticket", "list_tickets"),
        timeout_seconds=15,
    )
    config = AgentConfig(provider=route, mcp_servers=(service,), enabled_toolsets=("mcp-tickets",))
    agent = AIAgent(config)
    try:
        discovered = await agent.aconnect_mcp(raise_on_error=True)
        tools = discovered["tickets"]
        if not any(t.original_name == "get_ticket" for t in tools):
            raise RuntimeError("缺少 get_ticket")
        return [t.registered_name for t in tools if t.registered_name in agent.enabled_tool_names]
    finally:
        await agent.aclose()
```

### 连接生命周期

- 默认 `raise_on_error=False`。服务连接失败时管理器记日志并为该服务返回空列表，继续连接其余服务。空列表也可能表示过滤后没有工具，可结合 `agent.mcp_manager.status()` 和日志判断。
- 同步连接按需启动管理器私有事件循环线程。异步连接绑定调用方的事件循环。每个连接由同一个任务打开并退出传输及会话。必须在所属事件循环退出前完成清理，循环内使用 `await agent.aclose()` 或 `await manager.aclose_all()`。
- `add_server(config)` 对相同配置不做改动。替换同名配置会下架原工具，创建待连接的新客户端。`remove_server(name)` 下架工具并安排关闭，`await aremove_server(name)` 可等待关闭完成。直接修改管理器后，还要在回合边界重新连接或调用 `agent.refresh_tools()`。
- 发现过程支持不同 SDK 的分页参数。检测到重复游标时停止并报告错误。后台连接异常后，可以重新调用连接方法。子智能体默认不继承 MCP 工具，开启继承后使用受限的注册项，不会自行重开服务。

实现和回归见 [MCP 客户端](../hermes_core/tools/mcp/client.py)、[连接管理器](../hermes_core/tools/mcp/manager.py)、[生命周期测试](../tests/test_mcp_lifecycle.py) 和 [stdio 集成测试](../tests/test_tools.py)。

## 6. Hook 的调用时机与返回值

通过 `AIAgent(config, hook_registry=hooks)` 注入 `HookRegistry`。同步与异步回调均按 `priority` 从小到大执行，同值按注册顺序。`register` 返回可重复调用的注销函数，`on` 可作装饰器，`unregister_owner` 一次移除某个所有者的全部注册。回调可声明需要的具名参数，或用 `**kwargs` 接收更多字段。

| 钩子 | 调用时机与常用字段 |
| --- | --- |
| `on_session_start` | 初次创建、恢复或重置会话后，提供 `session_id`、`model`、`parent_session_id` |
| `pre_llm_call` | 每轮开始、追加本轮用户消息之前。可用 `context` 追加用户上下文，或用 `action="block"` 阻断本轮 |
| `post_llm_call` | 主回合成功收尾时，包含最终模型、`final_response`、`messages`、`usage` 与 `api_calls`。中途工具步骤和重试不会逐次触发 |
| `pre_tool_call` | 注册工具通过入口检查后，处理器执行前。包含 `tool_name`、`args`、`ctx` 和各层调用标识 |
| `post_tool_call` | 处理器返回、报错或被前置钩子阻断后。读取 `status`、`duration_ms`、`result`、`error`。参数解析失败、未知工具等早退路径可能不会触发 |
| `pre_auxiliary_call` | 执行辅助模型前，包含 `task`、`model`、`message_count` 等 |
| `post_auxiliary_call` | 辅助模型调用结束后，包含 `success`、`usage`、`duration_ms`、`error` |
| `on_event` | 实例及回合的事件回调之后，接收 `event`。逐次用量看 `USAGE`，失败与中断看 `TURN_END` |
| `on_session_end` | 重置旧会话或释放 Agent 资源时，提供会话标识与消息副本 |

### 如何编写可复用的工具策略

对普通注册工具，`pre_tool_call` 返回 `None` 或 `True` 放行。返回 `{"args": ...}` 会替换整份参数，后续钩子可以看到改写结果。返回 `{"action": "block", "message": "..."}` 会阻断调用。回调异常、配置的超时、非法非映射返回值和错误形状的参数替换会阻断执行。

`tool_search` 和 `tool_describe` 以桥接工具名进入钩子，`tool_call` 以目标工具名执行。`ContextEngine` 工具有独立的派发路径，使用 `None` 放行和 `action="block"` 拒绝最容易保持一致。引擎路径收集钩子返回值后再应用修改，不能依赖与注册工具相同的参数改写链。

```python
import json
from hermes_core import HookRegistry, ToolExecutionContext, ToolRegistry
from hermes_core.tools import ToolExecutor

hooks = HookRegistry(callback_timeout=2)
seen = []


@hooks.on("pre_tool_call", priority=10, owner="policy")
def cap_rows(tool_name, args):
    if tool_name == "lookup":
        return {"args": {**args, "limit": min(int(args.get("limit", 20)), 20)}}


@hooks.on("pre_tool_call", priority=20, owner="policy")
def require_tenant(tool_name, ctx):
    if tool_name == "lookup" and not ctx.metadata.get("tenant_id"):
        return {"action": "block", "message": "缺少租户身份"}


@hooks.on("post_tool_call", owner="metrics")
def record(tool_name, status):
    seen.append((tool_name, status))


registry = ToolRegistry()
registry.register("lookup", "orders", {"description": "查看订单列表"}, lambda args: args)
ctx = ToolExecutionContext(registry=registry, hook_registry=hooks)
executor = ToolExecutor(registry)
assert executor.execute_detailed("lookup", {"limit": 500}, ctx).blocked
ctx.metadata["tenant_id"] = "team-a"
result = executor.execute_detailed("lookup", {"limit": 500}, ctx)
assert json.loads(result.output) == {"limit": 20}
assert seen == [("lookup", "blocked"), ("lookup", "ok")]
assert hooks.unregister_owner("policy") == 2
```

`callback_timeout` 默认是 `None`。`pre_tool_call` 默认在出错时阻断，其他钩子的异常通常记录后跳过。注册工具的 `post_tool_call` 可以返回含字符串 `result` 的字典替换结果，替换值会再次检查长度。钩子能够接触原始参数和宿主协作者，替换值应由钩子自行脱敏。事件可能来自工具工作线程，宿主回调应尽快返回并保护共享状态。

参阅 [HookRegistry](../hermes_core/runtime/hooks.py)、[ToolExecutor](../hermes_core/tools/executor.py)、[工具回归测试](../tests/test_tool_regressions.py) 和[与主分支的差异](./main-tracking.md)。
