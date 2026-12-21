# 系统架构与执行边界

`hermes_core` 是进程内 SDK。宿主在分配好租户、会话与工作区后创建 `AIAgent`。Agent 负责模型请求、工具调用、上下文管理和会话写入。跨进程调度、身份验证、外部系统幂等和工作区隔离由宿主实现。

[快速入门](./quickstart.md) · [配置与热更新](./configuration.md) · [API 参考](./api-reference.md) · [单机多进程共享 SQLite](./local-sqlite-workers.md) · [main 源码对照](./main-tracking.md#mapping)

## 1. 从宿主到执行环境

```mermaid
flowchart TD
    Host["宿主应用与调度器"] --> Config["AgentConfig 与注入组件"]
    Config --> Agent["AIAgent"]
    Agent --> Sync["run_turn_loop"]
    Agent --> Async["arun_turn_loop"]
    Sync --> Provider["模型适配器"]
    Async --> Provider
    Sync --> Tools["ToolRegistry 与 ToolExecutor"]
    Async --> Tools
    Tools --> Gate["ApprovalGate 与 ClarifyGate"]
    Tools --> Builtin["文件、终端、技能及其他内置工具"]
    Tools --> MCP["MCP 服务"]
    Tools --> Child["DelegationRunner 与子 Agent"]
    Agent --> Context["ContextEngine 与辅助模型"]
    Agent --> Store["会话、记忆和技能存储"]
    Agent --> Events["StreamEvent 与 HookRegistry"]
    Events --> Host
```

| 代码位置 | 主要责任 |
| --- | --- |
| [agent/core.py](../hermes_core/agent/core.py) | 装配实例、恢复会话、控制回合和资源生命周期 |
| [agent/loop.py](../hermes_core/agent/loop.py) 与 [agent/async_loop.py](../hermes_core/agent/async_loop.py) | 同步、异步模型迭代和工具批次。共享请求准备、回复合并、用量和压缩提交逻辑 |
| [providers](../hermes_core/providers/) | Chat Completions、Responses、Anthropic Messages、Google GenAI 的请求适配、终态解析和错误分类 |
| [tools](../hermes_core/tools/) 与 [approval](../hermes_core/approval/) | 工具发现、参数检查、前后钩子、审批、澄清和执行 |
| [terminal_backends](../hermes_core/terminal_backends/) | 本地终端、可扩展的后端基类、后台进程归属与清理 |
| [persistence](../hermes_core/persistence/) | 会话、记忆与技能的内存实现，SQLite 会话和目录技能实现 |
| [runtime](../hermes_core/runtime/) | 扩展协议、回合上下文、中断令牌、钩子、脱敏和超时工具 |
| [_accel.py](../hermes_core/_accel.py) 与 [rust/src](../rust/src/) | 选择 Rust/PyO3 加速或 Python 实现，涵盖文本处理、检索、令牌估算等 |

宿主通过构造参数注入配置、存储与凭证。内核不从 `.env`、`config.yaml` 或 `~/.hermes` 获取配置。本地终端保留最小 `PATH` 查询。模型和 MCP 的 SDK 是核心依赖，对应适配器在需要时才导入。

## 2. 一次回合如何执行

`chat()` 和 `run_conversation()` 进入同步循环。`arun_conversation()` 和 `astream()` 进入原生异步循环。一次回合可以发出多次模型请求。一次迭代也可能因重试或协议恢复产生多次请求。

```mermaid
flowchart TD
    Start["获取回合锁，创建中断子令牌"] --> Prepare["解析工具和提示词，修复历史，执行前置钩子"]
    Prepare -->|阻断| Failed["结束回合并报告原因"]
    Prepare -->|允许| Input["加入用户消息，发出 TURN_START"]
    Input --> Budget{"中断与预算检查"}
    Budget -->|已中断| Failed
    Budget -->|预算可用| Context["必要时压缩，构造出站副本"]
    Budget -->|预算已用尽| Grace{"刚产生工具结果且尚未收尾"}
    Grace -->|否| Failed
    Grace -->|是| Summary["本次请求禁用工具并附上临时总结指令"]
    Context --> Request["请求模型并转发流式事件"]
    Summary --> Request
    Request -->|可恢复错误| Retry["退避、压缩、修复或切换路由"]
    Retry --> Request
    Request -->|无法恢复| Failed
    Request -->|收到响应| Account["记录本次用量并检查结束原因"]
    Account -->|工具调用不完整| Failed
    Account -->|完整工具调用| Batch["执行工具，按原顺序记录结果并加入纠偏消息"]
    Batch --> Budget
    Account -->|允许恢复的空回复或截断文本| Budget
    Account -->|恢复用尽或内容过滤| Failed
    Account -->|完整回答| Finish["合并续写，更新历史和回合状态"]
    Finish -->|仍有可处理的纠偏消息| Budget
    Finish -->|完成| Done["发出 TURN_END"]
    Failed --> Done
```

- **预检**。`pre_llm_call` 在加入本轮用户消息前运行。钩子可阻断请求，或把额外上下文加入用户消息。被阻断时可能先收到 `ERROR` 和 `TURN_END`，此时没有 `TURN_START`。
- **迭代预算**。默认顶层预算按回合重建。调用方注入的预算可跨回合复用。预算耗尽后，仅允许刚结束工具批次的当前回合额外请求一次无工具总结。总结指令只存在于该次请求副本。
- **路由**。主路由失败后，错误分类决定重试、调整输出上限、压缩或切换到下一个备用路由。同一回合后续迭代可沿用成功的备用路由。下一回合重新从主路由开始，并恢复相应的上下文窗口。
- **恢复上限**。每条路由的普通重试由 `max_retries` 控制。上下文溢出每次迭代每条路由最多强制压缩 2 次。正常停止却没有文本和工具调用时，常规迭代最多重试 2 次并退还对应预算。纯文本因长度截断时，剩余预算允许的情况下最多续写 4 次。
- **终态**。不完整的工具调用不会交给处理器。若回复仍为空、被过滤或续写后仍截断，检查 `TurnResult.failure_reason` 和可能保留的部分文本。宿主应同时处理调用抛出的异常及异步任务取消。

## 3. 提示词、记忆和压缩

[提示词构建器](../hermes_core/agent/prompt_builder.py) 在首次使用时按顺序组装三层内容。恢复已有会话时，优先使用已保存的系统提示词。

| 层 | 来源 |
| --- | --- |
| 稳定前缀 | 默认身份或 `system_prompt`、工具使用指导、适用的模型规则 |
| 会话上下文 | 调用方提供的 `system_message` 和显式工作区中的项目规则 |
| 会话快照 | 技能索引、记忆、`system_prompt_append`、工作区、终端、日期与模型信息 |

项目规则按首个有效来源加载。先查 `.hermes.md` 或 `HERMES.md`，再查 `AGENTS.override.md`、`AGENTS.md` 或 `agents.md`，接着查 `CLAUDE.md` 或 `claude.md`，最后尝试合并 `.cursorrules` 与 `.cursor/rules/*.mdc`。未指定工作区时跳过项目规则发现。

同一会话内，已构建的提示词保持字节稳定。新发现的子目录规范附在工具结果中。`steer()` 排队的纠偏消息作为独立用户消息送入后续迭代。成功压缩时重新构建提示词并解析工具。显式调用 `reconfigure(refresh_prompt=True)` 清空这两项缓存，下一回合按新配置构建。缓存命中率取决于服务端和具体请求。

### 长历史与协议转换

默认上下文引擎在成功回合结束且历史达到 32 行时，为该实例保留[历史索引](../hermes_core/agent/_transcript.py)。下一轮先验证上一轮新增的消息，复用已验证的调用 ID、令牌估算和发送模板。模型仍收到完整请求，回调和调用方得到独立副本。索引随 Agent 释放，长会话会占用额外内存。外部历史覆盖、需要修复的序列、路由切换、压缩、配置和会话变更都会使已有索引失效。自定义上下文引擎走完整流程。

[Rust 批处理](../rust/src/messages.rs)处理普通文本令牌估算、嵌套消息复制、Chat 纯文本投影和简单工具声明。含共享可变引用的历史快照、需要处理可空联合类型的声明等交回 Python。工具声明在每次请求时重新转换，索引不保存模型答案。

### 默认压缩器

`DefaultContextEngine` 使用最近一次请求的输入量与当前消息估算值中的较大者。默认阈值为窗口的 75%，目标为 50%。例如两次请求分别使用 13000 和 13200 个输入令牌，累计用量为 26200，最后一次的实测输入量仍为 13200。对于 32000 的窗口，只有当前估算量或最近输入量达到 24000 才会触发常规阈值压缩。

1. 常规压缩先处理受保护尾部之前的重复和过长工具结果。若裁剪已满足条件，直接返回。
2. 按工具调用及其结果的边界切分。默认优先保护开头 3 条与末尾 6 条非系统消息，结合令牌预算和最近用户消息调整范围。
3. 必要时通过 `AuxiliaryClient` 摘要中间部分。摘要不足、调用失败或处于冷却期时可使用静态摘要。记忆和待办信息可随摘要一同注入。
4. 重组消息并修复工具配对。强制压缩时还可裁剪超长工具输出。实际保留量可能超过目标比例。

异步循环在工作线程计算压缩结果，默认压缩器的可变状态使用副本。提交由原回合检查会话、版本和中断状态，过期结果不能改写新会话。手动调用 `compress_now(messages=...)` 使用独立引擎处理外部记录。省略 `messages` 时才更新活动会话。

### 消息如何回放

[消息处理函数](../hermes_core/agent/message_flow.py) 合并相邻用户或助手消息，清理孤立结果和没有对应结果的工具调用。中断时若最后一条是工具结果，可追加隐藏助手消息。请求组装会复制待发送的数据、清除内部字段并规范化工具参数。

模型返回重复或空工具 ID 时，回合循环为本次调用分配唯一 ID，按相同标识关联原生协议块与工具结果。续写合并后，Anthropic 与 Gemini 的回放文本同步更新，Responses 按完整正文重建消息。协议限制见[模型与网关](./providers.md)。

## 4. 工具、子任务和执行位置

- **工具来源**。未注入工具注册表时，Agent 注册内置工具。MCP 服务发现的工具写入当前注册表。自定义 `ContextEngine` 也可以提供工具。动态注册后用 `refresh_tools()` 刷新可用定义。
- **并发与顺序**。可并发批次的同步路径使用线程池，异步路径使用信号量，两者每批最多同时执行 8 项。结果按模型请求顺序写入。只要同批包含 `write_file`、`patch`、`terminal`、`process_manage`、`execute_code`、`clarify`、`delegate_task`、`todo_list`、`memory` 或 `skill_manage`，整批顺序执行。
- **执行限制**。工具注册项支持 `execution_timeout` 与 `max_result_size_chars`。超时向处理器发出协作取消。同步函数可以继续运行到返回。超长文本会裁剪，超限 JSON 对象和数组会返回受限错误结果。
- **审批**。`pre_tool_call` 默认在异常或超时时阻断。需要审批时，处理器缺失、抛错或超时会拒绝操作。自定义工具需根据自身副作用调用合适的检查。
- **执行位置**。内置终端在本机运行。注入自定义终端后端时，宿主还要确认文件工具、代码执行与 MCP 服务所在的机器和目录。独立进程与外部编辑器不会共享注册表的文件编辑锁。

子任务继承经裁剪的工具集合，并按自己的路由选择窗口与摘要归属。子任务预算受父级剩余预算与局部上限共同约束。输出格式校正也消耗预算。宿主需分别检查任务状态、`schema_valid` 和 `correction_status`。子进程通过任务 ID 区分归属，允许保留的进程可移交父任务。详见[子任务与终端](./subagents-and-terminals.md)。

## 5. 并发、事件与取消

| 机制 | 作用范围与限制 |
| --- | --- |
| `_turn_lock` | 单个 Agent 内的同步和异步回合、同步手动压缩、会话重置和热更新按到达顺序共用一把非重入锁。异步等待不占工作线程。工具与回调内不要等待同实例的下一回合 |
| `_state_lock` | 实例内的状态锁，保护配置引用、客户端、待处理指令和活动子任务 |
| `InterruptToken` | 每个回合挂接独立子令牌。父级中断向下传播，子任务超时触发自身令牌 |
| `async_loop.py` | 四种内置协议可直接等待异步 SDK。阻塞模型、工具、存储可指定[各自的线程池](./configuration.md#execution-pools)。同一回合按顺序等待每次持久化。事件回调及未配置超时的同步钩子仍可能阻塞事件循环 |
| `async_bridge.py` | 单个流每次最多取出已到达的 64 条事件，逐条按序交付，不等待凑批。积压达到 1024 条时工作线程等待。事件循环内同步突发可暂时超过该水位。没有订阅者的默认 Agent 跳过文本和推理增量事件的构造 |

实例回调、单次调用回调与 `astream()` 都能收到审批、澄清及子任务通知。通过 `turn_id` 和 `tool_call_id` 关联交互。事件总线传递通知，宿主通过相应处理器返回决定。

`TEXT_DELTA` 和 `THINKING_DELTA` 的 `data["attempt_id"]` 标识模型请求。同一迭代发出部分内容后再次请求时，先发出 `STATUS`，其 `data["phase"]` 为 `stream_reset`。消费者应清空该迭代的旧预览，再接收新请求的增量。见[流式调用示例](./quickstart.md)。

提前停止消费时显式等待 `stream.aclose()`。关闭已经结束的旧流不会中断下一轮。调用 `agent.close()` 或 `await agent.aclose()` 会拒绝新回合，并对正在执行的回合请求硬取消。活动回合退出时再释放 SDK 自建资源。宿主注入的客户端、终端与存储由宿主在回合结束后关闭。

## 6. 持久化与宿主调度

每次收到模型响应时，循环会累加本轮和实例用量，并向存储提交用量增量。后续失败或中断不会撤销已记录的用量。辅助模型、子任务和父回合各有统计边界。辅助请求可通过 `pre_auxiliary_call` 和 `post_auxiliary_call` 单独观察。

内置后端将系统提示词与非系统消息分开保存，`_hermes_system_message` 保留重建提示词所需的会话级指令。常规消息按条追加，压缩和完整历史替换使用消息版本检查。`completed` 只描述模型回合。存储异常时 `TurnResult.metadata` 和 `TURN_END.data` 会附带 `persisted=False`、`persistence_errors` 和 `message_revision`。补写前应确认原始操作、版本及数据是否已经提交。

**跨进程调度由宿主负责。** 单机多进程可以共享本地 SQLite 文件，各进程独立打开连接。按 `(tenant_id, session_id)` 串行调度完整回合。不同会话可能写同一物理工作区时也需协调。宿主领取执行权后再加载最新历史，长时间推理、审批和工具操作在数据库写事务之外进行。参见[单机多进程共享本地 SQLite](./local-sqlite-workers.md)。

## 7. 如何验证

| 关注点 | 本仓库测试 |
| --- | --- |
| Python 版本、包边界、环境读取、空环境导入和公开导出 | [test_invariants.py](../tests/test_invariants.py) |
| 关闭、回调归属、配置和子任务预算 | [test_lifecycle_regressions.py](../tests/test_lifecycle_regressions.py) |
| 取消与压缩、用量、续写、路由重试及保存异常 | [test_turn_consistency.py](../tests/test_turn_consistency.py) |
| 客户端协议终态、工具参数与原生回放 | [test_provider_regressions.py](../tests/test_provider_regressions.py) |
| SQLite 版本冲突与增量更新 | [test_store_consistency.py](../tests/test_store_consistency.py) |
| 工具执行与 MCP 生命周期 | [test_tool_regressions.py](../tests/test_tool_regressions.py) 和 [test_mcp_lifecycle.py](../tests/test_mcp_lifecycle.py) |
| 四种协议的异步传输、预热与中断 | [test_native_async_providers.py](../tests/test_native_async_providers.py) |
| 回合排队、线程池隔离与取消后的写入顺序 | [test_execution_pools.py](../tests/test_execution_pools.py) |
| 长会话索引、协议转换和消息副本 | [test_transcript_index.py](../tests/test_transcript_index.py) |
| 原生扩展与 Python 回退的一致性 | [test_native_parity.py](../tests/test_native_parity.py) |

```bash
uv run --frozen pytest
uv run --frozen ruff check hermes_core tests examples
env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -B -c "import hermes_core; print(hermes_core.__version__)"
```
