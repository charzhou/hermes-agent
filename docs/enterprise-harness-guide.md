# 宿主应用集成指南

[文档中心](./index.md) · [本地 SQLite 多进程](./local-sqlite-workers.md) · [部署蓝图](./enterprise-deployment-blueprint.md) · [main 差异](./main-tracking.md)

宿主负责把应用中的一次请求转成一个可追踪的回合。它先验证用户和会话归属，再领取共享资源，按租户组装 `AIAgent`，最后处理回复、保存异常和外部副作用。SDK 在进程内执行回合。HTTP 服务、定时调度、授权、审计存储和消息投递都由应用实现。

## 1. 先选择会话的所有者

| 部署方式 | 会话如何运行 | 宿主负责的隔离 |
| --- | --- | --- |
| 桌面端、IDE 或一个后台进程 | 同一会话的请求排队，独占期间可以复用一个热实例 | 钥匙串或凭证服务、可访问的文件、审批 UI、定时任务与前台请求之间的排队 |
| 单机多个独立进程 | 同一台设备各自打开本地 SQLite，成功领取后再恢复会话 | 按会话和重叠写入范围协调，交接后销毁旧实例。参见[领取示例](./local-sqlite-workers.md) |
| 跨主机 Worker | 调度器分配执行权，Worker 经注入的 `SessionStore` 加载历史 | 调度租约、失效处理、鉴权、持久化、去重与执行环境。SDK 没有内置 PostgreSQL 或远程沙箱服务 |

```mermaid
sequenceDiagram
    participant UI as 桌面或服务入口
    participant H as 宿主
    participant S as 会话存储
    participant A as AIAgent
    UI->>H: 请求与业务请求 ID
    H->>H: 验证身份、检查重复请求、取得会话与工作区执行权
    H->>A: 创建实例或复用独占的热实例
    A->>S: 新实例读取已有历史或创建会话
    A-->>H: 输出事件、工具和交互请求
    H-->>UI: 按用户权限转发
    UI-->>H: 审批、澄清或中断
    H-->>A: 回复处理器或请求停止
    A->>S: 追加消息、更新提示词或用量
    A-->>H: TurnResult 或 TURN_END
    H->>H: 核对结果，完成清理或标记待核对
    H-->>UI: 业务完成状态
```

**会话标识和租户标识都从已授权的业务记录取得。** `ScopedSessionStore` 约束会话访问。两个用户共用同一租户时，还需要应用层校验谁能查看和恢复哪个会话。记忆、技能库、终端、MCP 身份和工作区有各自的授权范围。

## 2. 热实例复用与冷恢复

同一会话固定归属一个进程时，可以保留工具状态、网络客户端和会话内审批。恢复时用同一租户和 `session_id` 从存储读取消息、已缓存的系统提示词与累计用量。仅靠恢复历史无法还原进程表、进行中的流、待答审批或内存里的工具状态。配置模板、密钥与连接由宿主重新装配，单独存放，勿把凭证写入 `metadata`。

### 复用连接和线程池

在每个 Worker 的事件循环内，按租户、凭证、路由和 TLS 策略创建客户端。接单前可以[预热异步 SDK](./providers.md#async-clients)。将共享客户端作为 `llm_client` 注入，等所有借用者退出后由宿主统一关闭。共享客户端不会共享各 Agent 的历史、工具或审批状态。不同认证身份应使用不同客户端。

按上游配额、HTTP 连接池上限和本机负载限制活跃请求数，单独控制排队任务总数。可把同步模型、工具和数据库分别放入 [ExecutionPools](./configuration.md#execution-pools)。若每个会话都创建一组线程池，线程数会随会话数增长。示例 [local_worker_pool.py](../examples/local_worker_pool.py) 展示了每个 Worker 各创建一组线程池的方式。

### 单进程会话池

下例在**一个事件循环**中使用。每个键有独立的锁，从借用到归还覆盖整个调用。等待中的任务也算借用者，空闲清理不能越过它们。回收时用同一把锁等待旧实例关闭。池只适用于进程始终持有会话执行权的场景。

```python
import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic

from hermes_core import AIAgent, AgentConfig, ProviderConfig, ScopedSessionStore, SessionStore, ToolRegistry


@dataclass
class Slot:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    agent: AIAgent | None = None
    borrowers: int = 0
    idle_since: float = field(default_factory=monotonic)


class AgentSessionPool:
    def __init__(self, build: Callable[[str, str], AIAgent]):
        self.build = build
        self.slots: dict[tuple[str, str], Slot] = {}
        self.closed = False

    @asynccontextmanager
    async def acquire(self, tenant_id: str, session_id: str):
        if self.closed or not tenant_id or not session_id:
            raise ValueError("会话池已关闭或缺少租户、会话标识")
        key = (tenant_id, session_id)
        slot = self.slots.setdefault(key, Slot())
        slot.borrowers += 1
        try:
            async with slot.lock:
                if slot.agent is None:
                    slot.agent = self.build(tenant_id, session_id)
                yield slot.agent
        finally:
            slot.borrowers -= 1
            slot.idle_since = monotonic()

    async def evict_idle(self, ttl_seconds: float = 900) -> None:
        for key, slot in list(self.slots.items()):
            if slot.borrowers or slot.lock.locked() or monotonic() - slot.idle_since < ttl_seconds:
                continue
            if self.slots.get(key) is not slot:
                continue
            async with slot.lock:
                if slot.agent is not None:
                    await slot.agent.aclose()
                    slot.agent = None
                if not slot.borrowers:
                    del self.slots[key]

    async def close_all(self) -> None:
        self.closed = True
        if any(s.borrowers or s.lock.locked() for s in self.slots.values()):
            raise RuntimeError("先等待借用者与回收任务结束，再重新调用 close_all")
        await self.evict_idle(ttl_seconds=0)


def make_pool(store: SessionStore, route_for: Callable[[str], ProviderConfig]):
    def build(tenant_id: str, session_id: str):
        config = AgentConfig(provider=route_for(tenant_id), session_id=session_id)
        return AIAgent(
            config,
            session_store=ScopedSessionStore(store, tenant_id),
            tool_registry=ToolRegistry(),
        )

    return AgentSessionPool(build)


async def run_pooled_turn(pool, tenant_id, session_id, prompt):
    async with pool.acquire(tenant_id, session_id) as agent:
        return await agent.arun_conversation(prompt)
```

- `route_for` 返回宿主已授权的 `ProviderConfig`。示例工厂是同步的，适用于已经解析好的配置和快速本地存储。远程密钥和慢查询应在异步装配阶段处理，并避免阻塞事件循环。需要离线验证时给 `build` 注入[快速入门的模拟客户端](./quickstart.md)。
- 只有冷启动会调用 `build`。轮换凭证时，可在独占借用期间执行 `await agent.areconfigure(provider=route)`。若原来显式注入了 `llm_client`，一并替换该客户端或传 `llm_client=None` 恢复工厂创建。宿主负责关闭自己创建的旧客户端。
- 工具从空注册表开始。桌面端确需文件操作时，按[工具手册](./tools-and-mcp.md)注册获准工具，提供 `workspace_dir` 和审批处理器。云端可注入[自定义执行后端](./subagents-and-terminals.md)。本地命令能访问的资源取决于操作系统权限。
- 实例池没有调度不同会话对同一工作区的写入，也没有业务幂等或持久化失败隔离。任务系统应在借用之前完成排队。遇到保存失败时暂停该会话的后续任务，保留可用于核对的结果和历史，确认修复后才继续。
- 停机时先停止接单、停止定时回收、等在途任务归还，再调用 `close_all()` 并关闭注入的存储。正在运行时调用 `close()` / `aclose()` 会请求中断并把清理推迟到回合退出。启用结束时蒸馏后，回收也可能触发模型和技能写入。

## 3. 定时任务分三步接入

1. **管理任务**。在交互实例上注册 `cronjob_manage` 等业务工具。由宿主绑定调用者，校验权限、时区、频率、指令和目标范围。创建、修改和删除都要经过业务授权。
2. **领取任务**。调度器为一次触发分配稳定的运行 ID。用 `(tenant_id, job_id, scheduled_time)` 去重，保存任务状态，协调它涉及的会话、工作区和技能目录。重试沿用同一业务标识。
3. **执行任务**。创建独立的无头实例，显式指定允许使用的工具。将执行结果与投递状态分开保存。通知失败时可以重投通知，避免重跑已完成的工具。

下面保留一个管理工具和一个执行函数。`manage` 是宿主提供的、已绑定当前用户及其授权范围的同步函数，返回可序列化的业务结果。执行函数使用宿主为此次运行分配的独立会话 ID，默认用空注册表，仅让模型处理传入内容。

```python
import asyncio
import json

from hermes_core import (
    AIAgent, AgentConfig, ApprovalConfig, LLMClient, ProviderConfig,
    ScopedSessionStore, SessionStore, ToolRegistry, TurnResult,
)


def register_cronjob_tool(registry: ToolRegistry, manage) -> None:
    def handle(args, ctx):
        action = args.get("action")
        if action not in {"create", "list", "delete"}:
            return json.dumps({"error": "unknown action"})
        if action == "create" and not (args.get("cron") and args.get("prompt")):
            return json.dumps({"error": "cron and prompt required"})
        if action == "delete" and not args.get("job_id"):
            return json.dumps({"error": "job_id required"})
        return json.dumps(manage(args, ctx.session_id), ensure_ascii=False)

    registry.register(
        name="cronjob_manage",
        toolset="automation",
        handler=handle,
        schema={
            "name": "cronjob_manage",
            "description": "创建、列出或删除当前用户获准管理的定时任务",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list", "delete"]},
                    "cron": {"type": "string"},
                    "prompt": {"type": "string"},
                    "job_id": {"type": "string"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    )


async def run_isolated_cron_job(
    *,
    tenant_id: str,
    run_session_id: str,
    prompt: str,
    provider: ProviderConfig,
    store: SessionStore,
    client: LLMClient | None = None,
    timeout_seconds: float = 120,
) -> TurnResult:
    if not run_session_id:
        raise ValueError("需要单独的定时任务会话 ID")
    config = AgentConfig(
        provider=provider,
        session_id=run_session_id,
        max_iterations=8,
        approval=ApprovalConfig(mode="deny"),
    )
    async with AIAgent(
        config,
        llm_client=client,
        session_store=ScopedSessionStore(store, tenant_id),
        tool_registry=ToolRegistry(),
    ) as agent:
        async with asyncio.timeout(timeout_seconds):
            return await agent.arun_conversation(prompt)
```

`deny` 会拒绝需要审批的操作，不能单独保证只读。若要查询告警，在定时实例单独注册受限的查询工具，不要把任务管理、交互澄清和可写终端一并交给它。省略 `memory_store` 使用实例的默认内存存储。超时、取消、`completed=False` 或 `metadata["persistence_errors"]` 都要进入核对流程。超时后仍须确认同步代码和外部任务是否已经停止。

## 4. 把事件流接入 UI

按授权后的业务请求绑定连接。流输出的临时文本按 `(session_id, turn_id, iteration)` 分组，重试时清除对应迭代，结束时用最终文本替换临时内容。下面只选取界面需要的字段，详细错误、思考内容、工具参数和结果不直接下发。回复正文的内容策略由宿主执行。

```python
from contextlib import aclosing

from hermes_core import AIAgent, EventType


async def stream_turn_to_ws(agent: AIAgent, user_text: str, send_json):
    end = None
    async with aclosing(agent.astream(user_text)) as stream:
        async for event in stream:
            key = dict(session_id=event.session_id, turn_id=event.turn_id, iteration=event.iteration)
            if event.type is EventType.TEXT_DELTA and event.text:
                await send_json(dict(key, kind="text", delta=event.text))
            elif event.type is EventType.STATUS and event.data.get("phase") == "stream_reset":
                await send_json(dict(key, kind="reset"))
            elif event.type in (EventType.TOOL_CALL_START, EventType.TOOL_CALL_END):
                await send_json(dict(key, kind=event.type.value, tool=event.tool_name))
            elif event.type is EventType.TURN_END:
                end = event
                await send_json(dict(
                    key, kind="done", text=event.text,
                    completed=bool(event.data.get("completed")),
                    interrupted=bool(event.data.get("interrupted")),
                    save_error=bool(event.data.get("persistence_errors")),
                ))
    if end is None:
        raise RuntimeError("未收到回合结束事件，请核对任务状态")
    return end
```

- `send_json` 是宿主提供的异步函数。慢消费者应有发送超时和断连策略。此例在断连抛错时关闭流。需要后台继续执行时，由独立任务持有流，UI 只订阅业务事件。
- 先验证用户有权控制当前回合，再把停止或纠偏路由到持有该回合的进程。`agent.interrupt(reason="user_cancelled", hard_cancel=True)` 请求停止当前回合及活动子代理。`agent.steer(message)` 将非空补充消息排队，通常在工具轮之后注入，返回 `True` 表示已入队。
- `APPROVAL_REQUIRED` 和 `CLARIFY_REQUIRED` 用于展示。宿主仍须注入对应处理器，在其中关联一次性请求、验证答复身份并设置时限。不能让等待审批的接口再次排队借用同一会话。模型切换和审批策略变更也应由服务端校验，客户端仅提交逻辑选择。

## 5. 审计和用量核对

| 信号 | 可以记录 | 限制 |
| --- | --- | --- |
| `pre_llm_call` | 回合 ID、候选模型、是否显式阻断 | 在主回合入口触发。鉴权与硬配额应由宿主在调用前完成 |
| `post_llm_call` | 成功路径的模型、回合用量与调用数 | 失败、中断和提前返回可能跳过，不能用它独立结算 |
| `pre_tool_call` / `post_tool_call` | 工具名、状态、耗时和关联 ID | 校验失败等早退路径未必有后置事件。重要写操作还需业务系统保存执行凭据 |
| `pre_auxiliary_call` / `post_auxiliary_call` | 辅助任务、模型、用量、错误和耗时 | 与主回合分开核对，避免漏掉压缩、智能审批和技能蒸馏等辅助调用 |
| `USAGE`、`TURN_END`、`TurnResult` | 逐次显示、回合汇总和持久化异常 | 同一份用量可能出现在多个信号里，按业务请求与回合去重 |
| `on_session_end` | 资源回收或重设时的会话标识 | 同一持久会话可多次冷启动、关闭。不能推断用户已删除会话 |

下面只将工具观测数据送入进程内线程安全队列。同步钩子可能运行在工作线程。接入异步消费者时可用事件循环的 `call_soon_threadsafe` 跨线程投递，另行定义队列满时的行为和持久化策略。

```python
from queue import SimpleQueue
from hermes_core import HookRegistry


def build_observer(tenant_id: str):
    events = SimpleQueue()
    hooks = HookRegistry()

    def record_tool(session_id, turn_id, tool_name, status, duration_ms):
        events.put((tenant_id, session_id, turn_id, tool_name, status, duration_ms))

    hooks.register("post_tool_call", record_tool, owner="audit")
    return hooks, events
```

将 `hooks` 通过 `hook_registry=hooks` 注入实例。`SimpleQueue` 未限容量、进程退出会丢失内容，适合演示。计费持久化应由宿主按请求、回合和调用标识去重，主回合、子任务与辅助调用分别核对。缓存读取等明细可能已包含在输入总量中。遇到断流或提供方缺失用量时保留待核对记录。

## 6. 继续接入业务能力

| 需求 | 推荐入口 | 需要宿主补齐 |
| --- | --- | --- |
| 浏览器、文档解析、知识库、工单系统 | [MCP 或自定义工具](./tools-and-mcp.md) | 目标地址、身份、读写权限、配额和操作幂等 |
| 长期记忆、公共技能及个人技能 | [存储与蒸馏](./persistence-skills-curator.md) | 按主体过滤，持久化待审提案并审核发布。`auto_apply=False` 本身不创建审核队列 |
| 命令执行或远程计算 | [终端后端与子代理](./subagents-and-terminals.md) | 挂载、网络、资源配额、子任务与异常清理 |

离线对照示例见[桌面端](../examples/local_office_harness.py)和[云端多租户](../examples/cloud_multitenant_harness.py)。后者使用模拟执行后端。若要将上述组件分成独立服务，继续阅读[部署蓝图](./enterprise-deployment-blueprint.md)。
