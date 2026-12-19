# 企业级 Agent Harness 实战指南（本地办公端 + 云端多租户平台）

> 导航：[文档首页](./index.md) · [系统架构](./architecture.md) · [配置与热更新](./configuration.md) · [模型协议层](./providers.md) · [安全与审批](./security-and-approval.md) · [持久化、技能与蒸馏](./persistence-skills-curator.md) · [子智能体与终端沙箱](./subagents-and-terminals.md)

`hermes-core` 的定位是**纯嵌入式内核（Pure DI Kernel）**：它不绑定任何 HTTP 框架、数据库运维、桌面壳或调度中心，而是将**会话编排、多协议调用、工具与 MCP 调度、审批安全、上下文压缩、子智能体委派与技能蒸馏**沉淀为可组合的 Python 3.14 运行时组件。

本文给出一套可直接落地的企业 Harness 工程蓝图，完整覆盖 **本地办公桌面端** 与 **云端多租户智能体平台** 两大核心场景。配套可离线运行的完整示例代码参见：

- 本地办公端参考实现：[`examples/local_office_harness.py`](../examples/local_office_harness.py)
- 云端多租户参考实现：[`examples/cloud_multitenant_harness.py`](../examples/cloud_multitenant_harness.py)

---

## 1. 双场景架构全景对比

| 架构维度 | 场景 A：本地办公终端（Desktop / CLI / IDE 插件） | 场景 B：云端多租户智能体（SaaS / 企业内部 AI 平台） |
| :--- | :--- | :--- |
| **运行形态** | 单机桌面应用（Electron / Tauri / PySide）或本地后台守护进程 | 无状态 / 有状态 Worker 集群（FastAPI / Temporal / K8s Deployment） |
| **凭证与配置来源** | 系统钥匙串（Keychain / Credential Manager）+ 本地配置模板运行时注入 | KMS / Vault / Secret Manager 按租户动态拉取，运行时注入 `ProviderConfig` |
| **终端执行后端** | `LocalTerminalBackend`（限定 `workspace_dir`，默认 `allow_host_home=False`） | 自定义 `TerminalBackend`（K8s Pod / Firecracker MicroVM / gVisor），`is_local=False`、`is_ephemeral_sandbox=True` |
| **会话持久化** | 本地 `SQLiteSessionStore(db_path)`（WAL + FTS5 全文检索） | 单机多租户可用共享 `SQLiteSessionStore` + `ScopedSessionStore`；多 Pod 集群实现自定义 PostgreSQL `SessionStore` |
| **记忆与技能** | `DirectorySkillSource`（本地可写技能目录）+ 持久化 `MemoryStore` | 按租户隔离的 DB `MemoryStore` + 只读企业公共技能库 + 租户审核制技能库 |
| **审批策略** | `ApprovalConfig(mode="smart")` 或 `"ask"` + 桌面弹窗 `approval_handler` | 交互态 `mode="ask"` / `"smart"`（推送 IM/Web 卡片）；无人值守态 `mode="deny"` 或严格白名单 + `smart` |
| **自动技能蒸馏** | `SkillCuratorConfig(enabled=True, auto_on_session_end=True, auto_apply=True)` | `SkillCuratorConfig(enabled=True, auto_apply=False)`（草稿入审队列，经 `CuratorReviewHandler` / 人工审批发布） |
| **并发隔离** | 单用户多标签页：每标签页独立 `AIAgent` 实例，共享同一 `SQLiteSessionStore` | 单事件循环百级并发：每 `(tenant_id, session_id)` 独立 `AIAgent`、独立 `ToolRegistry`/`HookRegistry`/`ScopedSessionStore` |
| **定时任务** | `APScheduler` / macOS `launchd` / Windows Task Scheduler | Temporal Schedules / K8s CronJob / Celery Beat |
| **可观测性** | 本地结构化日志 + UI 事件流 | `HookRegistry` + `EventType.USAGE` 接入 OpenTelemetry / Prometheus / 租户计费账本 |

### 1.1 本地办公桌面端拓扑

```mermaid
flowchart LR
    UI["桌面 UI / IDE 插件 (IPC / WebSocket)"] --> Mgr["Local Session Manager"]
    Keychain["系统钥匙串 (Keychain / DPAPI)"] -.->|"运行时注入 API Key"| Mgr
    Mgr --> Agent["AIAgent (每标签页独立实例)"]
    Agent --> LLM["LLMClient (企业网关 / 官方 API)"]
    Agent --> LocalTerm["LocalTerminalBackend (workspace_dir 隔离)"]
    Agent --> SQLite["SQLiteSessionStore (WAL + FTS5)"]
    Agent --> Skills["DirectorySkillSource (本地可写 SKILL.md)"]
    Agent --> Gate["ApprovalGate (smart + 弹窗回调)"]
    Sched["本地调度器 (APScheduler / launchd)"] -->|"独立无头 Session"| Agent
```

### 1.2 云端多租户 Worker 拓扑

```mermaid
flowchart LR
    Client["Web / 企业 IM (飞书 / 钉钉 / Slack)"] --> Ingress["API Gateway (租户鉴权 / 限流)"]
    Ingress --> Pool["AgentSessionPool (按 tenant_id + session_id 索引)"]
    KMS["KMS / Vault"] -.->|"运行时注入网关 Token"| Pool
    Pool --> A1["Tenant-A AIAgent"]
    Pool --> A2["Tenant-B AIAgent"]
    A1 --> S1["ScopedSessionStore (tenant-a)"]
    A2 --> S2["ScopedSessionStore (tenant-b)"]
    S1 --> DB["共享数据库 (SQLite / PostgreSQL)"]
    S2 --> DB
    A1 --> K8s["K8sSandboxBackend (租户隔离 Pod / MicroVM)"]
    A2 --> K8s
    A1 --> GW["企业 LLM Gateway"]
    A2 --> GW
    A1 --> Obs["HookRegistry (OTel 链路 / 审计 / Token 账本)"]
    A2 --> Obs
```

---

## 2. Session 池与冷热生命周期管理（Cold / Hot Lifecycle）

企业平台最常见的反模式是把整棵 `AgentConfig`（甚至 API Key）序列化进数据库，或为每个历史会话永久常驻内存对象。推荐采用 **最小元数据持久化 + 模板动态装配 + 热池 TTL 驱逐 + 无缝冷恢复** 架构：

### 2.1 四条黄金准则

1. **数据库只存最小业务态**：仅持久化 `(tenant_id, session_id)`、对话消息历史（含 `SessionStore` 自动保留的 `anthropic_content_blocks` / `google_content_parts` / `codex_reasoning_items`）以及少量会话级覆写字段（如 `SessionRecord.metadata = {"model": "claude-sonnet-4-6", "approval_mode": "smart", "workspace_dir": "..."}`）。**严禁将 API Key、网关 Token 或 TLS 私钥写入数据库或 `SessionRecord.metadata`**。
2. **模板装配 + KMS 运行时注密**：创建或冷恢复 `AIAgent` 时，由业务层的配置工厂将“租户静态模板 + 会话级覆写 + KMS 实时凭据”组装成不可变的 `AgentConfig`。
3. **热池空闲驱逐（TTL Eviction）**：活跃会话驻留在内存 `AgentSessionPool` 中，持续享受字节稳定 System Prompt 带来的 **KV Prompt Cache 命中红利**；当某会话超过空闲阈值（例如 15 分钟）时，后台回收器调用 `await agent.aclose()`。
   - `aclose()` 会自动触发非致命的幂等 `SkillCurator`（如已启用）、关闭该 `AIAgent` **自有**的 `LLMClient` 与沙箱资源，但**不会关闭外部共享注入的 `SQLiteSessionStore` / 数据库连接池**（由 `_owns_session_store` 标记保护）。
4. **无缝冷恢复（Cold Hydration）**：用户再次发消息时，热池未命中则按 `(tenant_id, session_id)` 创建新 `AIAgent` 并绑定同一 `ScopedSessionStore(shared_store, tenant_id)`——`AIAgent` 自动从 `SessionStore` 加载完整历史与跨协议思维链 sidecar，继续对话无任何断层。

### 2.2 生产级 `AgentSessionPool` 参考蓝图

```python
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApprovalConfig,
    ProviderConfig,
    ScopedSessionStore,
    SessionStore,
    ToolRegistry,
    register_builtin_tools,
)


@dataclass
class _PoolEntry:
    agent: AIAgent
    last_active_at: float = field(default_factory=time.monotonic)


class AgentSessionPool:
    """线程/协程安全的企业多租户热会话池，支持空闲驱逐与无缝冷恢复。"""

    def __init__(
        self,
        shared_store: SessionStore,
        secret_resolver: Callable[[str], str],
        *,
        idle_ttl_seconds: float = 900.0,
    ) -> None:
        self._store = shared_store
        self._secret_resolver = secret_resolver
        self._idle_ttl = idle_ttl_seconds
        self._entries: dict[tuple[str, str], _PoolEntry] = {}
        self._lock = asyncio.Lock()

    async def acquire(
        self,
        tenant_id: str,
        session_id: str,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> AIAgent:
        key = (tenant_id, session_id)
        async with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.last_active_at = time.monotonic()
                return entry.agent

            # 冷恢复：从 ScopedSessionStore 读取会话级覆写（如用户切换过的模型）
            scoped = ScopedSessionStore(self._store, tenant_id)
            record = scoped.get_session(session_id)
            meta = dict(record.metadata) if record is not None else {}
            if overrides:
                meta.update(overrides)

            # 模板装配 + KMS 运行时注密（密钥永不落盘）
            config = AgentConfig(
                provider=ProviderConfig(
                    model=str(meta.get("model", "gpt-4.1")),
                    base_url="https://llm-gateway.corp.internal/openai/v1",
                    api_key=self._secret_resolver(tenant_id),
                    default_headers={"X-Tenant-Id": tenant_id},
                ),
                session_id=session_id,
                approval=ApprovalConfig(mode=str(meta.get("approval_mode", "smart"))),
                metadata={"tenant_id": tenant_id, **meta},
            )
            registry = ToolRegistry()
            register_builtin_tools(registry)

            agent = AIAgent(
                config,
                tool_registry=registry,
                session_store=scoped,
            )
            self._entries[key] = _PoolEntry(agent=agent)
            return agent

    async def evict_idle(self) -> list[tuple[str, str]]:
        """定期回收空闲会话：优雅关闭自有连接并触发 SkillCurator，不关闭共享 Store。"""
        now = time.monotonic()
        to_close: list[tuple[tuple[str, str], AIAgent]] = []
        async with self._lock:
            for key, entry in list(self._entries.items()):
                if (now - entry.last_active_at) >= self._idle_ttl:
                    to_close.append((key, entry.agent))
                    del self._entries[key]

        for _, agent in to_close:
            await agent.aclose()
        return [k for k, _ in to_close]

    async def close_all(self) -> None:
        async with self._lock:
            agents = [e.agent for e in self._entries.values()]
            self._entries.clear()
        await asyncio.gather(*(a.aclose() for a in agents), return_exceptions=True)
```

---

## 3. 定时任务（Cron）三层架构模式

`hermes-core` 刻意不包含内置 cron 守护进程——在企业系统中，调度可靠性（持久化、分布式锁、重试、死信队列）应当交由专业调度层承担，而 `hermes-core` 专注执行**隔离、可控、可审计的无头智能体轮次**。

```mermaid
sequenceDiagram
    participant User as "用户 (交互会话)"
    participant Interactive as "交互态 AIAgent"
    participant Store as "业务 Cron 表 / 调度中心"
    participant Sched as "调度器 (Temporal / K8s CronJob / APScheduler)"
    participant Headless as "无头 Cron AIAgent (独立 Session)"

    User->>Interactive: "每天 09:00 帮我巡检服务告警并汇总"
    Interactive->>Store: 调用自定义工具 cronjob_manage(action="create", cron="0 9 * * *")
    Store-->>Interactive: 返回 job_id="job_daily_ops"
    Interactive-->>User: "已创建定时巡检任务 job_daily_ops"

    Note over Sched,Headless: 次日 09:00 触发执行
    Sched->>Headless: 装配独立无头 AIAgent (session_id="cron_job_daily_ops_20261220")
    Headless->>Headless: 执行巡检工具 (disabled_toolsets=("clarify",), memory_store=None)
    Headless-->>Sched: 返回 TurnResult (含 Usage 与审计记录)
    Sched->>User: 通过 IM / 邮件 / Webhook 投递巡检报告
```

### 3.1 推荐三层拆分

1. **第一层（调度与存储层）**：
   - **云端**：Temporal Schedules、Kubernetes `CronJob` 或 Celery Beat，确保高可用与防重放。
   - **本地桌面端**：`APScheduler`（应用内轻量调度）或 OS 原生 `launchd` / `systemd timer` / Windows Task Scheduler。
2. **第二层（无头隔离执行层）**：每次触发构造**全新隔离的 `AIAgent`**，严格遵守四项无头护栏：
   - **独立会话 ID**：`session_id=f"cron_{job_id}_{run_id}"`，绝不污染用户交互会话历史。
   - **禁用阻塞交互工具**：`disabled_toolsets=("clarify",)`，防止无人值守任务卡死在等待人工提问。
   - **隔离记忆写入**：`memory_store=None`（或注入只读快照），避免定时日志刷爆用户个人长期记忆。
   - **硬安全审批与超时**：`ApprovalConfig(mode="deny")`（只允许只读/业务白名单工具）或 `ApprovalConfig(mode="smart")` + `max_iterations=8` + `InterruptToken` 定时器超时兜底。
3. **第三层（交互式管理闭环）**：向用户日常交互的 `AIAgent` 的 `ToolRegistry` 注册自定义业务工具 `cronjob_manage`，让用户直接用自然语言创建、查看、暂停或删除定时任务。

```python
from __future__ import annotations

import json
import uuid
from typing import Any

from hermes_core import (
    AgentConfig,
    AIAgent,
    ApprovalConfig,
    InterruptToken,
    ProviderConfig,
    ScopedSessionStore,
    SessionStore,
    ToolRegistry,
    register_builtin_tools,
)


def register_cronjob_tool(registry: ToolRegistry, cron_repo: dict[str, dict[str, Any]]) -> None:
    """向交互态 AIAgent 注册自定义 cronjob_manage 业务工具。"""

    def _handle(args: dict[str, Any], ctx: Any) -> str:
        action = args["action"]
        if action == "create":
            job_id = f"job_{uuid.uuid4().hex[:8]}"
            cron_repo[job_id] = {
                "job_id": job_id,
                "cron": args["cron"],
                "prompt": args["prompt"],
                "enabled": True,
            }
            return json.dumps({"status": "created", "job": cron_repo[job_id]}, ensure_ascii=False)
        if action == "list":
            return json.dumps({"jobs": list(cron_repo.values())}, ensure_ascii=False)
        if action == "delete":
            removed = cron_repo.pop(args.get("job_id", ""), None)
            return json.dumps({"status": "deleted" if removed else "not_found"})
        return json.dumps({"error": f"Unknown action: {action}"})

    registry.register(
        name="cronjob_manage",
        toolset="automation",
        schema={
            "name": "cronjob_manage",
            "description": "创建、查询或删除租户的定时任务（由企业调度平台执行）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list", "delete"]},
                    "cron": {"type": "string", "description": "标准 5 段 Cron 表达式"},
                    "prompt": {"type": "string", "description": "触发时下发给无头 Agent 的任务指令"},
                    "job_id": {"type": "string"},
                },
                "required": ["action"],
            },
        },
        handler=_handle,
    )


async def run_isolated_cron_job(
    *,
    tenant_id: str,
    job_id: str,
    run_id: str,
    prompt: str,
    provider: ProviderConfig,
    shared_store: SessionStore,
    timeout_seconds: float = 120.0,
) -> str:
    """无头定时任务执行器：独立 session、禁 clarify、禁个人记忆污染、严格审批与超时。"""
    token = InterruptToken()
    config = AgentConfig(
        provider=provider,
        session_id=f"cron_{job_id}_{run_id}",
        max_iterations=8,
        disabled_toolsets=("clarify",),
        approval=ApprovalConfig(mode="deny"),
        metadata={"tenant_id": tenant_id, "cron_job_id": job_id, "run_id": run_id},
    )
    async with AIAgent(
        config,
        session_store=ScopedSessionStore(shared_store, tenant_id),
        memory_store=None,
        interrupt_token=token,
    ) as agent:
        try:
            result = await agent.arun_conversation(prompt)
            return result.final_response
        finally:
            token.set("cron_finished")
```

---

## 4. IM / 桌面端 / Web 流式 UI 集成

`AIAgent` 提供统一的异步事件流 `agent.astream(...)`（或同步/回调模式 `event_callback`），可将内部全部执行态实时映射为 WebSocket / SSE / 桌面 IPC / 企业 IM（飞书、钉钉、企业微信、Slack）的富文本卡片：

- **流式事件路由**：
  - `EventType.THINKING_DELTA` -> 渲染“思考过程”折叠块。
  - `EventType.TEXT_DELTA` -> 逐字流式追加到前端气泡或 IM 流式卡片。
  - `EventType.TOOL_CALL_START` / `TOOL_CALL_END` -> 展示工具执行状态胶囊（参数已由 `SecretRedactor` 脱敏）。
  - `EventType.APPROVAL_REQUIRED` / `CLARIFY_REQUIRED` -> 推送交互式审批/澄清按钮卡片。
  - `EventType.USAGE` / `TURN_END` -> 更新本次消耗统计与结束态。
- **中途插话纠偏（`agent.steer(...)`）**：当 Agent 正在执行多轮工具调用时，用户发送补充指示可直接调用 `agent.steer("只扫描 src/ 目录，不要修改测试")`。指令以独立用户消息注入下一轮次，**不中断正在运行的工具，也不破坏 System Prompt 的 KV Cache**。
- **停止按钮与紧急中止（`agent.interrupt(...)`）**：用户点击“停止生成”时调用 `agent.interrupt(reason="user_cancelled", hard_cancel=True)`，即时中断流式 LLM 请求并按父进程优先原则安全清理正在执行的终端命令。
- **会话中无损热切换模型与策略（`await agent.areconfigure(...)`）**：用户在 UI 下拉框切换模型或把审批模式从 `ask` 切到 `smart` 时，调用 `areconfigure(...)` 会在当前轮次边界原子生效（绝不阻塞 asyncio 事件循环），且默认 `refresh_prompt=False` 完整保留既有对话历史与服务端 KV Prompt Cache。

```python
from __future__ import annotations

from typing import Any, Awaitable, Callable

from hermes_core import AIAgent, ApprovalConfig, EventType, ProviderConfig


async def stream_turn_to_ws(
    agent: AIAgent,
    user_text: str,
    send_json: Callable[[dict[str, Any]], Awaitable[None]],
) -> None:
    """将 AIAgent.astream(...) 实时桥接到 WebSocket / SSE 通道。"""
    async for event in agent.astream(user_text):
        if event.type is EventType.THINKING_DELTA and event.text:
            await send_json({"kind": "thinking", "delta": event.text})
        elif event.type is EventType.TEXT_DELTA and event.text:
            await send_json({"kind": "text", "delta": event.text})
        elif event.type is EventType.TOOL_CALL_START:
            await send_json({"kind": "tool_start", "tool": event.tool_name, "id": event.tool_call_id})
        elif event.type is EventType.TOOL_CALL_END:
            await send_json({"kind": "tool_end", "tool": event.tool_name, "id": event.tool_call_id})
        elif event.type is EventType.USAGE and event.usage:
            await send_json({"kind": "usage", "usage": event.usage})
        elif event.type is EventType.ERROR:
            await send_json({"kind": "error", "message": event.error})
        elif event.type is EventType.TURN_END:
            await send_json({"kind": "done", "session_id": event.session_id})


async def handle_ui_control(agent: AIAgent, cmd: dict[str, Any]) -> None:
    """处理前端控制指令：中途纠偏、停止、在线热切模型与审批策略。"""
    action = cmd["action"]
    if action == "steer":
        agent.steer(str(cmd["message"]))
    elif action == "stop":
        agent.interrupt(reason="user_clicked_stop", hard_cancel=True)
    elif action == "switch_model":
        # 默认 refresh_prompt=False，保留既有历史与 KV Prompt Cache
        await agent.areconfigure(
            provider=ProviderConfig(model=str(cmd["model"]), api_key=str(cmd["api_key"])),
        )
    elif action == "set_approval_mode":
        await agent.areconfigure(
            approval=ApprovalConfig(mode=str(cmd["mode"])),
        )
```

---

## 5. 可观测性、审计与计费流水线

`hermes-core` 通过每实例独立的 `HookRegistry` 与 `EventType.USAGE` 提供完整的可观测性埋点，天然区分**主对话调用**与**后台辅助调用**，可直接对接 OpenTelemetry、Prometheus 与企业租户计费账本：

| Hook / 事件 | 触发时机 | 关键参数 | 典型企业用途 |
| :--- | :--- | :--- | :--- |
| `pre_llm_call` | 主对话轮次进入模型循环前 | `session_id`, `turn_id`, `model`, `user_message`, `messages` | 租户配额前检、敏感词/合规拦截（返回 `{"action": "block", ...}`） |
| `post_llm_call` | 主对话轮次完成后 | `session_id`, `turn_id`, `model`, `final_response`, `usage`, `api_calls`, `completed` | 主任务 Token 计费入账、SLA 延迟统计 |
| `pre_tool_call` | 每次工具执行前（fail-closed） | `tool_name`, `args`, `session_id`, `turn_id`, `tool_call_id`, `ctx` | RBAC 权限校验、参数重写、高危策略拦截 |
| `post_tool_call` | 每次工具执行后 | `tool_name`, `args`, `result`, `duration_ms`, `status`, `error`, `session_id` | 不可篡改审计日志、工具成功率与 P99 耗时监控 |
| `pre_auxiliary_call` / `post_auxiliary_call` | 压缩 / `smart` 审批 / `SkillCurator` 后台模型调用前后 | `task`, `session_id`, `model`, `provider`, `usage`, `duration_ms`, `error` | 后台辅助成本独立核算（绝不污染主轮次账单） |
| `on_session_end` | `reset_session()` 或 `close()`/`aclose()` 时 | `session_id`, `messages` | 归档审计摘要、刷新 Prometheus 指标 |
| `EventType.USAGE` | 每次模型响应实时产出 | `event.usage` (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `cache_creation_tokens`, `reasoning_tokens`) | 实时余额扣减与流式面板 Token 计量 |

```python
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from hermes_core import HookRegistry


@dataclass
class TenantLedger:
    """线程安全的租户审计与 Token 计费聚合器（可无缝对接 OTel / Prometheus / DB）。"""

    tenant_id: str
    primary_prompt_tokens: int = 0
    primary_completion_tokens: int = 0
    primary_cached_tokens: int = 0
    auxiliary_calls: int = 0
    tool_audit: list[dict[str, Any]] = field(default_factory=list)
    sessions_closed: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def attach(self, hooks: HookRegistry) -> None:
        def _on_post_llm(
            session_id: str,
            model: str,
            usage: dict[str, Any],
            api_calls: int,
        ) -> None:
            with self._lock:
                self.primary_prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.primary_completion_tokens += int(usage.get("completion_tokens", 0))
                self.primary_cached_tokens += int(usage.get("cached_tokens", 0))

        def _on_post_tool(
            tool_name: str,
            status: str,
            duration_ms: float,
            session_id: str,
        ) -> None:
            with self._lock:
                self.tool_audit.append({
                    "tenant_id": self.tenant_id,
                    "session_id": session_id,
                    "tool": tool_name,
                    "status": status,
                    "duration_ms": duration_ms,
                })

        def _on_post_aux(task: str, model: str, duration_ms: float = 0.0) -> None:
            with self._lock:
                self.auxiliary_calls += 1

        def _on_session_end(session_id: str) -> None:
            with self._lock:
                self.sessions_closed.append(session_id)

        hooks.register("post_llm_call", _on_post_llm, owner="billing")
        hooks.register("post_tool_call", _on_post_tool, owner="audit")
        hooks.register("post_auxiliary_call", _on_post_aux, owner="billing-aux")
        hooks.register("on_session_end", _on_session_end, owner="audit")
```

---

## 6. 业务扩展能力映射（替代已裁剪的消费级模块）

为保持核心 SDK 极简、安全、无重型依赖，`hermes-core` 有意识地裁剪了消费级个人工具与重型二进制解析库。企业业务层可通过 **标准 MCP Server**（`MCPServerConfig`）或 **自定义工具**（`ToolRegistry.register`）按需插拔，既保持进程轻量，又天然获得企业鉴权、限流与独立扩缩容能力：

| 业务需求 | 推荐企业集成方案 | 接入方式 |
| :--- | :--- | :--- |
| **浏览器自动化（网页操作 / 截图）** | Playwright MCP Server / 内部无头浏览器池服务 | `MCPServerConfig(name="browser", transport="streamable_http", url="https://mcp.corp/playwright")` |
| **联网搜索与网页抓取** | 企业内网搜索网关 / 合规外网检索代理（防 SSRF） | `MCPServerConfig` 或注册 `corp_web_search` / `corp_fetch` 自定义工具 |
| **Office / PDF / OCR 文档解析** | 内部 Document AI / Apache Tika / MarkItDown MCP 服务 | `MCPServerConfig` 或注册 `extract_document` 自定义工具（支持多模态返回） |
| **企业 IM / 工单 / CRM / ERP 集成** | 飞书 / 钉钉 / Slack / Jira / Salesforce 内部网关 | 按租户注册受 RBAC 保护的业务工具或只读/写分离 MCP Server |
| **定时任务调度** | Temporal / K8s CronJob / Celery Beat / APScheduler | 参见本文第 3 节：交互态注册 `cronjob_manage` + 调度器拉起无头隔离 `AIAgent` |
| **云端容器 / MicroVM 代码与命令沙箱** | K8s Pod / Firecracker / E2B / Modal 执行后端 | 继承 `TerminalBackend` 并注册至 `TerminalBackendFactory.register("k8s", ...)` |

---

## 下一步阅读

- 立即运行完整云端多租户实战示例：`uv run python examples/cloud_multitenant_harness.py`（源码：[`examples/cloud_multitenant_harness.py`](../examples/cloud_multitenant_harness.py)）
- 立即运行完整本地办公端实战示例：`uv run python examples/local_office_harness.py`（源码：[`examples/local_office_harness.py`](../examples/local_office_harness.py)）
- 查看单机 Docker Compose 全服务端组件选型与部署模板：请参阅 [全服务端选型与单机 Docker Compose 部署方案](./enterprise-deployment-blueprint.md)
- 深入了解自定义工具与 MCP Server 接入：请参阅 [工具系统、MCP 与钩子](./tools-and-mcp.md)
- 深入了解自定义沙箱后端与子智能体编排：请参阅 [子智能体与终端沙箱](./subagents-and-terminals.md)
