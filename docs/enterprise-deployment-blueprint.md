# 企业办公全服务端架构与单机 Docker Compose 部署方案

本文档给出一套面向**企业办公双端形态（本地瘦桌面办公端 + 云端多租户 Worker / IM 机器人）**的全服务端 AI 中台参考架构与**单机 Docker Compose** 落地蓝图，涵盖核心组件选型、集中配置路由、权限与安全防线、与 `hermes-core` 的代码级对接方式，以及可直接落地的编排与运维模板。

> [!TIP]
> 本文档聚焦**平台级基础设施选型与单机部署**；关于 `hermes-core` 内部的会话池、Cron 三层模式与事件桥接细节，请配合阅读 [企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md)。

---

## 1. 方案目标与已锁定边界

本方案围绕企业内网办公的真实工程约束设计，追求**客户端极致瘦身、服务端集中管控、有状态底座极简化**：

| 约束维度 | 已锁定设计基线 |
| --- | --- |
| **运行形态** | **全服务端化 + 瘦桌面端**：本地办公端仅保留本地文件读写、`LocalTerminalBackend` 与可选目录同步器；记忆、知识库、MCP 工具、定时任务、会话持久化全部收口至服务端，跨端实时互通 |
| **部署环境** | **纯 CPU 单机 Docker Compose**（零 Kubernetes、零本地 GPU 依赖），通过 `profiles` 按机器内存弹性启停可选扩展 |
| **算力供给** | **复用企业已有算力网关产品**：LLM、Embedding、Rerank 与视觉/OCR 模型全部统一指向公司已有算力网关，本中台不自建模型推理集群 |
| **配置治理** | **服务端集中配置，不下发上游配置给客户端**：桌面端与云端 Worker 仅固化唯一内网入口域名与逻辑模型别名（如 `corp-main`、`corp-fast`），零上游密钥暴露、零配置下发/热重载协议复杂度 |
| **安全与权限** | 强多租户与部门/个人级 RBAC 隔离、云端沙箱内核级隔离与断网防护、内网自托管兼容 MIT / Apache-2.0 / AGPL-3.0 开源协议 |

---

## 2. 最终技术栈选型矩阵

### 2.1 核心组件清单

| 架构层 | 选定组件 | 协议 / 形态 | 核心职责与选型理由 |
| --- | --- | --- | --- |
| **Agent 核心引擎** | **`hermes-core`** | Python 3.14 进程内 SDK | 桌面端与云端 Worker 共用同一内核：四协议适配、Prompt Caching、4 模式 `ApprovalGate`、`SkillCurator`、BM25 `tool_search`、零环境读取 |
| **统一入口与 MCP 网关** | **`Higress`** (`all-in-one`) | Apache-2.0 / Go + Envoy 单容器 | **统一 MCP 网关**（代理 WeKnora/办公 MCP、原生 `openapi-to-mcp` 封装存量 OA/ERP/CRM）、JWT 验签、工具限流审计、Wasm DLP 脱敏，以及将逻辑模型别名转发至企业算力网关 |
| **模型与算力供给** | **企业已有算力网关产品** | 外部已有基础设施 | 统一承接 Higress 转发的 LLM 请求，以及 `WeKnora` / `Honcho` 的 Embedding、Rerank 与扫描件 OCR/视觉模型调用 |
| **长期记忆服务** | **`Honcho`** | AGPL-3.0 / FastAPI + 后台 Deriver | 专注**深度对话与用户心智建模**（跨桌面/IM 共享用户风格与背景），不与 `hermes-core` 抢 Agent 主循环；底层直连共享 PostgreSQL + Redis |
| **企业与个人知识库** | **`WeKnora`**（腾讯开源） | MIT / Go 主服务 + Python `docreader` | 开源版原生提供**多租户 Workspace、四级 RBAC、细粒度 API Key、JWT/OAuth MCP Server** 与 **BM25 + 向量 + GraphRAG** 混合检索；与 Honcho 共享同一套 PostgreSQL 底座；复杂扫描 PDF 可按需外挂 **`MinerU`** |
| **企业 Harness 控制面** | **自研 `harness-api` + `harness-worker`** | FastAPI + Python 3.14 (`ARQ`) | 极薄业务粘合层：企业 SSO 换内部 RS256 JWT、跨端 `SessionStore`/`SkillSource`（含 `SkillCurator` 审核流）、HITL 审批/澄清卡片桥、桌面端白名单文件同步接口、ARQ 定时调度与云端 Worker |
| **云端代码执行沙箱** | **`docker-socket-proxy` + 宿主机 `gVisor (runsc)`** | 轻量代理 + 内核级沙箱 | 零 K8s 实现多租户代码隔离：通过受限代理按需起停一次性断网容器（`--runtime=runsc --cap-drop=ALL --read-only`），绝不裸挂 `docker.sock` |
| **统一有状态底座** | **`PostgreSQL (ParadeDB)` + `Redis` + `MinIO`** | 仅 3 个基础存储容器 | 全中台严格复用：ParadeDB 自带 `pgvector` + BM25（逻辑分 3 库），Redis 按 db0/db1/db2 隔离，MinIO 存原文档与导出文件；**零 MySQL、零 Elasticsearch** |

### 2.2 关键取舍说明

- **为何选 `WeKnora` 而非 `RAGFlow`？**
  1. **底座极致收敛**：`RAGFlow` 需额外维护 MySQL + Infinity/Elasticsearch，而 `WeKnora` 原生跑在 PostgreSQL（ParadeDB）+ Redis + MinIO 上，与 `Honcho` 和 `Harness` 完美合并为一套底座；
  2. **通用办公契合度更高**：办公场景是全员高频自动入库（无人手工逐块微调切片），且第一生死线是权限隔离——`WeKnora` 开源版即带多租户、四级 RBAC 与 JWT/OAuth MCP Server；面对 15%~20% 的极端复杂扫描件 PDF，外挂 `MinerU` 或走企业算力网关 VLM OCR 即可拉平解析效果。
  3. **克制边界**：仅将 `WeKnora` 作为**纯知识库、解析与检索/MCP 引擎**，关闭或不使用其内置对话 Agent 与沙箱，避免与 `hermes-core` 职责重叠。
- **为何选 `Honcho` 而非 `Letta (MemGPT)`？**
  `Letta` 是自带主循环的有状态 Agent OS，与 `hermes-core` 重叠度过高；`Honcho` 是纯粹的记忆与用户心智建模基础设施层，可无缝挂接到 `hermes-core` 的 `MemoryStore`、`ContextEngine` 与 `HookRegistry`。
- **为何单机 Compose 下剔除 `Temporal`、`Keycloak` 与默认 `Langfuse v3`？**
  单机场景下，定时与异步任务直接用 `ARQ`（复用 Redis）即可；身份认证由 `harness-api` 直接对接企业已有 飞书/企微/钉钉 OAuth 或 AD/LDAP 并签发内部 RS256 JWT；`Langfuse v3` 依赖 ClickHouse 极吃内存（6~8GB+），起步阶段改用 `Higress` 监控 + `HookRegistry` 审计直写 PG，仅在宿主机 `>= 64GB` 内存时通过 `--profile obs` 按需开启。

---

## 3. 全服务端架构与三层网络隔离拓扑

单机 Docker Compose 内部强制划分为 **`edge-net`**、**`internal-net`**（`internal: true`）、**`sandbox-net`**（`internal: true`）三层网络，所有有状态组件均不暴露宿主机端口：

```mermaid
flowchart TB
    subgraph Clients["双端办公形态 (零上游配置 / 零上游密钥)"]
        Desk["本地瘦桌面端 (Tauri/Electron + hermes-core + 白名单目录监听)"]
        IM["企业 IM / Web (飞书 / 企微 / 钉钉 机器人与审批卡片)"]
    end

    subgraph External["企业已有基础设施"]
        SSO["企业 SSO / IdP (企微 / 飞书 / 钉钉 / AD-LDAP)"]
        ComputeGW["企业已有算力网关 (LLM / Embedding / Rerank / OCR)"]
        CorpOA["企业存量系统 OpenAPI (OA / 邮箱 / 日历 / CRM / 工单)"]
    end

    subgraph EdgeNet["edge-net (单机唯一内网入口)"]
        Higress["higress/all-in-one (:8080/:8443 网关 + :8001 控制台)"]
        HarnessAPI["harness-api (FastAPI: SSO换JWT / 会话 / Skill / 审批桥 / 文件上传)"]
    end

    subgraph InternalNet["internal-net (internal: true 无公网直连)"]
        Worker["harness-worker (云端 hermes-core + ARQ定时 + 办公文档导出MCP)"]
        Honcho["honcho (用户心智记忆 API + 后台 Deriver)"]
        WeKnora["weknora-app (Go) + docreader (Python解析)"]
        PG["postgres (ParadeDB: pgvector+BM25, 3个逻辑库)"]
        Redis["redis (db0:WeKnora / db1:Honcho / db2:Harness+ARQ)"]
        MinIO["minio (原文档 + 导出文件)"]
        SockProxy["docker-socket-proxy (受限容器管理代理)"]
    end

    subgraph SandboxNet["sandbox-net (internal: true 彻底断网)"]
        Sandbox["一次性代码沙箱容器 (runtime: runsc, 用完即毁)"]
    end

    Desk -->|"HTTPS + SSO JWT"| Higress
    Desk -->|"会话 / 文件增量同步"| HarnessAPI
    IM --> HarnessAPI
    HarnessAPI --> SSO

    Higress -->|"逻辑模型别名路由"| ComputeGW
    Higress -->|"OpenAPI 转 MCP"| CorpOA
    Higress -->|"MCP 代理 + JWT 鉴权"| WeKnora
    Higress -->|"MCP 代理"| Worker
    Higress --> Honcho

    HarnessAPI --> Worker
    HarnessAPI --> WeKnora
    HarnessAPI --> PG
    HarnessAPI --> Redis

    Worker --> Higress
    Worker --> PG
    Worker --> Redis
    Worker --> MinIO
    Worker --> SockProxy
    SockProxy -.->|"按需拉起/销毁"| Sandbox

    Honcho --> ComputeGW
    Honcho --> PG
    Honcho --> Redis

    WeKnora --> ComputeGW
    WeKnora --> PG
    WeKnora --> Redis
    WeKnora --> MinIO
```

---

## 4. 服务端集中配置与零密钥客户端接入

### 4.1 集中配置原理（零下发、秒生效）

客户端在打包阶段仅固定写入**企业唯一内网入口**与**逻辑模型别名**，彻底省去客户端配置下发、版本号轮询与热推送复杂度：

```mermaid
sequenceDiagram
    autonumber
    participant User as 员工桌面端 (hermes-core)
    participant API as harness-api
    participant GW as Higress (集中路由与MCP网关)
    participant CGW as 企业已有算力网关
    participant WK as WeKnora / 办公 MCP

    User->>API: 企业 SSO 登录换取短生命周期 RS256 JWT
    API-->>User: 返回 user_jwt (含 tenant_id / user_id / roles)

    Note over User: 客户端仅固化 base_url=/v1 + 别名 corp-main/corp-fast + 聚合 /mcp

    User->>GW: 请求 /v1/chat/completions (model="corp-main", Bearer user_jwt)
    GW->>GW: 公钥验签 JWT + DLP 敏感信息脱敏 + 别名映射
    GW->>CGW: 注入服务端集中托管的上游模型名与算力网关凭证
    CGW-->>User: 流式返回模型响应

    User->>GW: MCP 调用 tools/call (Bearer user_jwt)
    GW->>GW: 校验角色权限与审计日志
    GW->>WK: 透传用户身份并强制限定可访问知识库/接口
    WK-->>User: 返回检索片段或办公操作结果
```

当运维人员在服务端变更底层主力模型（例如将 `corp-main` 从模型 A 切到模型 B）、更新算力网关凭证、或在 `Higress` 增删企业 MCP 工具时，**全部桌面端与云端 Worker 无需升级、无需下发配置即可无感生效**。

### 4.2 `hermes-core` 统一接入适配层参考代码

桌面端与云端 Worker 共享同一套基于 `hermes-core` 协议编写的远程适配代码（零环境变量读取，完全由构造参数注入）：

```python
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

from hermes_core import (
    AIAgent,
    AgentConfig,
    ApiMode,
    ApprovalConfig,
    DefaultContextEngine,
    HookRegistry,
    MCPServerConfig,
    MemoryEntry,
    MemoryStore,
    ProviderConfig,
    SkillCuratorConfig,
    ToolRegistry,
)


class RemoteHonchoMemoryStore(MemoryStore):
    """绑定 (tenant_id, user_id) 的远端 Honcho 记忆适配器。

    会话创建前由宿主异步预热 cached_representation，确保 render_for_prompt()
    为 0ms 纯内存读取并严格遵守 System Prompt 字节稳定不变量。
    """

    def __init__(
        self,
        honcho_client: Any,
        *,
        tenant_id: str,
        user_id: str,
        cached_representation: str = "",
    ) -> None:
        self._client = honcho_client
        self._tenant_id = tenant_id
        self._user_id = user_id
        self._cached_representation = cached_representation

    def render_for_prompt(self, *, max_chars: int = 6000) -> str:
        return self._cached_representation[:max_chars]

    def read(self, key: str, *, namespace: str = "memory") -> MemoryEntry | None:
        return self._client.read_entry(self._tenant_id, self._user_id, namespace, key)

    def write(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryEntry:
        return self._client.write_entry(
            self._tenant_id, self._user_id, namespace, key, content, metadata=metadata
        )

    def append(
        self,
        key: str,
        content: str,
        *,
        namespace: str = "memory",
        separator: str = "\n",
    ) -> MemoryEntry:
        existing = self.read(key, namespace=namespace)
        merged = f"{existing.content}{separator}{content}" if existing else content
        return self.write(key, merged, namespace=namespace)

    def delete(self, key: str, *, namespace: str = "memory") -> bool:
        return bool(self._client.delete_entry(self._tenant_id, self._user_id, namespace, key))

    def list_entries(self, *, namespace: str | None = None) -> list[MemoryEntry]:
        return list(self._client.list_entries(self._tenant_id, self._user_id, namespace=namespace))

    def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        return list(
            self._client.search_entries(
                self._tenant_id, self._user_id, query, namespace=namespace, limit=limit
            )
        )


class HonchoPrefetchContextEngine(DefaultContextEngine):
    """每轮发往 LLM 前做瞬时动态记忆召回。

    prepare_messages() 仅修改单次发往模型的 wire 请求，绝不修改 SessionStore
    持久化历史，也不触碰 System Prompt，100% 保护 Prompt Caching 命中率。
    """

    def __init__(
        self,
        *args: Any,
        prefetch_fn: Callable[[str], str],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._prefetch_fn = prefetch_fn

    def prepare_messages(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        wire = super().prepare_messages(
            request_messages,
            conversation_messages=conversation_messages,
            budget_tokens=budget_tokens,
        )
        last_user = next((m for m in reversed(wire) if m.get("role") == "user"), None)
        if not last_user:
            return wire
        try:
            # 建议在 prefetch_fn 内强制设定 <= 500ms 超时，异常直接降级返回空串
            recalled = self._prefetch_fn(str(last_user.get("content", "")))
        except Exception:
            recalled = ""
        if not recalled:
            return wire
        enriched = list(wire)
        enriched.insert(
            -1,
            {
                "role": "user",
                "content": f"<recalled_memory untrusted=\"false\">\n{recalled}\n</recalled_memory>",
            },
        )
        return enriched


def build_thin_office_agent(
    *,
    gateway_origin: str,
    user_jwt: str,
    tenant_id: str,
    user_id: str,
    workspace_dir: str,
    honcho_client: Any,
    cached_representation: str,
    sync_queue: asyncio.Queue[dict[str, Any]],
    approval_handler: Any,
    session_store: Any,
    skill_source: Any,
) -> AIAgent:
    """构造连接集中式服务端中台的瘦客户端 AIAgent。"""
    auth_headers = {"Authorization": f"Bearer {user_jwt}"}

    # 客户端不持有任何上游 API Key，仅使用逻辑模型别名经 Higress 路由至企业算力网关
    main_provider = ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="corp-main",
        api_key=None,
        base_url=f"{gateway_origin}/v1",
        default_headers=auth_headers,
    )
    fast_provider = ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="corp-fast",
        api_key=None,
        base_url=f"{gateway_origin}/v1",
        default_headers=auth_headers,
    )

    config = AgentConfig(
        provider=main_provider,
        auxiliary_providers={
            "compression": fast_provider,
            "smart_approval": fast_provider,
            "skill_curator": fast_provider,
        },
        workspace_dir=workspace_dir,
        # 企业 MCP 工具数量较多时开启 BM25 延迟发现，防止撑爆上下文
        defer_tool_search=True,
        approval=ApprovalConfig(mode="smart"),
        skill_curator=SkillCuratorConfig(
            enabled=True,
            auto_on_session_end=True,
            auto_apply=False,  # 沉淀草案提交服务端审核发布流
        ),
        mcp_servers=(
            MCPServerConfig(
                name="corp_gateway",
                transport="streamable_http",
                url=f"{gateway_origin}/mcp",
                headers=auth_headers,
            ),
        ),
    )

    hooks = HookRegistry(callback_timeout=2.0)

    def _enqueue_honcho_sync(
        session_id: str,
        turn_id: str,
        final_response: str,
        messages: list[dict[str, Any]],
        **_: Any,
    ) -> None:
        # Fire-and-forget 入队，由独立后台协程异步批量同步至 Honcho，不拖慢主对话
        sync_queue.put_nowait(
            {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "messages": messages[-2:],
            }
        )

    hooks.register("post_llm_call", _enqueue_honcho_sync, owner="honcho_sync")

    memory_store = RemoteHonchoMemoryStore(
        honcho_client,
        tenant_id=tenant_id,
        user_id=user_id,
        cached_representation=cached_representation,
    )
    context_engine = HonchoPrefetchContextEngine(
        prefetch_fn=lambda q: honcho_client.prefetch(tenant_id, user_id, q, timeout=0.5),
    )

    return AIAgent(
        config,
        session_store=session_store,
        memory_store=memory_store,
        skill_source=skill_source,
        hook_registry=hooks,
        tool_registry=ToolRegistry(),
        approval_handler=approval_handler,
        context_engine=context_engine,
    )
```

> [!IMPORTANT]
> **工具搜索与 Prompt Cache 协同**：当 `Higress` 聚合了数十个办公 MCP 工具（WeKnora、OA、邮箱、日历、工单、文档导出）时，务必在 `AgentConfig` 中开启 `defer_tool_search=True`，由 `hermes-core` 内置 Snowball BM25 `tool_search` 按需延迟加载 Schema，避免每次请求注入大量工具定义导致 Token 飙升与缓存失效。

---

## 5. 权限治理与安全纵深防线

### 5.1 身份与 RBAC 强防越权设计

1. **统一身份链**：企业 SSO（企微 / 飞书 / 钉钉 / AD-LDAP）→ `harness-api` 校验并签发短生命周期 **RS256 JWT**（携带 `tenant_id`、`user_id`、`dept_ids`、`roles`）→ `Higress` 持有公钥离线验签。
2. **知识库分级分区与服务端强制 Pre-Filter**：
   - **公司公共库 / 部门库 / 项目库**：在 `WeKnora` 按 Workspace + 知识库划分，绑定四级 RBAC（`Owner` / `Admin` / `Contributor` / `Viewer`）；
   - **员工个人私有库**：系统为每位员工自动创建仅本人可见的 `personal_{user_id}` 知识库；
   - **强制过滤**：检索 MCP/工具在服务端根据 JWT 解析当前用户实时可见的知识库集合与标签条件并强制注入查询，**严禁将 `workspace_id` / `dataset_id` / `tenant_id` 暴露给 LLM 自由填写**。
3. **间接 Prompt Injection 隔离**：
   - 知识库检索工具返回给 LLM 的所有片段必须包裹在 `<retrieved_document untrusted="true">...</retrieved_document>` 标签内；
   - 桌面端开启 `ApprovalConfig(mode="smart")` 或 `mode="ask"`，即使外部 PDF 内藏恶意指令，写文件/外发邮件/执行 Shell 仍会被 `ApprovalGate` 拦下。

### 5.2 办公数据防外泄（DLP）与沙箱隔离

- **网关侧 DLP**：若下游算力网关接入外部商业模型，在 `Higress` 开启 `ai-data-masking` / `ai-security-guard` Wasm 插件，拦截或替换身份证号、手机号、银行卡、内部密级关键词。
- **云端沙箱硬隔离（零 K8s）**：
  - 宿主机安装 **`gVisor (runsc)`**；
  - `harness-worker` 严禁直接挂载 `/var/run/docker.sock`，而是通过 **`tecnativa/docker-socket-proxy`** 仅放行容器创建/启停/删除权限（禁用 `PRIVILEGED`、`VOLUMES`、`SWARM` 等高危接口）；
  - 沙箱容器统一挂载在 `sandbox-net`（`internal: true`，彻底断网），附加 `--runtime=runsc --cap-drop=ALL --read-only --tmpfs /tmp:size=128m --pids-limit=128 --memory=512m --cpus=1.0`，回合结束立即销毁。

---

## 6. 核心业务数据流闭环

| 业务流 | 实现方式 | 关键防坑设计 |
| --- | --- | --- |
| **跨端长期记忆** | `Honcho`（`workspace_id=tenant_id`, `peer_id=user_id`） | 启动前预热画像给 `render_for_prompt()`；每轮通过 `prepare_messages()` 以 `<=500ms` 超时瞬时召回；`post_llm_call` 走异步队列批量回写，超时降级不影响主对话 |
| **桌面端个人知识库同步** | 瘦客户端轻量目录监听（Opt-in 白名单目录）→ `harness-api` → `WeKnora` (`personal_{user_id}`) | 默认忽略 `.git`、`node_modules`、`.env`、私钥；按 `sha256` 去重秒传 + 单文件上限（如 50MB）+ 限速队列；**本地删除文件时同步调用服务端删除对应文档切片** |
| **临时大文件即时解析** | 文本/代码直接由本地 `files` 工具秒读；临时扫描 PDF/Word 调 `parse_local_file` 走服务端 `docreader` / 算力网关 OCR | 即用即抛，不污染持久化知识库 |
| **GraphRAG 成本控制** | 仅对「公司规章 / 核心技术与项目规范库」开启 GraphRAG | 员工个人库与普通资料库仅开 **`BM25 + 向量 + Rerank`**，大幅节省 Token 与单机内存 |
| **定时任务与长异步任务** | `harness-worker` 内嵌 `ARQ` + `Redis` | 每次触发创建独立无头 `AIAgent`（`session_id=f"cron_{job_id}_{run_id}"`、`disabled_toolsets=("clarify",)`、`memory_store=None`、`ApprovalConfig(mode="deny"\|"smart")`），执行完推送企业 IM |
| **办公文档生成与导出** | `harness-worker` 暴露无状态 `export_office_doc` MCP（`python-docx` / `openpyxl` / `python-pptx`） | 生成文件写入 `MinIO` 并返回 15 分钟有效期的内网签名下载链接 |

---

## 7. 单机 Docker Compose 落地模板

### 7.1 单机硬件规格与内存预算（纯 CPU，零 GPU）

| 档位 | 宿主机配置 | 适用规模与启用策略 |
| --- | --- | --- |
| **起步档** | **8C / 16GB RAM / 200GB SSD** | 20~50 人办公；跑核心 9 容器，**关闭 GraphRAG**，不启可选 profiles |
| **生产推荐档（甜点）** | **16C / 32GB RAM / 500GB NVMe** | **50~200 人稳定日常办公**；核心容器实占约 9~14GB，留足一半余量抗并发峰值与页面缓存 |
| **高配扩展档** | **16~32C / 64GB RAM / 1TB NVMe** | 可同时开启 `--profile tools`（SearXNG / Playwright MCP）与 `--profile obs`（Langfuse） |

### 7.2 宿主机一次性初始化清单

```bash
# 1. 确认已安装 Docker Engine 26+ 与 Docker Compose v2
docker compose version

# 2. 在 Linux 宿主机安装 gVisor (runsc) 作为云端沙箱隔离运行时
#    参考官方源安装 runsc 后注册到 /etc/docker/daemon.json：
#    { "runtimes": { "runsc": { "path": "/usr/bin/runsc" } } }
#    然后执行: sudo systemctl reload docker

# 3. 准备持久化与配置目录
mkdir -p ./deploy/{init-db,higress-data,pg-data,redis-data,minio-data,backups}
```

### 7.3 共享数据库初始化脚本（`deploy/init-db/01-init.sql`）

在一个 `ParadeDB`（PostgreSQL + `pgvector` + BM25）实例内逻辑拆分 3 个数据库，零额外关系库运维：

```sql
-- 1. WeKnora 知识库独立逻辑库
CREATE USER weknora WITH PASSWORD 'CHANGE_ME_WEKNORA_DB_PASS';
CREATE DATABASE weknora_db OWNER weknora;
\connect weknora_db
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

-- 2. Honcho 记忆服务独立逻辑库
\connect postgres
CREATE USER honcho WITH PASSWORD 'CHANGE_ME_HONCHO_DB_PASS';
CREATE DATABASE honcho_db OWNER honcho;
\connect honcho_db
CREATE EXTENSION IF NOT EXISTS vector;

-- 3. 企业 Harness 控制面独立逻辑库（会话 / Skill / 定时任务 / 审计日志）
\connect postgres
CREATE USER harness WITH PASSWORD 'CHANGE_ME_HARNESS_DB_PASS';
CREATE DATABASE harness_db OWNER harness;
```

### 7.4 单机全服务端 `docker-compose.yml` 参考骨架

> [!NOTE]
> 生产部署前请将下方镜像 Tag 替换为经过灰度验证的**固定版本号**（禁止长期使用 `:latest`），并在 `.env` 中注入强随机密钥与公司算力网关地址。

```yaml
name: corp-ai-office-stack

networks:
  edge-net:
    driver: bridge
  internal-net:
    driver: bridge
    internal: true
  sandbox-net:
    driver: bridge
    internal: true

services:
  # =========================================================================
  # 1. 统一有状态底座（仅 PG + Redis + MinIO 三个容器）
  # =========================================================================
  postgres:
    image: paradedb/paradedb:latest-pg16
    restart: unless-stopped
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: ${PG_SUPER_PASSWORD:?required}
    volumes:
      - ./deploy/pg-data:/var/lib/postgresql/data
      - ./deploy/init-db:/docker-entrypoint-initdb.d:ro
    networks:
      - internal-net
    mem_limit: 4g
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    restart: unless-stopped
    command: ["redis-server", "--appendonly", "yes", "--requirepass", "${REDIS_PASSWORD:?required}"]
    volumes:
      - ./deploy/redis-data:/data
    networks:
      - internal-net
    mem_limit: 1g
    healthcheck:
      test: ["CMD", "redis-cli", "-a", "${REDIS_PASSWORD}", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  minio:
    image: minio/minio:RELEASE.2025-02-28T09-55-16Z
    restart: unless-stopped
    command: ["server", "/data", "--console-address", ":9001"]
    environment:
      MINIO_ROOT_USER: ${MINIO_ROOT_USER:?required}
      MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD:?required}
    volumes:
      - ./deploy/minio-data:/data
    networks:
      - internal-net
    mem_limit: 1g

  # =========================================================================
  # 2. 统一 AI / MCP 网关（Higress All-in-One）
  # =========================================================================
  higress:
    image: higress-registry.cn-hangzhou.cr.aliyuncs.com/higress/all-in-one:latest
    restart: unless-stopped
    ports:
      - "8080:8080"   # 统一 HTTP 入口（建议前端由公司 LB 终结 TLS 或启用 8443）
      - "8443:8443"   # 统一 HTTPS 入口（/v1 逻辑模型路由 + /mcp 聚合 MCP 端点）
      - "127.0.0.1:8001:8001"  # Higress 控制台（仅限本机或堡垒机访问）
    volumes:
      - ./deploy/higress-data:/data
    networks:
      - edge-net
      - internal-net
    mem_limit: 2g

  # =========================================================================
  # 3. 长期记忆服务（Honcho）—— 推理调用企业已有算力网关
  # =========================================================================
  honcho:
    image: ghcr.io/plastic-labs/honcho:latest
    restart: unless-stopped
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    environment:
      DATABASE_URL: postgresql+psycopg://honcho:${HONCHO_DB_PASSWORD:?required}@postgres:5432/honcho_db
      REDIS_URL: redis://:${REDIS_PASSWORD}@redis:6379/1
      # 集中指向企业已有算力网关（OpenAI 兼容协议）
      LLM_BASE_URL: ${CORP_COMPUTE_GATEWAY_URL:?required}
      LLM_API_KEY: ${CORP_COMPUTE_GATEWAY_KEY:?required}
      LLM_MODEL: ${HONCHO_DERIVER_MODEL:-corp-fast}
      EMBEDDING_MODEL: ${CORP_EMBEDDING_MODEL:-bge-m3}
    networks:
      - edge-net      # 需要经企业内网访问算力网关
      - internal-net
    mem_limit: 2g

  # =========================================================================
  # 4. 企业与个人知识库（WeKnora）—— Embedding/Rerank/OCR 指向算力网关
  # =========================================================================
  weknora-docreader:
    image: wechatopenai/weknora-docreader:latest
    restart: unless-stopped
    environment:
      # 复杂扫描件 PDF 路由至企业算力网关 VLM 或独立 MinerU API
      OCR_API_BASE: ${CORP_OCR_GATEWAY_URL:-${CORP_COMPUTE_GATEWAY_URL}}
      OCR_API_KEY: ${CORP_COMPUTE_GATEWAY_KEY}
    networks:
      - edge-net
      - internal-net
    mem_limit: 3g
    cpus: "2.0"

  weknora-app:
    image: wechatopenai/weknora-app:latest
    restart: unless-stopped
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
      weknora-docreader:
        condition: service_started
    environment:
      DB_DRIVER: postgres
      DB_HOST: postgres
      DB_PORT: "5432"
      DB_USER: weknora
      DB_PASSWORD: ${WEKNORA_DB_PASSWORD:?required}
      DB_NAME: weknora_db
      REDIS_ADDR: redis:6379
      REDIS_PASSWORD: ${REDIS_PASSWORD}
      REDIS_DB: "0"
      STORAGE_TYPE: minio
      MINIO_ENDPOINT: minio:9000
      MINIO_ACCESS_KEY: ${MINIO_ROOT_USER}
      MINIO_SECRET_KEY: ${MINIO_ROOT_PASSWORD}
      DOCREADER_ADDR: weknora-docreader:50051
      # 集中配置企业算力网关（供 Embedding / Rerank / 摘要使用）
      MODEL_BASE_URL: ${CORP_COMPUTE_GATEWAY_URL}
      MODEL_API_KEY: ${CORP_COMPUTE_GATEWAY_KEY}
    networks:
      - edge-net
      - internal-net
    mem_limit: 2g

  # =========================================================================
  # 5. 企业自研 Harness 控制面 + 云端 hermes-core Worker
  # =========================================================================
  harness-api:
    image: corp-registry.internal/harness-service:0.1.0
    restart: unless-stopped
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    ports:
      - "8090:8090"   # 经公司内网反向代理或 Higress 统一对外暴露
    environment:
      HARNESS_DB_DSN: postgresql://harness:${HARNESS_DB_PASSWORD:?required}@postgres:5432/harness_db
      HARNESS_REDIS_URL: redis://:${REDIS_PASSWORD}@redis:6379/2
      JWT_PRIVATE_KEY_PATH: /run/secrets/jwt_private.pem
      HIGRESS_INTERNAL_URL: http://higress:8080
      WEKNORA_INTERNAL_URL: http://weknora-app:8080
      HONCHO_INTERNAL_URL: http://honcho:8000
      SSO_CLIENT_ID: ${SSO_CLIENT_ID:?required}
      SSO_CLIENT_SECRET: ${SSO_CLIENT_SECRET:?required}
    networks:
      - edge-net
      - internal-net
    mem_limit: 1g

  harness-worker:
    image: corp-registry.internal/harness-service:0.1.0
    command: ["python", "-m", "corp_harness.worker"]  # 运行云端 hermes-core + ARQ 定时 + 办公导出 MCP
    restart: unless-stopped
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
      docker-socket-proxy:
        condition: service_started
    environment:
      HARNESS_DB_DSN: postgresql://harness:${HARNESS_DB_PASSWORD}@postgres:5432/harness_db
      HARNESS_REDIS_URL: redis://:${REDIS_PASSWORD}@redis:6379/2
      HIGRESS_INTERNAL_URL: http://higress:8080
      SANDBOX_DOCKER_HOST: tcp://docker-socket-proxy:2375
      SANDBOX_RUNTIME: runsc
      SANDBOX_NETWORK: corp-ai-office-stack_sandbox-net
      MINIO_ENDPOINT: minio:9000
      MINIO_ACCESS_KEY: ${MINIO_ROOT_USER}
      MINIO_SECRET_KEY: ${MINIO_ROOT_PASSWORD}
    networks:
      - internal-net
    mem_limit: 3g

  # =========================================================================
  # 6. 受限沙箱容器代理（严禁直接向业务容器暴露 /var/run/docker.sock）
  # =========================================================================
  docker-socket-proxy:
    image: tecnativa/docker-socket-proxy:0.3
    restart: unless-stopped
    privileged: false
    environment:
      CONTAINERS: "1"
      POST: "1"
      IMAGES: "1"
      # 显式禁止提权、宿主机卷与集群接口
      ALLOW_START: "1"
      ALLOW_STOP: "1"
      ALLOW_RESTARTS: "0"
      AUTH: "0"
      EXEC: "1"
      VOLUMES: "0"
      SWARM: "0"
      SECRETS: "0"
      SYSTEM: "0"
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock:ro
    networks:
      - internal-net
    mem_limit: 128m

  # =========================================================================
  # 7. 可选增强扩展（按宿主机内存通过 --profile 按需启停）
  # =========================================================================
  searxng:
    profiles: ["tools"]
    image: searxng/searxng:latest
    restart: unless-stopped
    networks:
      - edge-net
      - internal-net
    mem_limit: 512m

  playwright-mcp:
    profiles: ["tools"]
    image: mcr.microsoft.com/playwright/mcp:latest
    restart: unless-stopped
    shm_size: "1gb"
    networks:
      - edge-net
      - internal-net
    mem_limit: 2g
```

### 7.5 集中环境变量模板（`.env.example`）

```bash
# 仅保存在服务端宿主机（600 权限），严禁分发给任何桌面端客户端
PG_SUPER_PASSWORD=replace-with-32-char-random
WEKNORA_DB_PASSWORD=replace-with-32-char-random
HONCHO_DB_PASSWORD=replace-with-32-char-random
HARNESS_DB_PASSWORD=replace-with-32-char-random
REDIS_PASSWORD=replace-with-32-char-random
MINIO_ROOT_USER=corp_minio_admin
MINIO_ROOT_PASSWORD=replace-with-32-char-random

# 企业已有算力网关（集中配置一处，全中台共享）
CORP_COMPUTE_GATEWAY_URL=https://compute-gateway.corp.internal/v1
CORP_COMPUTE_GATEWAY_KEY=replace-with-gateway-token
CORP_OCR_GATEWAY_URL=https://compute-gateway.corp.internal/v1
HONCHO_DERIVER_MODEL=corp-fast
CORP_EMBEDDING_MODEL=bge-m3

# 企业 SSO 凭据（供 harness-api 换取用户身份并签发内部 RS256 JWT）
SSO_CLIENT_ID=replace-with-sso-client-id
SSO_CLIENT_SECRET=replace-with-sso-secret
```

### 7.6 单机每日备份与防崩运维铁律

1. **每日凌晨自动异地备份**（宿主机 `crontab -e`）：
   ```bash
   0 3 * * * /bin/bash -c '
     TS=$(date +\%F) &&
     docker compose -f /opt/corp-ai/docker-compose.yml exec -T postgres pg_dumpall -U postgres | gzip > /opt/corp-ai/deploy/backups/pg_${TS}.sql.gz &&
     tar -czf /opt/corp-ai/deploy/backups/higress_${TS}.tar.gz -C /opt/corp-ai/deploy higress-data &&
     rsync -az /opt/corp-ai/deploy/backups/ /opt/corp-ai/deploy/minio-data/ backup-nas.corp.internal:/ai-office-backup/ &&
     find /opt/corp-ai/deploy/backups -mtime +14 -delete
   '
   ```
2. **解析并发防打爆**：桌面端白名单文件同步器做客户端退避限速（单文件上限 50MB、并发上传数 `<= 2`），防止早高峰全员开机同时推送大文档打满 `weknora-docreader`。
3. **审计可追溯**：`hermes-core` 的 `HookRegistry` 将 `post_llm_call`、`post_tool_call`、`on_session_end` 以及 `EventType.USAGE` 写入 `harness_db` 审计表，配合 `Higress` 访问日志即可实现按部门/个人维度的调用审计与 Token 成本对账。

---

## 8. 分期落地路线图

| 阶段 | 周期 | 交付里程碑 |
| --- | --- | --- |
| **Phase 1：最小闭环上线** | 1~2 周 | 拉起 9 个核心容器；在 `Higress` 配好逻辑模型映射至算力网关与 `WeKnora` MCP 代理；跑通 `harness-api` SSO 登录 + 桌面端/Web 对话、个人/部门知识库检索与 Honcho 记忆互通 |
| **Phase 2：办公效率闭环** | 2~3 周 | 用 `Higress openapi-to-mcp` 接入 OA/邮箱/日历/工单；上线 `export_office_doc` 导出 MCP、桌面端白名单目录增量同步、IM 交互审批卡片与 ARQ 定时简报任务 |
| **Phase 3：治理与规模化** | 按需 | 按部门开启 `Higress` DLP 脱敏插件；为公司核心制度库按需开启 GraphRAG；宿主机扩容至 64GB 或迁移 K8s 时启用 `Langfuse` 全链路评测与黄金回归集 |

---

## 相关文档

- [文档中心与阅读路径](./index.md)
- [企业级宿主架构蓝图（本地 + 云端）](./enterprise-harness-guide.md)
- [大模型协议与企业网关集成](./providers.md)
- [工具系统、MCP 与生命周期钩子](./tools-and-mcp.md)
- [安全审批与密钥脱敏](./security-and-approval.md)
- [持久化、记忆、技能与自动蒸馏](./persistence-skills-curator.md)
- [子智能体委托与可插拔终端沙箱](./subagents-and-terminals.md)
