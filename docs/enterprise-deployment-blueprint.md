# 企业办公服务端与单机 Docker Compose 部署蓝图

[文档中心](./index.md) · [宿主应用集成](./enterprise-harness-guide.md) · [本地 SQLite 多进程](./local-sqlite-workers.md) · [模型与网关](./providers.md)

本文面向需要在桌面、Web 和企业 IM 之间共享会话、记忆与知识库的团队。建议先确定会话由哪一端执行，再选择部署组件。

**本仓库交付 Python SDK、原生扩展源码和离线示例。** 下文的 `harness-api`、`harness-worker`、数据库适配器、镜像、网关路由和沙箱服务都是宿主项目的建设项。Compose 模板可用于检查服务连接与配置引用，实际启动前还要提供镜像、账号、密钥、数据库迁移和外部服务。

如果只需在一台电脑运行多个 Hermes Core 进程，优先用[宿主队列与本地 SQLite](./local-sqlite-workers.md)。该场景可以跳过下文的集中服务。

## 1. 选择执行位置

| 部署形态 | 在哪里创建 `AIAgent` | 文件与终端 | 会话归属 |
| --- | --- | --- | --- |
| 瘦桌面、Web 或 IM | 服务端 Worker | 经用户授权上传的文件、服务端受控工具或独立沙箱 | 服务端负责调度和存储，客户端订阅结果 |
| 桌面需要本地工作区 | 桌面宿主 | 由桌面端核验工作区权限并审批本机操作 | 可以使用本地库。若与云端共享同一会话，桌面端也要加入统一调度，接手前重新加载历史 |
| 云端定时任务 | 调度器选定的 Worker | 为任务单独配置允许工具及数据范围 | 独立运行 ID 和会话，仍要协调与交互任务重叠的工作区或技能库 |

客户端仅保留应用登录会话或受限的短期凭证，模型供应商密钥留在网关或服务端。若 Worker 执行回合，桌面的文件路径对 Worker 没有本地含义。需要访问桌面资源时，另行设计按用户授权的文件桥接、版本冲突检测和断线处理。

## 2. 服务分工与网络

```mermaid
flowchart TB
    Client["桌面 / Web / 企业 IM"] --> Edge["入口网关 · 可选 Higress"]
    Edge --> API["harness-api · 认证、业务授权、事件与控制"]
    API --> Tasks["任务表与调度队列"]
    Tasks --> Worker["harness-worker · 嵌入 hermes-core"]
    API --> PG["PostgreSQL · 会话、任务与审计"]
    Worker --> PG
    Worker --> Inference["企业算力网关 · 逻辑模型路由"]
    Worker --> Memory["记忆适配器 · 可接 Honcho"]
    Worker --> Search["授权检索 / MCP · 可接 WeKnora"]
    Search --> Objects["原文与导出文件 · 可接 MinIO"]
    Worker --> Sandbox["独立执行服务 · 可选 runsc 环境"]
    Worker --> API
```

| 位置 | 参考选型 | 需要宿主实现或核验 |
| --- | --- | --- |
| 接入层 | 现有反向代理或 Higress，企业 SSO，`harness-api` | 认证回调、租户与成员映射、限流、请求 ID、流式转发、断连和超时。只允许受信入口写入身份字段 |
| 执行层 | Python 3.14+、`hermes-core`、`harness-worker` | 模型路由、工具白名单、审批与澄清、事件桥接、取消、保存失败的核对和恢复 |
| 模型层 | 企业已有算力网关 | 为对话、辅助任务和委托模型分别定义逻辑名称、协议、超时和用量归属。按检索服务需求再接嵌入、重排和 OCR |
| 调度与数据层 | PostgreSQL 存储任务与会话，Redis 可配合 ARQ 派发任务 | 持久任务表、幂等键、资源领取、超时接管、后台调度和失败重投。需自建 `SessionStore`，并验证选用队列客户端与 Python 版本兼容 |
| 记忆和检索 | Honcho、WeKnora，可选独立文档解析服务与 MinIO | 按用户和数据域拆分授权、检索过滤、删除传播与导出权限。先核实各版本的运行依赖、数据格式和接口 |
| 执行环境 | 独立沙箱管理服务，可评估 gVisor / `runsc` | 宿主实现 `TerminalBackend`、资源限额、挂载检查、网络规则和异常回收，子任务单独验证 |

建议将连接分为三类。入口只接收必要的应用流量。数据网络只供授权服务访问数据库、队列和对象存储。模型、MCP、知识库和沙箱通过受控出口或专用服务网络访问。网关路由、出站规则、证书和租户授权需要在实际环境中验证，不能只根据网络名称判断隔离效果。

单机可以先使用外部模型网关，无需在这台机器运行推理服务。评估是否合用数据库实例时，分别核实扩展、迁移权限、备份窗口和资源上限。每个服务使用单独的数据库角色与对象存储权限。共享实例时把恢复演练覆盖到各业务库。

## 3. 服务端装配 SDK

### 3.1 解析路由并创建实例

`harness-api` 根据已认证的主体查出可用的会话和模型别名。Worker 获得执行权后从配置服务取得 `ProviderConfig`，注入对应租户的会话视图和用户的记忆、技能实现。以下工厂既能传入模拟模型离线验证，也能由宿主连接已授权的网关。

```python
from hermes_core import (
    AIAgent, AgentConfig, ApprovalConfig, HookRegistry, LLMClient, MCPServerConfig,
    MemoryStore, ProviderConfig, ScopedSessionStore, SessionStore, SkillSource, ToolRegistry,
)


def build_office_agent(
    *,
    tenant_id: str,
    session_id: str,
    route: ProviderConfig,
    store: SessionStore,
    memory: MemoryStore,
    skills: SkillSource,
    knowledge: MCPServerConfig | None = None,
    client: LLMClient | None = None,
    hooks: HookRegistry | None = None,
) -> AIAgent:
    if not tenant_id or not session_id:
        raise ValueError("缺少已授权的租户或会话 ID")
    config = AgentConfig(
        provider=route,
        session_id=session_id,
        approval=ApprovalConfig(mode="ask"),
        mcp_servers=(knowledge,) if knowledge is not None else (),
    )
    return AIAgent(
        config,
        llm_client=client,
        session_store=ScopedSessionStore(store, tenant_id),
        memory_store=memory,
        skill_source=skills,
        hook_registry=hooks,
        tool_registry=ToolRegistry(),
    )
```

该工厂不注册内置文件、终端或记忆写入工具。显式注入的 `memory` 和 `skills` 仍可影响系统提示词。传入 `knowledge` 后，进入 `async with agent` 会尝试发现并注册对应 MCP 工具。需要强制依赖某个工具的任务应在执行前核对连接结果和 `enabled_tool_names`，缺少时停止任务或明确告知调用方。

以下是网关配置函数。参数由宿主从受信配置和凭证服务获取。`corp-main` 与 `search_documents` 需要换成网关及 MCP 服务真实支持的名称。

```python
from hermes_core import ApiMode, MCPServerConfig, ProviderConfig


def office_endpoints(model_url: str, model_token: str, mcp_url: str, mcp_token: str):
    route = ProviderConfig(
        api_mode=ApiMode.CHAT_COMPLETIONS,
        model="corp-main",
        base_url=model_url,
        api_key=model_token,
    )
    knowledge = MCPServerConfig(
        name="knowledge",
        transport="streamable_http",
        url=mcp_url,
        headers={"Authorization": f"Bearer {mcp_token}"},
        allowed_tools=("search_documents",),
    )
    return route, knowledge
```

`allowed_tools` 约束发现范围。检索服务仍要按用户验证资料权限。模型、记忆、MCP 使用各自的访问凭证。切换模型时核实协议、上下文窗口和历史回放是否兼容。已连接的 MCP 服务如需更换身份，先结束相应会话的在途任务，关闭旧连接，再用新配置重建实例。

### 3.2 存储适配器的验收条件

| 接口 | 实现要点 | 首个失败用例 |
| --- | --- | --- |
| [`SessionStore`](../hermes_core/runtime/protocols.py) | 会话归属、消息顺序、工具回放字段、用量增量与提示词更新。实现带版本校验的历史替换，避免读旧快照后覆盖新消息 | 在保存消息后模拟用量落库失败，确认可核对、补写且不会重复执行工具 |
| `MemoryStore` | 实现 `read`、`write`、`append`、`delete`、`list_entries`、`search`。远端追加需要原子操作或版本检查。若记忆服务只能做语义召回，可将键值记录保存在宿主库，另行同步提取任务 | 两个回合同时追加同一条记忆，不丢更新。用户删除记忆后，后续检索与新提示词不再使用过期副本 |
| `SkillSource` | 按租户或工作区取技能和附件。公共库按只读处理，个人库的发布、删除和蒸馏走宿主审核 | 退回提案时原技能和附件保留，后续自动任务不得绕过审核 |
| `TerminalBackend` | 检查远端命令、工作目录、环境、取消与后台能力。单独验证内置文件工具、`execute_code` 和派生子任务的实际执行位置 | 任务中断或 Worker 消失后，确认子进程、挂载和残留文件得到处理 |

固定资料适合在提示词构建时通过 `MemoryStore.render_for_prompt` 读取。每轮变化的资料可由检索工具按需返回，保留来源并标明外部内容。避免直接改写助手工具调用与对应结果之间的消息。撤销访问权限时还要评估热实例、缓存的系统提示词和已持久化历史，必要时停止旧会话并从获准的数据重建。

同步到 Honcho 等外部服务时，可在宿主保存任务结果的事务中记录一条待发送事件，后台按事件 ID 去重投递。SDK 正常返回、宿主提交结果和下游消费是三个独立步骤。`post_llm_call` 只覆盖主回合成功路径，不能代替任务状态表。详细接口和示例见[存储手册](./persistence-skills-curator.md)和[审计与事件桥接](./enterprise-harness-guide.md)。

## 4. 一次请求的状态与异常处理

| 阶段 | 正常路径 | 失败后怎么处理 |
| --- | --- | --- |
| 接收 | 验证身份、会话和业务请求 ID，记录任务 | 重复请求先查既有任务和投递状态 |
| 领取 | 原子领取会话及共享资源，提交后再调用模型 | 资源忙时留在队列中，等待人机交互时也要维持执行权 |
| 执行 | 发送带 `turn_id` 的事件，展示审批请求 | 只把停止、纠偏和答复发给当前持有者。租约失效时停止新派发，核对旧写者是否已退出 |
| 保存 | 检查 `completed`、`usage`、`metadata.get("persistence_errors")` 或 `TURN_END.data` | 核对消息、用量和外部副作用，保留待处理状态。回复生成成功时也可能有保存异常 |
| 交接 | 等待相关写入结束，登记结果，释放资源，异步通知客户端 | 通知失败重投消息。进程退出或结果不明时先查业务凭据，禁止直接重放有副作用的整轮工具 |

远程执行服务只接受受限任务描述。镜像、挂载、运行用户、网络和资源上限由执行服务决定。下面模板不向 API 或 Worker 挂载 Docker 套接字。若采用容器 API 代理，需额外验证具体创建参数、主机路径和权限控制。

## 5. 单机 Compose 参考模板

本模板部署宿主 API、Worker、任务数据库和队列四个角色，适合先验证最小业务流程。入口网关、算力网关、记忆、知识库、对象存储和沙箱按独立服务接入。若放在同一主机，使用各组件已验证的部署文件和专用服务地址，分别检查依赖及持久卷。

### 接入前准备

1. 准备宿主镜像。示例约定入口为 `corp_harness.api` 和 `corp_harness.worker` 两个 Python 模块，API 进程在容器内监听 `0.0.0.0:8090`。在宿主项目里实现读取 `APP_CONFIG_FILE` 并创建上述依赖的逻辑。
2. 准备支持模板中启动参数的 PostgreSQL 和 Redis 镜像。使用已验证的版本或镜像摘要。宿主部署目录提供下列文件，密钥由部署系统生成并限制读取权限。
3. 首次启动时单独完成数据库角色、库、权限和表迁移。应用仅使用各自的业务账号，数据库初始化凭证只交给数据库容器。升级已有数据卷前先备份，并在副本上验证迁移。

```text
compose.yaml
images.env                   # 四个镜像引用，不存凭证
secrets/
  postgres_password          # 数据库初始化密码
  redis.conf                 # 访问控制、监听和 /data 持久化配置
  api.json                   # 应用数据库与队列凭证、SSO、签名或验签配置
  worker.json                # Worker 数据库与队列凭证、模型和服务配置
```

`images.env` 需要给出 `HARNESS_API_IMAGE`、`HARNESS_WORKER_IMAGE`、`POSTGRES_IMAGE` 和 `REDIS_IMAGE`。宿主配置内数据库与队列地址分别为 `postgres:5432` 和 `redis:6379`。独立容器不能通过自身的 `localhost` 访问另一个服务。配置文件字段及迁移入口属于宿主约定。

```yaml
name: hermes-office
services:
  postgres:
    image: "${POSTGRES_IMAGE:?set POSTGRES_IMAGE}"
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/postgres_password
      PGDATA: /var/lib/postgresql/data/pgdata
    volumes:
      - pg-data:/var/lib/postgresql/data
    secrets: [postgres_password]
    networks: [data]
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "postgres"]
      interval: 10s
      timeout: 5s
      retries: 10

  redis:
    image: "${REDIS_IMAGE:?set REDIS_IMAGE}"
    command: ["redis-server", "/run/secrets/redis_config"]
    volumes:
      - queue-data:/data
    secrets: [redis_config]
    networks: [data]

  harness-api:
    image: "${HARNESS_API_IMAGE:?set HARNESS_API_IMAGE}"
    command: ["python", "-m", "corp_harness.api"]
    environment:
      APP_CONFIG_FILE: /run/secrets/api_config
    secrets: [api_config]
    ports: ["127.0.0.1:8090:8090"]
    networks: [edge, data]
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_started

  harness-worker:
    image: "${HARNESS_WORKER_IMAGE:?set HARNESS_WORKER_IMAGE}"
    command: ["python", "-m", "corp_harness.worker"]
    environment:
      APP_CONFIG_FILE: /run/secrets/worker_config
    secrets: [worker_config]
    networks: [services, data]
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_started

networks:
  edge: {}
  services: {}
  data:
    internal: true

volumes:
  pg-data: {}
  queue-data: {}

secrets:
  postgres_password:
    file: ./secrets/postgres_password
  redis_config:
    file: ./secrets/redis.conf
  api_config:
    file: ./secrets/api.json
  worker_config:
    file: ./secrets/worker.json
```

模板将 API 映射到宿主机回环地址，假设入口代理能从宿主机访问该地址。若网关也是容器，应接入受控的 `edge` 网络并使用服务名。Worker 通过队列和数据库与 API 交换任务及结果。`services` 网络还需部署方配置真实服务的可达路径和出口限制。`service_started` 仅表示容器进程已启动，应用要处理连接未就绪和运行中断线。

在准备好的部署目录执行静态检查。下列命令不会启动容器。

```bash
docker compose --env-file images.env -f compose.yaml config --quiet
docker compose --env-file images.env -f compose.yaml config --services
```

预期服务名为 `postgres`、`redis`、`harness-api` 和 `harness-worker`。通过配置检查只能说明 Compose 能解析模板。正式接入前还要验证镜像入口、密钥文件读取、服务连接、迁移和授权。先在隔离环境启动数据服务，运行宿主迁移，确认业务账号能够按授权读写后，再启动 API 与 Worker。

## 6. 容量、恢复与上线验收

按实际场景压测。分别记录冷启动与恢复延迟、并发回合数、流式首字延迟、队列等待、数据库写入等待、长文档解析峰值、沙箱占用和积压恢复时间。根据测量结果调整 Worker 并发和资源上限。将数据库、对象存储、业务配置及恢复所需的密钥纳入备份计划，定期在隔离目录或新卷恢复。恢复演练期间暂停真实通知和外部写工具。

| 阶段 | 可验证的交付条件 |
| --- | --- |
| SDK 集成 | [离线示例](../examples/cloud_multitenant_harness.py)通过。两个租户使用相同会话 ID 时各自恢复自己的历史，未授权工具不可见 |
| 服务联调 | 实际网关可完成流式对话和一次受限检索。拒绝或撤销权限后无法获得原资料。审批逾期、断线和取消均有可观察的终态 |
| 多进程与故障 | 人为制造重复投递、保存失败和 Worker 退出，已完成的外部操作不重复执行，旧持有者无法继续写入或释放新占用 |
| 运维交接 | 从备份恢复一条含工具结果的会话，核对用量、附件与权限。记录镜像摘要、数据库迁移版本、回滚步骤和仍未验证的集成 |

[返回文档中心](./index.md) · [配置与热更新](./configuration.md) · [审批和脱敏](./security-and-approval.md) · [工具与 MCP](./tools-and-mcp.md)
