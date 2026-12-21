# 单机多进程共享本地 SQLite

同一台电脑上的桌面应用、后台 Worker 和定时任务都可以运行 Hermes Core。**由上层应用决定哪个进程执行下一轮，取得执行权后再构造 `AIAgent`。** 各进程使用同一个本地 SQLite 文件，各自打开连接。单机方案无需另起 Redis 或调度服务。

如果所有请求都通过一个主进程，最简单的做法是由主进程按会话排队，并将同一会话固定交给一个 Worker。多个进程需要独立领取任务时，再使用下文的 SQLite 协调表。两种方式都要处理不同会话写入同一目录的冲突。

## 单一调度进程与常驻 Worker

在仓库根目录运行以下离线示例。它启动两个独立进程，在不同租户中复用同名会话，停止两个进程后用单个新进程恢复其中一个会话。

```bash
uv run --frozen python examples/local_worker_pool.py
```

[示例源码](../examples/local_worker_pool.py) 使用 `spawn`。主进程根据授权后的 `(tenant, session)` 计算稳定摘要，按进程数取模。同一会话的任务按收到的顺序执行。每个进程独立打开 SQLite 连接，创建工作线程池，在持有会话期间保留热实例。`LocalWorkers(path, count, max_active=8)` 中的 `max_active` 限制每个进程同时运行的会话数。示例用一个存储线程处理最多 8 项已就绪的独立操作，见[线程池配置](./configuration.md#execution-pools)。模型客户端按租户复用，假设每个租户只有一套凭证、端点和 TLS 配置。

示例中的 `X-Session-Affinity` 仅演示宿主如何向已约定的网关传递同一个键。SDK 不会自动添加此头。摘要不能代替鉴权，也不能保证服务端缓存命中。真实上游的路由或前缀缓存收益需单独用其遥测验证。

这个示例的会话集合有限，只有一个调度者，工具表为空。更改进程数前先停止接单并等旧进程退出。长期运行时还要限制等待队列和热实例数，在回收空闲实例前检查借用者。若进程失联、写入报错或收到超时，暂停该分片，核对状态后再恢复。多个独立调度者或共享可写工作区应继续使用下文的资源领取流程。

## 哪一层提供互斥

| 机制 | 生效范围 | 宿主仍需处理 |
| --- | --- | --- |
| `AIAgent` 回合锁 | 同一个实例的同步和异步回合 | 两个独立实例即使在同一个进程中，也要协调同一会话 |
| 文件工具事务锁 | 同一工具注册表与共享这把锁的子代理，对文件编辑的读、改、写整体加锁 | 独立注册表、另一个进程、终端命令和外部编辑器 |
| `SQLiteSessionStore` 写事务 | 存储方法内的数据库修改 | 从加载历史到回合收尾的整个操作，以及数据库外的文件副作用 |
| 下文的宿主协调表 | 访问同一数据库且遵守同一领取协议的调用者 | 身份校验、队列顺序、执行失败核对和崩溃恢复 |

Hermes Agent main 的 `state.db` 会话租约属于其应用运行时。本例使用独立的 SDK 数据库和宿主业务表，不要直接将原应用的 `state.db` 传给 SDK。参见[两条 main 与 core 的存储边界](./main-tracking.md#contracts)。

## 哪些任务需要排队

| 场景 | 宿主如何安排 |
| --- | --- |
| 相同租户、相同会话 | 按 `(tenant_id, session_id)` 串行执行完整回合，包括交互请求和后台任务。需要严格先后顺序时只允许队首任务领取 |
| 不同会话写同一工作区 | 额外独占工作区。即使租户或会话 ID 不同，物理写入范围重叠时也使用同一个资源标识 |
| 不同会话、互不重叠的工作区 | 可以并行执行。SQLite 只在短暂的写事务期间串行写入 |
| 共享技能库或长期记忆 | 技能发布、删除和会话结束时的自动蒸馏也要协调。长期记忆由注入的 `MemoryStore` 负责并发更新，默认内存对象只在当前实例可见 |

工作区标识由宿主根据实际写入范围分配。把路径别名、父子目录和同一卷的不同挂载路径映射到同一标识。无法预判工具会修改哪些文件时，先按整个工作区协调。只有能保证只读且允许读取中间状态的任务才可省略工作区独占。

## 一次回合的顺序

1. 首次安装或升级时由一个进程先备份旧库、完成 SDK 初始化和宿主表迁移，再启动其余 Worker。每个进程启动后打开自己的 `SQLiteSessionStore(db_path)`，并为宿主调度单独打开连接。统一使用同一台设备上的本地数据库绝对路径。不要在进程间传递已打开的连接，也不要用 `:memory:`。
2. 在一个[短事务](https://www.sqlite.org/lang_transaction.html)里领取任务及它需要的全部资源。任一资源已被占用就回滚，保留排队状态。成功时立即提交，模型推理、审批和工具执行都在事务外进行。
3. 取得执行权后，用 `ScopedSessionStore(store, tenant_id)` 和原 `session_id` 构造 Agent。进程 A 完成后，进程 B 先前缓存的实例仍保留旧历史。即使两次执行没有重叠，直接复用 B 的旧实例也会漏掉 A 的回答。
4. 等待回合结束，检查 `TurnResult.completed` 及 `metadata` 中的持久化错误。流式宿主还要检查 `TURN_END.data` 并等待流清理。待会话结束钩子、技能写入及相关后台写任务结束后，再提交任务结果并释放资源。
5. 保存失败、执行中断或进程退出时，先核对已提交的消息、用量和外部副作用，再决定补写、重试或人工处理。不要仅因没有收到最终回复而再次执行整轮工具。

`ScopedSessionStore` 负责租户隔离，`message_revision` 用于发现过期的历史替换。这两项均不会替宿主分配执行权，也不会自动刷新其他进程中的 Agent。详见[会话持久化与恢复](./persistence-skills-curator.md)。

## 最小宿主示例

下例适用于多个进程直接竞争同一回合的执行权。`sessions` 和 `messages` 由 SDK 管理，`app_resource_locks` 是宿主自建表。示例采用保守的故障处理，**只有明确成功才主动释放**。没有自动抢占、任务队列或心跳。若已有队列，请将任务状态变更和相应的占用、释放操作放进同一短事务。

```python
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from hermes_core import (
    AIAgent, AgentConfig, LLMClient, ScopedSessionStore, SQLiteSessionStore,
    ToolRegistry, TurnResult,
)


def claim(db: sqlite3.Connection, keys: set[str]) -> str | None:
    owner = uuid4().hex  # 每次执行独立生成，不复用进程号
    db.execute("BEGIN IMMEDIATE")
    try:
        for key in sorted(keys):
            changed = db.execute(
                "INSERT INTO app_resource_locks(resource_key, owner_id) VALUES (?, ?) "
                "ON CONFLICT(resource_key) DO NOTHING",
                (key, owner),
            ).rowcount
            if changed == 0:
                db.execute("ROLLBACK")
                return None
        db.execute("COMMIT")
        return owner
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def run_one(
    db_path: Path,
    tenant_id: str,
    workspace_id: str,
    config: AgentConfig,
    client: LLMClient,
    prompt: str,
) -> TurnResult | None:
    if not (db_path.is_absolute() and tenant_id and config.session_id and workspace_id and config.workspace_dir):
        raise ValueError("请指定数据库绝对路径、租户、会话和工作区")
    keys = {
        json.dumps(["session", tenant_id, config.session_id]),
        json.dumps(["workspace", workspace_id]),
    }
    with SQLiteSessionStore(db_path) as store, closing(
        sqlite3.connect(db_path, autocommit=True, timeout=5)
    ) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS app_resource_locks ("
            "resource_key TEXT PRIMARY KEY NOT NULL, owner_id TEXT NOT NULL)"
        )
        owner = claim(db, keys)
        if owner is None:
            return None  # 由宿主重新排队，不创建 Agent

        scoped = ScopedSessionStore(store, tenant_id)
        with AIAgent(
            config,
            session_store=scoped,
            llm_client=client,
            tool_registry=ToolRegistry(),
        ) as agent:
            result = agent.run_conversation(prompt)

        if result.completed and not result.metadata.get("persistence_errors"):
            db.execute("DELETE FROM app_resource_locks WHERE owner_id = ?", (owner,))
        return result
```

调用者负责提供经过授权的 `workspace_id` 和对应的 `config.workspace_dir`，并管理注入的客户端。示例用空注册表和未配置 MCP 的 `AgentConfig` 验证调度。接入业务工具时只注册已授权的工具，将其可能写入的共享资源全部纳入 `keys`，并等待所有写任务结束。返回 `None` 表示资源冲突，由宿主稍后重试领取。返回 `TurnResult` 时检查完成和持久化状态。若进程崩溃或结果不确定，示例会留下占用记录，需要先核对再由宿主清理。

例如，A 持有会话 `s1` 和工作区 `w1` 时，B 申请 `s2 + w1` 会整笔回滚，C 仍能领取 `s2 + w2`。A 释放后，B 若改为接手 `s1`，应在新的 `AIAgent` 中看到 A 已保存的问答。仅有资源互斥无法阻止同一请求在释放后被再次提交，业务去重还需检查任务幂等键。

SQLite 自身的写锁等待超时可能抛出 `sqlite3.OperationalError`，需区分领取前的数据库繁忙与执行后的结果不确定。`busy_timeout_ms` 控制数据库等待时间，与回合时长无关。

## 长任务和异常接管

有自动恢复需求时，在宿主侧扩展以下记录。SDK 不创建这些业务表。

| 宿主表 | 建议记录 | 用途 |
| --- | --- | --- |
| `app_agent_tasks` | 任务 ID、幂等键、租户、会话、排队序号、状态、执行标识 | 去重、按序领取、记录结果或待核对状态 |
| `app_workers` | 进程启动时生成的 Worker ID、心跳时间、状态 | 定位正在执行请求的进程，转发停止、纠偏和审批操作 |
| `app_resource_locks` | 资源键、执行标识、Worker ID、`generation`、`expires_at` | 续约、识别迟到的旧执行者、控制接管 |

从最小示例升级到租约方案时，应同步迁移表结构和领取逻辑。允许 `owner_id` 为空，用条件更新领取空闲行并递增 `generation`，释放时清空持有者并保留该行。续约、完成和释放均按资源键、持有者和代次做条件更新。影响行数不符时停止派发新操作，防止旧进程误释放新进程的资源。长任务应独立续约，等待模型和人工审批时也要维持心跳。

**租约过期只能说明需要检查。** 当前 SDK 的消息追加、用量更新和文件工具都不会校验宿主的 `generation`。接管前应确认旧进程及其派生写任务已停止，或让所有写入通过能校验代次的统一入口。外部编辑器、独立 Shell 和绕开调度的程序不受协调表约束。若必须防止覆盖，还需统一写入路径或在提交时检测文件版本冲突。

## 验收清单

- 两个进程争用相同会话，后到者等待。移交后第二次模型请求中包含第一轮用户消息、助手回答和新消息。
- 不同会话争用相同工作区，失败者不残留会话占用。互不冲突的任务仍能在第一个模型请求返回前开始。
- 进程在工具写入后异常退出，任务进入核对流程。旧持有者不能清除新持有者的记录。
- 多机部署采用支持跨主机协调的存储和调度器。SQLite WAL 依赖同机共享内存，不能将本方案直接搬到网络文件系统。参见 [SQLite WAL 并发说明](https://www.sqlite.org/wal.html#concurrency)。

另见[宿主会话池与定时任务](./enterprise-harness-guide.md)和[工具执行与文件并发](./tools-and-mcp.md)。
