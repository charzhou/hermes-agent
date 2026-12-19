# 持久化、技能库与会话后自动蒸馏（Persistence, Skills & SkillCurator）

`hermes-core` 将会话记录、跨会话记忆与可复用技能完全抽象为纯依赖注入协议（`SessionStore`、`MemoryStore`、`SkillSource`），并内置零配置开箱即用的内存实现、生产级 SQLite WAL + FTS5 实现、防符号链接逃逸的目录技能源，以及会话后自动技能蒸馏引擎 `SkillCurator`。

> 导航：[文档索引](./index.md) · [架构设计](./architecture.md) · [配置与热更新](./configuration.md) · [安全与审批](./security-and-approval.md) · [企业 Harness 实战](./enterprise-harness-guide.md) · [API 参考](./api-reference.md)

---

## 1. 会话持久化（`SessionStore`）

### 1.1 数据模型与抽象协议

所有存储数据模型定义在 `hermes_core.runtime.protocols`（并由 `hermes_core.persistence` 统一重导出）：

| 数据模型 | 核心字段 | 说明 |
| :--- | :--- | :--- |
| `SessionRecord` | `session_id`、`tenant_id=""`、`messages`、`system_prompt`、`model`、`parent_session_id`、`title`、`created_at`、`updated_at`、`metadata`、`input_tokens`、`output_tokens`、`cache_read_tokens`、`cache_write_tokens`、`reasoning_tokens`、`tool_call_count` | 完整会话快照与 Token 计费统计 |
| `MessageRecord` | `role`、`content`、`tool_call_id`、`tool_calls`、`tool_name`、`reasoning`、`reasoning_details`、`finish_reason`、`token_count`、`timestamp`、`metadata`、`id` | 规范消息结构，提供 `to_api_message()` / `from_api_message()` |
| `SearchHit` | `session_id`、`message_index`、`role`、`snippet`、`score`、`timestamp`、`session_title`、`metadata` | 跨会话全文检索命中条目（供 `session_search` 工具与业务搜索使用） |

`SessionStore` 抽象基类要求实现以下核心接口（并提供 `create`/`get`/`save` 便捷别名）：
- `create_session(session_id=None, *, model=None, system_prompt=None, parent_session_id=None, title=None, metadata=None) -> SessionRecord`
- `get_session(session_id) -> SessionRecord | None`
- `save_session(record) -> None`
- `append_message(session_id, message) -> None`
- `update_messages(session_id, messages) -> None`（压缩或消息修复后全量同步）
- `list_sessions(*, limit=50, offset=0, parent_session_id=None) -> list[SessionRecord]`
- `delete_session(session_id) -> bool`
- `search_messages(query, *, limit=20, session_id=None, roles=None) -> list[SearchHit]`
- `close() -> None`

---

### 1.2 `SQLiteSessionStore` 深度剖析

`SQLiteSessionStore(db_path, *, busy_timeout_ms=5000)` 仅在调用方显式实例化时才初始化数据库文件，绝不触碰任何默认目录。其生产特性包括：

1. **WAL 并发与线程安全**：
   - 文件数据库自动启用 `PRAGMA journal_mode = WAL`、`PRAGMA synchronous = NORMAL`、`PRAGMA foreign_keys = ON` 和可配置 `busy_timeout_ms`。
   - 写事务统一使用 `BEGIN IMMEDIATE` 并由实例级 `threading.RLock` 保护，支持多线程并发读写。
2. **复合主键与原生租户隔离**：
   - `sessions` 表使用复合主键 `PRIMARY KEY (tenant_id, session_id)`，`messages` 表通过 `FOREIGN KEY (tenant_id, session_id) REFERENCES sessions(tenant_id, session_id) ON DELETE CASCADE` 强关联。
   - 打开旧版单列主键 SQLite 库时会自动执行向后兼容的增量迁移（补齐 `tenant_id` 与 `extra_json` 列），并在检测到跨租户主键碰撞时抛出 `PermissionError` 阻断劫持。
3. **非破坏性幂等 Upsert**：
   - `create_session()` 使用 `INSERT ... ON CONFLICT(...) DO UPDATE SET ...`，**绝不使用**会触发 `ON DELETE CASCADE` 清空历史消息的 `INSERT OR REPLACE`，重复创建或恢复同 ID 会话时完整保留既有消息与 Token 统计。
4. **FTS5 全文检索与安全查询清洗**：
   - 自动维护 `messages_fts` 虚拟表（`porter unicode61` 分词器）及 `AFTER INSERT/DELETE/UPDATE` 触发器；上下文压缩重写消息时索引实时同步。
   - `_sanitize_fts5_query` 自动清除 NUL 字节（`\x00`）与特殊语法字符防止 FTS5 语法崩溃；对标点或子串查询自动优雅降级至参数化 `LIKE ... ESCAPE '\'`。
5. **无损保留全部模型协议回放 Sidecar**：
   - 除主列外，所有额外消息键均序列化至 `extra_json` 列并在读取时原样还原，确保跨进程重启或冷恢复后各协议多轮推理状态完整无损：
     - `anthropic_content_blocks`（Anthropic `thinking` / `redacted_thinking` / `tool_use` 原始块）
     - `google_content_parts`（Google Gemini `thought` 与 Base64 编码的 `thought_signature`）
     - `codex_reasoning_items`、`codex_message_items`（OpenAI Responses API 加密推理项）
     - `extra_content`、`display_kind`、`api_content`、`reasoning_content`、`is_context_summary`、`token_count`、`metadata`
   - 兼容 `timestamp=None` 等边界输入，不会引发类型转换异常。

---

### 1.3 多会话共享存储与多租户隔离（`ScopedSessionStore`）

在桌面多标签页或云端多租户服务中，通常多个 `AIAgent` 共享同一个底层 `SessionStore` 实例。请遵循以下最佳实践：

1. **所有权隔离（`_owns_session_store`）**：
   只要是通过 `AIAgent(..., session_store=store)` 外部注入的存储，`_owns_session_store` 自动为 `False`；调用 `agent.close()` / `await agent.aclose()` **绝不会**关闭共享的 `store`，由宿主服务在进程停机时统一调用 `shared_store.close()`。
2. **强制租户视图（`ScopedSessionStore`）**：
   永远使用 `ScopedSessionStore(shared_store, tenant_id)` 包装后再注入给每个租户的 `AIAgent`：
   - 对原生支持租户列的存储（`SQLiteSessionStore`、`InMemorySessionStore`），直接透传 `tenant_id=...` 走 SQL / 复合键原生隔离；
   - 对未实现原生租户列的第三方自定义 `SessionStore`，自动采用长度前缀命名空间 `f"{len(tenant_id)}:{tenant_id}:{session_id}"` 进行透明隔离与结果过滤（避免分隔符注入碰撞），且 `ScopedSessionStore.close()` 恒为 no-op。
   - **安全保证**：不同租户即便使用完全相同的 `session_id`（如 `"default"`），在读写、列表、`delete_session` 和 `session_search` 全文检索中均 100% 相互不可见。

```python
from hermes_core import (
    AIAgent,
    AgentConfig,
    ProviderConfig,
    SQLiteSessionStore,
    ScopedSessionStore,
)

# 全局共享单个 SQLiteSessionStore（由宿主统一管理关闭）
shared_db = SQLiteSessionStore("./enterprise_sessions.db")

store_a = ScopedSessionStore(shared_db, tenant_id="tenant-alpha")
store_b = ScopedSessionStore(shared_db, tenant_id="tenant-beta")

# 两个租户均使用相同的 session_id="chat-001"，彼此完全隔离
agent_a = AIAgent(
    AgentConfig(provider=ProviderConfig(model="gpt-4o", api_key="sk-a"), session_id="chat-001"),
    session_store=store_a,
)
agent_b = AIAgent(
    AgentConfig(provider=ProviderConfig(model="gpt-4o", api_key="sk-b"), session_id="chat-001"),
    session_store=store_b,
)

# 关闭单个 Agent 不会关闭 shared_db
agent_a.close()
agent_b.close()
shared_db.close()
```

### 1.4 选型边界：SQLite vs 企业级数据库（PostgreSQL 等）

| 维度 | `SQLiteSessionStore` | 自定义 PostgreSQL / MySQL / DynamoDB `SessionStore` |
| :--- | :--- | :--- |
| 适用场景 | 本地办公桌面端、单节点内网服务、无状态单 Pod 临时缓存、集成测试 | 多副本 K8s 水平扩展云端平台、跨可用区高可用、集中合规审计归档 |
| 并发写入 | 单机 WAL 多读单写（支持 `busy_timeout_ms`） | 原生高并发 MVCC / 分区表 / 读写分离 |
| 检索能力 | 内置 FTS5 + `LIKE` 降级 | `tsvector`/GIN 索引、pgvector 或 Elasticsearch 联动 |

实现自定义企业级 `SessionStore` 只需继承 `SessionStore`（并可选声明 `_supports_tenant_scoping = True` 以配合 `ScopedSessionStore` 原生下推 `tenant_id` 参数）：

```python
from collections.abc import Mapping, Sequence
from typing import Any
from hermes_core.persistence import (
    MessageRecord,
    SearchHit,
    SessionRecord,
    SessionStore,
    normalize_message_dict,
)


class PostgresSessionStore(SessionStore):
    """自定义企业级数据库 SessionStore 骨架（配合连接池与 JSONB 列使用）。"""

    _supports_tenant_scoping = True  # 启用 ScopedSessionStore 原生 tenant_id 下推

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def create_session(
        self,
        session_id: str | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        tenant_id: str = "",
    ) -> SessionRecord:
        # 使用 INSERT INTO sessions (...) VALUES (...) ON CONFLICT (tenant_id, session_id) DO UPDATE ...
        return SessionRecord(
            session_id=session_id or "generated-id",
            tenant_id=tenant_id,
            model=model,
            system_prompt=system_prompt,
            parent_session_id=parent_session_id,
            title=title,
            metadata=dict(metadata or {}),
        )

    def get_session(self, session_id: str, *, tenant_id: str = "") -> SessionRecord | None:
        return None  # 按 (tenant_id, session_id) 查询 sessions 与 messages JSONB

    def save_session(self, record: SessionRecord, *, tenant_id: str | None = None) -> None:
        _ = (record, tenant_id)  # 在单事务中更新 sessions 并替换 messages

    def append_message(
        self,
        session_id: str,
        message: Mapping[str, Any] | MessageRecord,
        *,
        tenant_id: str = "",
    ) -> None:
        payload = normalize_message_dict(message)  # 完整保留所有 provider replay sidecar 字段
        _ = (session_id, payload, tenant_id)

    def update_messages(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any] | MessageRecord],
        *,
        tenant_id: str = "",
    ) -> None:
        _ = (session_id, [normalize_message_dict(m) for m in messages], tenant_id)

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        parent_session_id: str | None = None,
        tenant_id: str = "",
    ) -> list[SessionRecord]:
        _ = (limit, offset, parent_session_id, tenant_id)
        return []

    def delete_session(self, session_id: str, *, tenant_id: str = "") -> bool:
        _ = (session_id, tenant_id)
        return False

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 20,
        session_id: str | None = None,
        roles: Sequence[str] | None = None,
        tenant_id: str = "",
    ) -> list[SearchHit]:
        _ = (query, limit, session_id, roles, tenant_id)
        return []
```

---

## 2. 长期记忆存储（`MemoryStore`）

`MemoryStore` 用于保存跨会话复用的用户偏好、项目规范与环境事实，每个条目由 `(namespace, key)` 唯一标识（默认 `namespace="memory"`，支持如 `"user"`、`"project"` 等分域）：

- **内置实现 `InMemoryMemoryStore`**：线程安全，支持传入初始字典或 `MemoryEntry` 序列，适合单进程快速启动与测试。
- **提示词渲染与 Prompt Cache 不变量**：`MemoryStore.render_for_prompt(max_chars=6000)` 会按 `namespace` 和 `key` 确定性排序并截断，**仅在会话初始化（或显式压缩/刷新）构建静态系统提示词时快照注入一次**；会话中途调用 `memory` 工具增删条目不会破坏当轮 KV Prompt Cache。
- **自定义数据库 `MemoryStore`**：继承 `MemoryStore` 并实现 `read`、`write`、`append`、`delete`、`list_entries`、`search` 6 个抽象方法（可选覆写 `render_for_prompt`）即可对接 PostgreSQL / Redis / 企业知识库。

---

## 3. 技能库（`SkillSource`）与回合内技能工具

### 3.1 `SkillDocument` 与单段 YAML Frontmatter 规范

技能是面向一类任务的标准化操作手册（SOP），由 `SKILL.md` 和可选附带目录（`references/`、`templates/`、`assets/`、`scripts/`）构成：

```markdown
---
name: k8s-crashloop-triage
description: Diagnose Kubernetes CrashLoopBackOff pods via events, previous logs, and probe checks
category: ops
tags: [kubernetes, troubleshooting]
version: 1.0.0
---

# CrashLoopBackOff 排查流程

1. 先检查 `kubectl describe pod` 中的 Last State 与 OOMKilled 退出码（137）。
2. 使用 `kubectl logs --previous` 获取崩溃前最后日志。
3. 核对 livenessProbe 初始延迟与内存 limits。
```

- 在内存 `SkillDocument` 对象中，`content` **仅存储正文（不含 Frontmatter）**，元数据存放在 `name`/`description`/`category`/`tags`/`version`/`frontmatter` 字段中；写入磁盘时由 `render_skill_markdown(doc)` 渲染为**唯一一段规范 YAML Frontmatter**，杜绝双重 Frontmatter 污染。

### 3.2 内置 `SkillSource` 实现与安全边界

| 实现类 | 特点与安全防护 |
| :--- | :--- |
| `InMemorySkillSource(skills=None)` | 线程安全内存技能库，支持 `list_skills` / `get_skill` / `get_skill_file` / `save_skill` / `delete_skill` |
| `DirectorySkillSource(directories, *, writable_dir=None, max_depth=6)` | 仅扫描调用方显式传入的目录列表（按先声明优先覆盖，`writable_dir` 优先级最高）；自动跳过 `.git`/`node_modules`/`.venv`/`__pycache__` 等目录；未配置 `writable_dir` 时写/删操作抛出 `PermissionError` |

**`DirectorySkillSource` 符号链接与原子写防线**：
- **读取防护**：遍历目录与支持文件全程使用 `entry.is_symlink()`、`follow_symlinks=False`、路径段符号链接检查及 `os.path.realpath` 越界 containment 校验，任何指向根目录外的符号链接 `SKILL.md`、目录或支持文件均被静默拒绝。
- **写入防护**：`save_skill()` 写入前逐级检验 `skill_dir`、`SKILL.md` 与所有支持文件路径不包含符号链接组件且未逃逸 `writable_dir`，并通过同目录临时文件 + `os.replace()` 原子落盘，防止部分写入损坏或符号链接覆写攻击。

### 3.3 回合内渐进式披露工具（`skills` 工具集）

- `skills_list(category=...)`：仅返回轻量目录索引（`name`、`description`、`category`、`tags`），降低上下文占用。
- `skill_view(name, file_path=...)`：加载完整技能正文或指定支持文件。**硬架构不变量：`skill_view` 严禁暴露 `offset`/`limit` 分页截断参数**，确保智能体完整阅读操作指令而不会遗漏关键安全步骤。
- `skill_manage(action, ...)`：支持智能体在对话中主动 `create`、`edit`、`patch`（使用模糊匹配引擎 `fuzzy_find_and_replace`）、`write_file`、`remove_file`、`delete`。

---

## 4. 会话后自动技能蒸馏（`SkillCurator`）

`SkillCurator` 是纯依赖注入的会话后知识沉淀引擎，自动从复杂且成功的会话轨迹中提炼**类级别（Class-Level）**的可复用流程技能，过滤一次性日志、日期、工单号与机密信息。

### 4.1 端到端执行流

```mermaid
sequenceDiagram
    participant Caller as "宿主 / AIAgent (close / aclose / reset_session / curate_skills)"
    participant Curator as "SkillCurator"
    participant Redactor as "SecretRedactor"
    participant Aux as "AuxiliaryClient (task='curator')"
    participant Scanner as "scan_for_threats (fail-closed)"
    participant Review as "CuratorReviewHandler"
    participant Store as "SkillSource"

    Caller->>Curator: "curate(messages, apply=..., force=...) / acurate(...)"
    Curator->>Curator: "should_curate() 门控 (enabled / DEFAULT_MIN_MESSAGES=4 / min_tool_calls / 去重指纹)"
    alt "未满足门控条件"
        Curator-->>Caller: "CurationResult(status='skipped', skipped_reason=...)"
    else "满足门控条件"
        Curator->>Store: "list_skills() 获取现有技能目录避免重复创建"
        Curator->>Redactor: "format_trajectory() 压缩轨迹并先行脱敏全部密钥"
        Redactor-->>Curator: "脱敏后轨迹 (<= 60,000 chars)"
        Curator->>Aux: "complete_text('curator', ...) (仅触发 pre/post_auxiliary_call)"
        Aux-->>Curator: "JSON actions (受 max_skills_per_session 限额截断)"
        Curator->>Scanner: "逐条校验 slug 与 scan_for_threats(blob, scope='context')"
        alt "命中提示词注入或恶意内容"
            Scanner-->>Curator: "拒绝该提案并记入 rejected"
        end
        alt "auto_apply=False (或 apply=False)"
            Curator-->>Caller: "CurationResult(status='draft', proposals=..., rejected=...)"
        else "auto_apply=True (或 apply=True)"
            Curator->>Review: "review(proposal) (同步或异步; 异常时 fail-closed 拒绝)"
            alt "审核通过"
                Curator->>Store: "create (单段 Frontmatter) / patch (模糊匹配) / update"
                Curator-->>Caller: "CurationResult(status='applied', applied=..., rejected=...)"
            else "审核拒绝"
                Curator-->>Caller: "记入 rejected，不修改 SkillSource"
            end
        end
    end
```

### 4.2 关键设计与安全不变量

1. **严格门控与幂等防重**：
   - 自动触发时（`force=False`），必须同时满足 `SkillCuratorConfig.enabled=True`、存在 `SkillSource`、非系统消息数 `>= 4`（`DEFAULT_MIN_MESSAGES`）、助手工具调用总数 `>= config.min_tool_calls`。
   - `AIAgent` 仅对根智能体（`_spawn_depth == 0`）在 `reset_session()`、`close()`（关闭客户端前）、`aclose()` 时自动触发 `auto_on_session_end`，并使用会话消息指纹原子去重：显式调用过 `curate_skills()` 后再 `close()`，或连续多次 `close()`，**绝不重复蒸馏**。
   - 会话结束自动蒸馏中的任何异常均被安全捕获并记录日志，**绝不阻塞**会话重置或资源回收。
2. **脱敏前置**：轨迹在发往辅助模型之前强制经 `SecretRedactor` 脱敏，模型返回的提案描述、正文、补丁与理由也会二次脱敏。
3. **Hook 隔离**：蒸馏调用严格走 `AuxiliaryClient.complete_text("curator", ...)`，仅触发 `pre_auxiliary_call` / `post_auxiliary_call`，**绝不触发**主对话回合的 `pre_llm_call` / `post_llm_call`。
4. **Fail-Closed 威胁扫描与人工审核**：每条提案均经 `hermes_core.approval.detection.scan_for_threats` 扫描（扫描器本身异常亦 fail-closed 拒绝）；当存在 `CuratorReviewHandler` 时，支持同步/异步返回值，处理器抛出异常同样 fail-closed 拒绝。
5. **去重与增量修补**：蒸馏前自动注入现有技能目录提示词，引导模型优先输出 `patch`（使用 `fuzzy_find_and_replace` 精准修补正文或 Frontmatter）或 `update`，避免技能库膨胀。

### 4.3 实战示例 A：本地办公端（自动落盘 + 审核回调）

```python
from pathlib import Path
from hermes_core import (
    AIAgent,
    AgentConfig,
    CurationResult,
    DirectorySkillSource,
    ProviderConfig,
    SkillCurationProposal,
    SkillCuratorConfig,
)


class LocalReviewGate:
    """实现 CuratorReviewHandler 协议，可弹窗确认或按规则自动放行。"""

    def review(self, proposal: SkillCurationProposal) -> bool:
        print(f"[技能提案] action={proposal.action} name={proposal.name} rationale={proposal.rationale}")
        return proposal.action in ("create", "patch", "update")


skills_dir = Path("./local_skills")
skill_source = DirectorySkillSource([skills_dir], writable_dir=skills_dir)

agent = AIAgent(
    AgentConfig(
        provider=ProviderConfig(model="gpt-4o", api_key="sk-local"),
        auxiliary_providers={
            "curator": ProviderConfig(model="gpt-4o-mini", api_key="sk-local"),
        },
        skill_curator=SkillCuratorConfig(
            enabled=True,
            auto_on_session_end=True,
            auto_apply=True,
            min_tool_calls=3,
            max_skills_per_session=2,
        ),
    ),
    skill_source=skill_source,
    curator_review_handler=LocalReviewGate(),
)

# 也可手动触发（force=True 跳过消息/工具数阈值；close() 时因指纹一致不会重复蒸馏）
result: CurationResult = agent.curate_skills(force=True)
print(result.status, result.applied, result.rejected)
agent.close()
```

### 4.4 实战示例 B：云端多租户（Draft 草稿模式 + 异步审核工作流）

在云端多租户平台中，推荐设置 `auto_apply=False` 让 `acurate_skills()` 仅生成安全扫描通过的 `SkillCurationProposal` 草稿，推入工单/PR 审核系统后再决定是否落库：

```python
import asyncio
from hermes_core import (
    AIAgent,
    AgentConfig,
    InMemorySkillSource,
    ProviderConfig,
    SkillCuratorConfig,
    SkillDocument,
)


async def distill_draft_proposals(agent: AIAgent) -> None:
    # 仅生成草案，不直接写入 SkillSource
    result = await agent.acurate_skills(apply=False, force=True)
    if result.status == "draft":
        for proposal in result.proposals:
            print(f"待运营审批技能: {proposal.name} ({proposal.action}) - {proposal.description}")
            # 业务侧人工审批通过后，再写入租户/团队专属技能库或 Git 仓库


async def main() -> None:
    skill_source = InMemorySkillSource([
        SkillDocument(
            name="postgres-index-audit",
            description="Analyze slow Postgres queries with EXPLAIN ANALYZE",
            content="Always verify index selectivity before adding composite indexes.",
        )
    ])
    agent = AIAgent(
        AgentConfig(
            provider=ProviderConfig(model="gpt-4o", api_key="sk-cloud"),
            skill_curator=SkillCuratorConfig(
                enabled=True,
                auto_on_session_end=False,
                auto_apply=False,
            ),
        ),
        skill_source=skill_source,
    )
    await distill_draft_proposals(agent)
    await agent.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 延伸阅读

- [配置参考与运行时热更新](./configuration.md)
- [工具系统、MCP 与生命周期钩子](./tools-and-mcp.md)
- [安全模型与审批闸门](./security-and-approval.md)
- [企业 Harness 实战蓝图](./enterprise-harness-guide.md)
- [完整 API 参考](./api-reference.md)
