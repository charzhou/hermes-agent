# 会话持久化、长期记忆与技能蒸馏

[文档索引](./index.md) · [单机多进程](./local-sqlite-workers.md) · [配置与热更新](./configuration.md) · [工具与 MCP](./tools-and-mcp.md) · [宿主集成](./enterprise-harness-guide.md)

**先确定哪类数据需要在重启后保留。** 根 `AIAgent` 默认使用三份独立的内存存储。给会话接上 SQLite 后，长期记忆与技能仍需要单独选择存储。宿主负责租户身份、跨进程排队、备份和数据保留策略。

| 注入参数 | 默认实现 | 持久化选择 | 生命周期 |
| --- | --- | --- | --- |
| `session_store` | `InMemorySessionStore` | `SQLiteSessionStore` 或自定义 `SessionStore` | 按会话读取消息、系统提示词、元数据与用量 |
| `memory_store` | `InMemoryMemoryStore` | 自定义 `MemoryStore` | 在使用同一存储的会话间复用偏好和项目事实 |
| `skill_source` | `InMemorySkillSource` | `DirectorySkillSource` 或自定义 `SkillSource` | 按名称加载技能手册和支持文件，写入取决于后端能力 |

## 1. 保存并恢复会话

### 1.1 离线验证租户、历史与用量

下例使用临时 SQLite 文件和本地模型替身。创建两个同名会话，再关闭连接、重新打开文件，检查历史、系统提示词和累计用量。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from hermes_core import (
    AIAgent, AgentConfig, LLMClient, LLMResponse, ProviderConfig,
    SQLiteSessionStore, ScopedSessionStore, ToolRegistry, UsageInfo,
)


class Fixture(LLMClient):
    model = "fixture"
    api_mode = "chat_completions"
    provider_name = "offline"

    def complete(self, messages, **options):
        return LLMResponse(
            content="收到",
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )


config = AgentConfig(provider=ProviderConfig(model="fixture"), session_id="chat-001")
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "sessions.db"
    with SQLiteSessionStore(path) as db:
        first = ScopedSessionStore(db, "alpha")
        second = ScopedSessionStore(db, "beta")
        second.create_session("chat-001")
        with AIAgent(config, llm_client=Fixture(), session_store=first, tool_registry=ToolRegistry()) as agent:
            result = agent.run_conversation("检查工单 ticket42", system_message="使用中文回复")
            assert result.completed and not result.metadata.get("persistence_errors")
        assert len(first.search_messages("ticket42")) == 1
        assert not second.search_messages("ticket42")
        assert not second.get_session("chat-001").messages

    with SQLiteSessionStore(path) as db:
        scoped = ScopedSessionStore(db, "alpha")
        with AIAgent(config, llm_client=Fixture(), session_store=scoped, tool_registry=ToolRegistry()) as agent:
            assert agent.history[-1]["content"] == "收到"
            assert "使用中文回复" in agent.system_prompt
            assert agent.session_usage["total_tokens"] == 12
```

`AIAgent` 构造时读取给定的 `session_id`，若没有该会话则创建。省略会话 ID 时会生成新值。`reset_session(existing_id)` 可以恢复同一存储中的另一会话。新实例仍需宿主注入当前模型路由、凭据、工具和审批策略。自动恢复的范围不包括后台进程、审批授权、临时工作目录、待办清单和中断令牌。

宿主传入的存储由宿主关闭。`ScopedSessionStore.close()` 不关闭底层连接。结束服务前，等所有使用者退出后再关闭共享存储。

### 1.2 数据结构和接口

[数据模型及抽象接口](../hermes_core/runtime/protocols.py) 可从 `hermes_core.persistence` 导入。

| 类型 | 字段和用途 |
| --- | --- |
| `SessionRecord` | `session_id`、`tenant_id`、`parent_session_id`、`model`、`title`、`messages`、`system_prompt`、`created_at`、`updated_at`、`metadata`、`message_revision`、`tool_call_count` 及输入、输出、缓存、推理和总用量 |
| `MessageRecord` | `role`、`content`、`tool_call_id`、`tool_calls`、`tool_name`、`reasoning`、`reasoning_details`、`finish_reason`、`token_count`、`timestamp`、`metadata`、`id` |
| `SearchHit` | `session_id`、`message_index`、`role`、`snippet`、`score`、`timestamp`、`session_title` 和 `metadata` |

`MessageRecord.to_api_message()` 用于模型消息格式。持久化记录可调用 `normalize_message_dict`，它会复制嵌套内容，保留时间戳、令牌数、元数据等存储字段。直接传入消息字典可保留各协议的扩展键。SQLite 将额外字段存入 `extra_json`，包括 `anthropic_content_blocks`、`google_content_parts`、`codex_reasoning_items`、`codex_message_items`。能否在下一次请求中复用原生块还取决于适配器和生效路由，参见[模型协议](./providers.md)。

`SessionStore` 有 8 个抽象方法，支持 `create`、`get` 和 `save` 简写。以下是宿主接入时最常用的调用。

| 方法 | 语义 |
| --- | --- |
| `create_session(session_id=None, ...)` | 创建记录。内置实现重复创建同一会话会保留已有消息，传入的部分元数据可能更新 |
| `get_session(session_id)` | 返回完整快照，缺失时返回 `None` |
| `save_session(record)` | 整体保存记录与消息。可能覆盖快照之后发生的独立用量和提示词变动，常规记账应使用增量接口 |
| `append_message(session_id, message)` | 追加一条消息，内置实现会递增消息版本 |
| `update_messages(session_id, messages)` | 整体替换消息，适用于压缩或修复。内置实现支持 `expected_revision` |
| `list_sessions(limit=50, offset=0, parent_session_id=None)` | 按最近更新时间降序列出会话，可筛选子会话 |
| `delete_session(session_id)` | 删除记录及其下属消息，返回是否存在。不会自动删除独立的子会话记录 |
| `search_messages(query, limit=20, session_id=None, roles=None)` | 通过关键词检索，可按会话和角色过滤 |

`close()`、`add_usage(session_id, usage)` 和 `update_prompt(session_id, system_prompt, system_message=...)` 提供基类实现。内置存储分别更新用量和提示词，不会为每次记账重写历史。`metadata["_hermes_system_message"]` 是 SDK 保留的会话级指令，冷恢复后压缩重建提示词时会再次使用。宿主不要占用该键。

### 1.3 用量、版本与失败处理

每次主回合取得模型响应后，SDK 累计本轮和当前实例的用量，并尝试将非零增量写入存储。后续工具失败、模型报错或中断时，此前已写入的用量仍保留。服务端未返回的用量无法由此机制还原。`agent.session_usage` 是当前实例持有的累计值，其他进程的写入不会自动推送给已有实例。

| 请求用量字段 | `SessionRecord` 字段 |
| --- | --- |
| `prompt_tokens`、`completion_tokens` | `input_tokens`、`output_tokens` |
| `cached_tokens`、`cache_creation_tokens` | `cache_read_tokens`、`cache_write_tokens` |
| `reasoning_tokens` | `reasoning_tokens` |
| `total_tokens` | `total_tokens`，缺失或零值时按本次输入与输出之和补足 |

子任务各自使用独立会话，辅助调用另有 `post_auxiliary_call` 事件。宿主做成本核算时应定义统计范围与请求去重规则，避免把本轮结果、累计值及同一调用的多份事件相加。`add_usage` 接收增量，重复提交会再次累加。

`message_revision` 只跟踪消息版本。内置存储在追加或替换历史时递增，更新提示词及用量不会改变它。`update_messages(..., expected_revision=n)` 在同一写入操作内检查版本，冲突抛出 `RuntimeError`。不传期望版本会直接替换。`save_session` 在记录携带版本时同样检查，但版本无法检测单独的元数据与计数更新。

```python
from hermes_core import InMemorySessionStore, MessageRecord

store = InMemorySessionStore()
before = store.create_session("review")
store.append_message("review", MessageRecord("user", "新消息", timestamp=123))
try:
    store.update_messages("review", before.messages, expected_revision=before.message_revision)
except RuntimeError as exc:
    assert "revision" in str(exc)
else:
    raise AssertionError("过期快照应被拒绝")
current = store.get_session("review")
assert current.messages[0]["timestamp"] == 123
store.close()
```

**分别判断模型完成与存储成功。** 对象返回时检查 `TurnResult.completed`、`failed`、`interrupted` 以及 `metadata`。流式调用检查 `TURN_END.data` 并等待流正常结束。写入失败可能与 `completed=True` 同时出现，错误字段含 `persisted=False`、`persistence_errors` 和可能为空的 `message_revision`。成功时这些错误字段可缺省。初始化异常或流未正常结束时，应按结果未确认处理。

1. 在继续请求前暂停该会话，读取最新记录，核对 `persistence_errors` 指出的操作及异常类型。
2. 若只有消息写入失败，并已确认本轮结果包含完整历史，使用非系统消息和非空期望版本做条件补写。发生冲突时先核对其他写者的提交。
3. 若涉及 `add_usage` 或 `update_prompt`，分别核对计数和提示词。模型返回的整轮用量不能直接作为未记账增量。
4. 恢复实例前先确认外部工具副作用和写入状态。重放整轮可能重复发送请求、修改文件或再次计费。

`agent.compress_now()` 用于当前会话。传入 `messages=...` 时使用独立的压缩引擎处理外部消息，不替换活动会话。异步压缩回写还会检查会话、回合和消息版本，避免取消后的旧结果覆盖新会话。

## 2. SQLite、租户视图与自定义存储

### 2.1 连接和调度

[SQLiteSessionStore](../hermes_core/persistence/sqlite_store.py) 由宿主传入路径。文件库开启 WAL、`synchronous=NORMAL` 和外键检查。实例内使用 `RLock` 保护连接，追加消息、历史替换和迁移等多步操作采用 `BEGIN IMMEDIATE`，用量通过单条 `UPDATE` 累加。`busy_timeout_ms` 默认 5000，单位为毫秒，只控制数据库锁等待。

异步服务若观察到 SQLite 写锁导致其他会话的事件交付暂停，可以配置[存储线程池](./configuration.md#execution-pools)。一个 Worker 内的多个 Agent 可共用配置。可选的批量调度降低线程切换开销，每条写入仍独立提交。回合取消时会等在途写入结束，强制取消若发生在提交和内存更新之间，会尝试按当前消息版本重新读取历史。恢复不代替跨进程互斥，也不会回滚工具副作用。

- 同进程可共享一个实例。同一台机器上的多个进程各自打开本地文件连接，避免传递已打开的连接。`":memory:"` 适合单连接测试。
- **宿主按 `(tenant_id, session_id)` 排队整个回合，取得执行权后再创建或恢复 Agent。** 即使两个请求没有时间重叠，复用旧实例也可能漏掉其他进程已经提交的历史。
- 调度器还应协调相同工作区、共享技能目录与长期记忆的写入。在途工具、后台写任务和自动蒸馏退出后再释放资源。领取任务的数据库事务应短暂，模型调用与审批放在事务外。参见[单机多进程共享本地 SQLite](./local-sqlite-workers.md)。
- 多机部署由宿主选择共享数据库和调度服务，并为数据访问、迁移、连接池与冲突处理提供相应实现。

### 2.2 迁移与搜索

新库的 `sessions` 表以 `(tenant_id, session_id)` 为主键。`messages` 通过复合外键关联，同一会话按 `msg_index`、`id` 排序。升级已有库前先备份，打开时按需添加 `tenant_id`、`extra_json`、`total_tokens` 和 `message_revision`。首次添加总量列时，以历史输入加输出初始化。旧版单列主键仍保留原有唯一性，不同租户重用相同 ID 可能触发 `PermissionError`。需要复合主键语义时，宿主应安排迁移并核对数据。

`fts5_enabled` 表示当前连接是否启用了 FTS5。启用后，`messages_fts` 使用 `porter unicode61`，通过消息表触发器维护。检索会清理查询表达式并对结果排序。FTS5 不可用、没有命中或遇到可处理的查询错误时，后端尝试参数化 `LIKE`。两种路径的匹配与排序不同，实际检索效果应以业务语言和样本验证。

### 2.3 租户视图

由宿主从已认证身份派生非空 `tenant_id`，构造 `ScopedSessionStore(inner, tenant_id)` 并注入对应 Agent。包装器约束通过该视图访问的记录，持有底层存储的代码仍可直接调用底层接口。

- 内置 SQLite 和内存后端原生接收 `tenant_id`。使用复合键时，同一会话 ID 可以在不同租户分别存在。
- 未声明原生租户支持的后端使用 `f"{len(tenant_id)}:{tenant_id}:{session_id}"` 命名空间，同时处理父会话 ID。列表按页读取，过滤后才应用目标偏移。通用搜索从至少 100 条候选开始扩大范围。后端若强制截断候选，仍可能漏查。
- 该视图只覆盖会话记录。对不同租户分别分配记忆、技能、工作区、工具、终端和审批上下文。

**同一租户内还要划分成员权限。** 内置 [`session_search`](../hermes_core/tools/builtin/session_search.py) 能浏览会话、按 ID 读取消息、搜索并展开命中。若多位成员共用租户，宿主应在存储视图的 `list_sessions`、`get_session` 和 `search_messages` 等入口统一执行授权，连同标题、摘要、父会话和委派任务一起检查。无法确定当前成员时，先从允许的工具中移除会话检索。参见[官方 main 关于群聊召回的改动](./main-tracking.md#delta)。

以下离线示例验证默认租户边界。只改变当前会话 ID，仍然能在同一租户中找到另一条会话。

```python
from hermes_core import ScopedSessionStore, SQLiteSessionStore
from hermes_core.tools.builtin.session_search import session_search_tool

with SQLiteSessionStore(":memory:") as db:
    team = ScopedSessionStore(db, "team")
    other = ScopedSessionStore(db, "other")
    team.create_session("alice")
    team.append_message("alice", {"role": "user", "content": "quarterly report-42"})
    for options in ({}, {"query": "quarterly"}, {"session_id": "alice"}):
        assert "report-42" in session_search_tool(store=team, current_session_id="bob", **options)
        assert "report-42" not in session_search_tool(store=other, current_session_id="bob", **options)
```

### 2.4 接入其他数据库

继承 `SessionStore` 并实现上述 8 个抽象方法。基类的用量和提示词更新通过读取与保存快照完成。多写者环境应提供原子增量与独立更新。若声明 `_supports_tenant_scoping=True`，需要让租户视图调用的各存储方法支持 `tenant_id` 关键字。仅当实现支持条件替换时，才在 `SessionRecord` 返回非空 `message_revision`。

下面的验收函数适用于实现了上述增强接口的后端。它会创建两条测试记录并删除，请使用空的测试数据库。

```python
from hermes_core import ScopedSessionStore, SQLiteSessionStore


def verify_backend(store):
    left = ScopedSessionStore(store, "left")
    right = ScopedSessionStore(store, "right")
    left.create_session("case")
    right.create_session("case")
    left.append_message("case", {"role": "user", "content": "sample", "timestamp": 123})
    version = left.get_session("case").message_revision
    left.add_usage("case", {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 5})
    left.update_prompt("case", "instructions", system_message="session rule")
    snapshot = left.get_session("case")
    assert snapshot.message_revision == version
    assert snapshot.total_tokens == 5
    assert snapshot.messages[0]["timestamp"] == 123
    assert not right.search_messages("sample")
    assert left.delete_session("case") and right.get_session("case") is not None
    assert right.delete_session("case")


with SQLiteSessionStore(":memory:") as db:
    verify_backend(db)
```

## 3. 长期记忆

`MemoryStore` 以 `(namespace, key)` 标识记录，默认命名空间为 `memory`。`InMemoryMemoryStore` 可用字典或 `MemoryEntry` 序列初始化。自定义后端实现 `read`、`write`、`append`、`delete`、`list_entries` 和 `search`。跨用户共享服务时，应在接口外绑定经过授权的用户或团队范围。

`render_for_prompt(max_chars=6000)` 按命名空间和键名排序渲染。会话提示词在首次构建时读取快照。中途修改可通过记忆工具读取，已有系统提示词保持稳定，直到实际压缩重建、重置到新会话，或宿主显式调用 `reconfigure(refresh_prompt=True)` 后重新构建。

```python
from hermes_core import InMemoryMemoryStore

memory = InMemoryMemoryStore({"language": "中文"})
memory.write("format", "周报", namespace="project")
memory.append("format", "附风险清单", namespace="project")
assert memory.read("format", namespace="project").content == "周报\n附风险清单"
assert "中文" in memory.render_for_prompt()
```

## 4. 技能库与目录文件

### 4.1 数据布局

`SkillDocument.content` 存正文，`name`、`description`、`category`、`tags`、`version` 和 `frontmatter` 保存元数据。`render_skill_markdown` 将这些字段渲染为带 YAML 头的 `SKILL.md`。创建 `SkillDocument` 时只传正文，避免重复插入 YAML 头。通过 `skill_manage` 创建或整篇编辑时则传完整 Markdown，头部需含 `name` 和 `description`。

```markdown
---
name: weekly-report
description: 按团队模板整理本周进展、风险和负责人
category: office
tags: [report, weekly]
version: 1.0.0
---

# 周报整理

1. 按项目合并进展，并标记已完成与待确认事项。
2. 为每项风险列出负责人和下一次检查时间。
```

### 4.2 读取、更新和删除

`InMemorySkillSource` 适合测试与内存型目录。`DirectorySkillSource(directories, writable_dir=None, max_depth=6)` 扫描显式提供的目录。可写目录优先，随后按声明顺序查找同名技能。未指定可写目录时，保存与删除会引发 `PermissionError`。

- `skills_list` 返回轻量目录，`skill_view` 返回完整手册或指定支持文件。手册不提供 `offset` 和 `limit` 分页。
- `skill_manage` 支持 `create`、`edit`、`patch`、`write_file`、`remove_file` 和 `delete`。工具创建时名称最多 64 个字符，正文输入上限 100,000 字符。支持文件路径位于 `references/`、`templates/`、`scripts/` 或 `assets/`，`write_file` 单次输入上限 1 MiB。
- 目录后端避免跟随符号链接，跳过常见版本库、依赖和缓存目录。`files` 提供文本附件。无法按 UTF-8 解码或含空字节的内容不作为文本附件载入。正文编辑时，未改动的附件保持原有字节、权限和时间，省略附件不会删除磁盘文件。
- 显式删除单个可写附件使用 `skill_manage(action="remove_file", ...)` 或目录后端的 `remove_skill_file`。保存时拒绝新增技能目录与分类目录冲突。旧布局中的父技能若含嵌套技能，删除父技能时保留下层目录。
- 单个目标文件通过同目录临时文件和 `os.replace` 更新，多文件操作不提供整批事务。批量工具请求失败时检查返回的 `applied`，重试前核对实际目录。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from hermes_core import DirectorySkillSource, SkillDocument

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = DirectorySkillSource([root], writable_dir=root)
    source.save_skill(SkillDocument(
        name="weekly-report",
        description="生成周报",
        content="汇总风险与负责人。",
        category="office",
        files={"templates/report.md": "本周进展"},
    ))
    doc = source.get_skill("weekly-report")
    doc.content = "整理进展、风险与负责人。"
    source.save_skill(doc)
    assert source.get_skill_file(doc.name, "templates/report.md") == "本周进展"
    assert source.remove_skill_file(doc.name, "templates/report.md")
    assert source.get_skill_file(doc.name, "templates/report.md") is None
```

## 5. 会话后技能蒸馏

### 5.1 自动触发与显式调用

[SkillCurator](../hermes_core/agent/curator.py) 从对话轨迹中提议创建或更新可复用的技能。**自动蒸馏默认关闭，开启后默认允许应用提案。** 需要人工审批的宿主可先设置 `auto_apply=False` 并显式取得草稿。

| `SkillCuratorConfig` 字段 | 默认值 | 用途 |
| --- | --- | --- |
| `enabled` | `False` | 控制普通资格判断和自动蒸馏 |
| `auto_on_session_end` | `True` | 根 Agent 在重置或空闲关闭时尝试自动蒸馏 |
| `auto_apply` | `True` | 允许已通过校验及可选审核的提案写入技能库 |
| `min_tool_calls` | `3` | 普通流程所需的助手工具调用数，另需至少 4 条非系统消息 |
| `max_skills_per_session` | `3` | 每次解析保留的有效提案上限 |

`agent.curate_skills` 和 `await agent.acurate_skills` 默认 `force=True`，会跳过 `enabled`、消息数和工具数门槛，但仍需技能库和非空轨迹。底层 `SkillCurator.curate` / `acurate` 默认 `force=False`。`apply` 显式值优先于 `auto_apply`。

`reset_session()`、空闲时的 `close()` 或 `aclose()` 只对符合条件的根会话尝试自动蒸馏，已触发中断时跳过。自动处理使用进程内的角色、内容长度和调用数指纹减少重复执行。显式调用返回非错误结果后会更新指纹。指纹不跨 Worker 持久化，也不适合充当发布幂等键。关闭在途回合以取消为主，需要可靠取得草稿时，在关闭前显式调用并保存结果。

### 5.2 审核与返回状态

```mermaid
flowchart TD
    A["检查技能库、会话轨迹和触发条件"] --> B["生成目录摘要并整理会话内容"]
    B --> C["辅助模型执行 curator 任务"]
    C --> D["解析 actions 并逐项校验与扫描"]
    D -->|仅草稿| E["返回 draft"]
    D -->|允许写入| F["调用可选的审核处理器"]
    F -->|批准或未配置处理器| G["逐项创建、更新或打补丁"]
    F -->|拒绝或异常| H["记录 rejected"]
    G --> I["返回应用结果"]
```

1. 路由按 `curator`、`skill_curator`、`default` 和主模型依次解析。调用触发 `pre_auxiliary_call` 与 `post_auxiliary_call`。宿主可通过后者记录辅助模型、耗时和用量。
2. 轨迹忽略系统消息。单条工具结果保留至约 1,200 字符，普通文本约 3,000 字符，工具参数约 400 字符，整体默认限额 60,000 字符。轨迹按配置脱敏。技能目录摘要会另行发送，宿主应检查该目录和模型路由的数据访问权限。
3. 提案支持 `create`、`patch` 和 `update`。按名称、必填内容和风险扫描过滤，扫描异常会拒绝相应提案。写入阶段可传 `curator_review_handler`，接受可调用对象或 `review(proposal)`，支持同步或异步结果。未配置处理器时跳过人工复核。处理器异常时拒绝该提案。
4. `CurationResult.status` 可取 `draft`、`applied`、`skipped`、`error`。`draft` 保留候选且不写入，`applied` 表示至少一项成功。检查 `proposals`、`applied`、`rejected`、`skipped_reason` 和 `error` 了解部分失败。自动蒸馏可能增加结束会话的等待时间。

### 5.3 离线验证草稿和审核

以下示例使用确定性模型生成固定提案，先生成草稿，再独立调用一次带审核的写入流程。实际发布时若要求审核内容与落库内容逐字一致，应保存已审核的草稿，再由宿主发布同一份数据。第二次模型调用可能生成不同提案。

```python
import asyncio
import json
from hermes_core import (
    AIAgent, AgentConfig, InMemorySkillSource, LLMClient, LLMResponse,
    ProviderConfig, SkillCuratorConfig, ToolRegistry,
)


class DraftClient(LLMClient):
    provider_name = "offline"
    api_mode = "chat_completions"
    model = "fixture"

    def complete(self, messages, **options):
        if options.get("stream", True):
            return LLMResponse(content="已整理报告。")
        proposal = {
            "action": "create",
            "name": "report-review",
            "description": "复核周报",
            "content": "逐项核对进度与负责人。",
        }
        return LLMResponse(content=json.dumps({"actions": [proposal]}, ensure_ascii=False))


async def main():
    source = InMemorySkillSource()
    config = AgentConfig(
        provider=ProviderConfig(model="fixture"),
        skill_curator=SkillCuratorConfig(enabled=True, auto_on_session_end=False, auto_apply=False),
    )

    def review(proposal):
        return proposal.action == "create" and proposal.name == "report-review"

    async with AIAgent(
        config, llm_client=DraftClient(), skill_source=source,
        curator_review_handler=review, tool_registry=ToolRegistry(),
    ) as agent:
        turn = await agent.arun_conversation("整理周报")
        assert turn.completed
        draft = await agent.acurate_skills(apply=False, force=True)
        assert draft.status == "draft" and not source.list_skills()
        result = await agent.acurate_skills(apply=True, force=True)
        assert result.status == "applied" and result.applied == ("report-review",)


asyncio.run(main())
```

[本地办公示例](../examples/local_office_harness.py) 演示自动应用、可写目录和审核回调。相关测试见[存储一致性](../tests/test_store_consistency.py)、[会话恢复](../tests/test_lifecycle_regressions.py)、[回合记账](../tests/test_turn_consistency.py)及[附件变更](../tests/test_tool_regressions.py)。
