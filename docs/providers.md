# 模型协议层与企业网关集成（Providers）

> 导航：[文档首页](./index.md) · [配置与热更新](./configuration.md) · [企业级 Harness 实战指南](./enterprise-harness-guide.md) · [API 参考](./api-reference.md)

`hermes_core.providers` 为企业 AI Agent 提供统一、强隔离、零隐式环境变量读取的 LLM 协议层。无论底层调用的是 OpenAI、Anthropic、Google Gemini 还是企业统一 LLM 网关，`AIAgent` 始终只面向单一抽象契约 `LLMClient` -> `LLMResponse`。

---

## 1. 四大标准协议对比矩阵

`hermes-core` 采用 **零 extras 一体化打包**（`openai`、`anthropic`、`google-genai` 均内置于核心依赖中，开箱即用），同时所有底层 SDK 均保持 **懒加载（lazy import）**，确保 `import hermes_core` 启动极速且无任何导入期副作用。

| 维度 | `ApiMode.CHAT_COMPLETIONS` | `ApiMode.RESPONSES` | `ApiMode.ANTHROPIC` | `ApiMode.GOOGLE_GENAI` |
| :--- | :--- | :--- | :--- | :--- |
| **适配类** | `OpenAIClient` | `OpenAIClient` | `AnthropicClient` | `GoogleGenAIClient` |
| **底层 SDK** | `openai`（懒加载） | `openai`（懒加载） | `anthropic`（懒加载） | `google-genai`（懒加载） |
| **典型场景** | OpenAI Chat / 企业兼容网关 / vLLM / Azure OpenAI 网关 | OpenAI GPT-5 / o 系列无状态 Responses API | Claude 3.5 / 3.7 / 4 / 4.5 / 4.6 / 4.7+ | Gemini 2.0 / 2.5 / 3.x（原生协议与网关） |
| **默认端点** | `https://api.openai.com/v1` | `https://api.openai.com/v1` | `https://api.anthropic.com` | `https://generativelanguage.googleapis.com` |
| **流式接口** | `chat.completions.create(stream=True)` + `stream_options` 自降级 | `responses.create(stream=True)` + `_ResponsesStreamAssembler` | `messages.create(stream=True)` + `_UsageNormalizingStream` | `models.generate_content_stream(...)` |
| **Prompt Caching** | 自动前缀 + `prompt_cache_key`（<=64 字符） | 顶层 `prompt_cache_key`（<=64 字符） | 写时复制 4 断点 `cache_control`（5m / 1h TTL） | 显式/隐式缓存统计 `cached_content_token_count` |
| **推理与思维链回放** | `reasoning_effort`；第一方自动剥离 `reasoning_content` | `store=False` + `codex_reasoning_items` 加密回放（按 issuer/model 校验） | 自适应 / 手动 `thinking` + `anthropic_content_blocks` 签名回放 | `ThinkingConfig` + `google_content_parts`（含 base64 `thought_signature`） |
| **`tool_choice` 支持** | `auto` / `required` / `none` / 指定函数 | `auto` / `required` / `none` / 指定函数 | 映射为 `auto` / `any` / `none` / `{"type": "tool", "name": ...}` | 映射为 `FunctionCallingConfig(mode="AUTO" \| "ANY" \| "NONE")` |
| **Usage 归一化** | `UsageInfo.from_openai` | `UsageInfo.from_responses` | `UsageInfo.from_anthropic`（`prompt_tokens` 已合并缓存读写） | `UsageInfo.from_google_genai`（含 `reasoning_tokens`） |

> **统一 Token 口径**：所有协议返回的 `UsageInfo.prompt_tokens` 均统一为 **总输入 Token 数（包含缓存读取与缓存创建 Token）**，消除 Anthropic（`input_tokens` 不含缓存）与 OpenAI/Google 的统计差异，方便上层直接做上下文预算与计费核算。

---

## 2. 企业 LLM 网关集成指南

企业生产环境通常不会让应用直连公网模型厂商，而是统一经由内部 AI Gateway（如 LiteLLM Enterprise、APISIX/Envoy AI Gateway、自研鉴权代理）完成租户认证、配额限流与审计。

```mermaid
flowchart LR
    Agent["AIAgent (每实例隔离)"] --> Factory["ClientFactory"]
    Factory --> OAI["OpenAIClient (Chat / Responses)"]
    Factory --> ANT["AnthropicClient (Messages)"]
    Factory --> GGL["GoogleGenAIClient (GenAI)"]
    OAI --> HTTP["httpx.Client (TLS/mTLS + 同源重定向防护 + Sentinel 剥离)"]
    ANT --> HTTP
    GGL --> HTTP
    HTTP --> GW["企业 LLM Gateway (统一鉴权/限流/审计)"]
    GW --> Up1["OpenAI / Azure"]
    GW --> Up2["Anthropic / Bedrock / Vertex"]
    GW --> Up3["Google Gemini"]
```

### 2.1 自定义网关路由、版本、请求头与 `extra_body`

通过 `ProviderConfig` 的显式字段即可完成所有企业网关定制，无需任何环境变量：

```python
from hermes_core import ApiMode, ProviderConfig, create_llm_client

# 1. OpenAI Responses API 经由企业网关（通过 extra_body 透传服务等级或租户路由字段）
openai_cfg = ProviderConfig(
    api_mode=ApiMode.RESPONSES,
    model="gpt-5",
    base_url="https://llm-gateway.corp.internal/openai/v1",
    api_key="gw-key-from-kms",
    default_headers={"X-Tenant-Id": "finops", "X-App-Id": "hermes-worker"},
    extra_body={"service_tier": "priority"},
    reasoning_effort="medium",
    request_timeout=120.0,
    stream_stale_timeout=180.0,
)

# 2. Anthropic Messages API 经由企业网关（末尾 /v1 会自动规范化，避免重复拼接 /v1/v1/messages）
anthropic_cfg = ProviderConfig(
    api_mode=ApiMode.ANTHROPIC,
    model="claude-sonnet-4-6",
    base_url="https://llm-gateway.corp.internal/anthropic",
    api_key="gw-anth-key",
    default_headers={"X-Tenant-Id": "finops"},
    reasoning_effort="high",
)

# 3. Google GenAI SDK 经由企业网关（支持显式 api_version）
google_cfg = ProviderConfig(
    api_mode=ApiMode.GOOGLE_GENAI,
    model="gemini-2.5-pro",
    base_url="https://llm-gateway.corp.internal/gemini",
    api_version="v1beta",
    api_key="gw-gemini-key",
    default_headers={"X-Tenant-Id": "finops"},
    reasoning_effort="medium",
)

client = create_llm_client(google_cfg)
```

### 2.2 纯自定义 Header 网关鉴权（`api_key=None`）与零环境变量泄漏机制

许多企业网关仅接受内部 JWT / OIDC Token（如 `Authorization: Bearer <corp-jwt>` 或 `X-Gateway-Token: <token>`），不接受上游模型商格式的 `api_key`。如果直接把 `api_key=None` 传给原生厂商 SDK，会产生严重安全隐患：

- `openai.OpenAI` 会静默读取宿主机的 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_ORG_ID`、`OPENAI_PROJECT_ID`。
- `anthropic.Anthropic` 会静默读取 `ANTHROPIC_API_KEY`、`ANTHROPIC_AUTH_TOKEN`、`ANTHROPIC_BASE_URL`；若仅在 `default_headers` 中用 `Omit()` 屏蔽 `X-Api-Key`，还会触发 `anthropic>=0.125` 内部 `_validate_headers` 抛出 `TypeError`。
- `google.genai.Client` 会静默读取 `GOOGLE_API_KEY`、`GEMINI_API_KEY` 或回退到 GCP ADC。

`hermes-core` 在全部三个原生 SDK 适配器中实施了 **零环境变量泄漏 + 哨兵请求头剥离** 防护：

1. **显式固定 `base_url` 与非空哨兵凭证**：始终向底层 SDK 传入显式 `base_url` 与内部哨兵字符串（`hermes-gateway-injected-auth`），且 Google GenAI 始终强制 `vertexai=False`，彻底阻断所有隐式 `os.environ` 嗅探与 ADC 回退。
2. **屏蔽隐式组织/项目头**：OpenAI 适配器自动通过 `openai.Omit()` 屏蔽 `OpenAI-Organization` 与 `OpenAI-Project`（除非调用方在 `default_headers` 中显式指定）；Anthropic 在使用 `api_key` 或 `auth_token` 时自动 `Omit()` 另一侧鉴权头。
3. **`httpx` 请求钩子无痕剥离哨兵头**：当 `api_key=None` 时，三个适配器均会幂等地向 `httpx.Client.event_hooks["request"]`（**无论是内部创建的 `owned_http` 还是调用方外部注入的 `http_client`**）挂载哨兵剥离钩子，在 HTTP 报文发往网关前精确删除值为哨兵的 `Authorization` / `x-api-key` / `x-goog-api-key`，线上只发送调用方的企业网关 Header。

```python
from hermes_core import ApiMode, ProviderConfig, create_llm_client

# 网关仅认企业内部 Token，不传任何上游 api_key
gateway_only_cfg = ProviderConfig(
    api_mode=ApiMode.ANTHROPIC,
    model="claude-sonnet-4-6",
    base_url="https://llm-gateway.corp.internal/anthropic",
    api_key=None,
    default_headers={"X-Gateway-Token": "corp-oidc-jwt-from-kms"},
)
# 即使宿主机存在 ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL，也绝不会被读取或发送
client = create_llm_client(gateway_only_cfg)
```

### 2.3 企业级 TLS、私有 CA 与双向认证（mTLS）

`hermes-core` 的所有 HTTP 客户端均通过 `build_httpx_client(...)` 构建，严格遵循 **每客户端独立 `ssl.SSLContext`** 原则（绝不修改全局 `ssl` 模块，绝不读取 `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`）：

- **`ssl_verify=True`（默认）**：优先使用 `truststore.SSLContext`，自动信任操作系统 / 企业 MDM 下发的根证书（macOS Keychain / Windows Cert Store / Linux 系统证书库）；容器内无根证书时安全回退至 `certifi`。
- **`ssl_verify="/path/to/corp-ca.pem"`**：传入私有 CA PEM 路径字符串，**完全替换**系统根信任库（仅信任该私有 CA，防止中间人降级）。
- **`client_cert=("/path/to/client.crt", "/path/to/client.key")`（或单文件合并 PEM 字符串）**：启用企业 mTLS 双向证书认证。
- **同源重定向防护（`make_same_origin_redirect_hook`）**：默认挂载于每个 `httpx.Client`，拒绝任何跨 `(scheme, host, port)` 的 307/308 重定向并抛出 `RedirectRefusedError`，防止鉴权 Header（`x-api-key`、`Authorization`、自定义网关头）在重定向时被泄露至第三方域名。

```python
from hermes_core import ApiMode, ProviderConfig

mtls_provider = ProviderConfig(
    api_mode=ApiMode.CHAT_COMPLETIONS,
    model="gpt-4.1",
    base_url="https://secure-ai.corp.internal/v1",
    api_key="kms-runtime-secret",
    ssl_verify="/etc/certs/corp-root-ca.pem",
    client_cert=("/etc/certs/worker.crt", "/etc/certs/worker.key"),
)
```

---

## 3. 四大协议深度机制

### 3.1 OpenAI Chat Completions vs 无状态 Responses API

`OpenAIClient`（`hermes_core/providers/openai_client.py`）同时覆盖 `ApiMode.CHAT_COMPLETIONS` 与 `ApiMode.RESPONSES`：

- **Chat Completions 硬化细节**：
  - **线缆净化（`sanitize_chat_messages`）**：深拷贝消息，绝不修改调用方原始历史；自动剥离持久化与跨协议 sidecar 字段（`anthropic_content_blocks`、`google_content_parts`、`codex_reasoning_items`、`codex_message_items`、`_` 内部键）以及 `role="tool"` 上的 `name` 字段；对无工具或 `tool_choice="none"` 的请求，通过 `tool_history_for_request` 将历史工具调用平滑降级为 `assistant` 文本并合并相邻助手消息，避免工具输出伪装成用户指令。
  - **Token 上限字段自适应**：第一方 `o1` / `o3` / `o4` / `gpt-5` 自动映射为 `max_completion_tokens`，其余模型及第三方兼容网关保持 `max_tokens`。
  - **流式鲁棒性**：默认注入 `stream_options={"include_usage": True}`，若兼容网关返回 400/422 拒绝 `stream_options`，自动无感重试一次；流式工具调用参数支持不完整 JSON 自动修复（`repair_tool_call_arguments_with_flag`）；SSE 内嵌 `error` 帧立即转为 `ProviderStreamError`；空工具名在 `coerce_tool_name` 之前即被过滤；支持 `refusal` -> `finish_reason="content_filter"` 以及流中 `is_interrupted()` 及时中断。
- **Stateless Responses API 硬化细节**：
  - **严格无状态 `store=False`**：绝不在 OpenAI 服务端留存企业对话状态，完整多轮历史由调用方 `SessionStore` 托管。
  - **Call ID 规范化（`_WireCallIds`）**：保证所有 `call_id` 唯一且不超过 64 字符，通过确定性 SHA-256 截断并维持 `function_call` 与 `function_call_output` 的 FIFO 精确配对。
  - **加密推理状态安全回放**：带 `encrypted_content` 的推理项会打上 `_issuer_kind` 与 `_issuer_model` 溯源标签并保存在 `codex_reasoning_items`；只有当当前路由与模型匹配时才回放。若推理项因切换模型而被丢弃，同步剥离 `codex_message_items` 与 `function_call` 上关联的 `id`（`msg_*` / `fc_*`），避免服务端 400 校验错误。
  - **SSE 完整事件装配（`_ResponsesStreamAssembler`）**：将 `commentary`/`analysis` 阶段文本及 `reasoning_summary_text` 路由至 `on_thinking_delta`；当终态 `response.completed` 省略 `output` 时，自动回退使用流式累积的 `_fc_by_item_id` 工具调用列表，绝不静默丢单。

### 3.2 Anthropic Messages API

`AnthropicClient`（`hermes_core/providers/anthropic_adapter.py`）完整保留了生产级 Claude 协议特性：

- **自适应与手动扩展思考（`resolve_anthropic_thinking`）**：
  - **Claude 4.6 / 4.7+ 自适应思考**：未指定 `budget_tokens` 时自动下发 `thinking={"type": "adaptive", "display": "summarized"}` 与 `output_config={"effort": ...}`（`xhigh` 在 4.6 上自动回退为 `max`）。
  - **Claude 3.7 – 4.5 手动预算思考**：按 `effort` 映射 `budget_tokens`（2048 ~ 32768），并自动抬高 `max_tokens >= budget_tokens + 1024`。
  - **采样参数自动防冲突**：手动思考强制 `temperature=1` 且剥离 `top_p`/`top_k`；自适应思考及 Opus 4.7+ 自动从顶层及 `extra_body` 中剥离 `temperature`、`top_p`、`top_k`，避免 400 报错。
- **4 断点写时复制 Prompt Caching（`apply_anthropic_prompt_caching`）**：
  - 先递归清除请求副本中旧的 `cache_control`（包括嵌套在 `tool_result["content"]` 列表内的缓存标记），避免超过 Anthropic 4 断点硬上限。
  - 支持将 `system` 按 `static_system_prefix` 拆分为静态前缀 + 动态后缀双断点，再依次为 `tools[-1]` 与最近非空白/非思考消息加点；自动跳过单轮无工具请求（避免为一次性短请求支付缓存写入溢价）。
  - 自动执行空白文本清洗（`_scrub_blank_text_blocks`，孤立 `cache_control` 迁移至合法兄弟块）与尾随助手轮补全（`pad_trailing_assistant`），并对历史多图执行尺寸/字节预算阶梯淘汰（`evict_excess_anthropic_images`，保护最新用户轮图片）。
- **思维签名自愈与位置对齐**：
  - 每实例线程安全 `RejectedThinkingTracker` 追踪被上游拒绝的思维签名；若上游返回 HTTP 400 签名校验失败，自动标记该路由指纹并以 `disable_thinking=True` 自动执行一次无感自愈重试。
  - 对经循环去重后的重复 `tool_use` ID 采用按位对齐，防止工具参数错位；流式层通过 `_UsageNormalizingStream` 清洗中途 `usage: null` 字段、强制 `message_stop` 完整性校验，并在网关不支持流式时自动回退至非流式 `messages.create()`。

### 3.3 Google GenAI SDK（`ApiMode.GOOGLE_GENAI`）

`GoogleGenAIClient`（`hermes_core/providers/google_genai_adapter.py`）直接基于官方 `google-genai` SDK 构建：

- **网关 `HttpOptions` 精确透传**：将 `base_url`、`api_version`、`default_headers`、毫秒级 `timeout`（`int(timeout * 1000)`）以及硬化后的 `httpx_client` 注入 `types.HttpOptions`，完整支持企业反向代理与 TLS 配置。
- **双代模型思考配置（`resolve_google_thinking_config`）**：
  - **Gemini 2.5 系列**：映射为 `ThinkingConfig(include_thoughts=True, thinking_budget=...)`。
  - **Gemini 3+ 系列**：映射为 `ThinkingConfig(include_thoughts=True, thinking_level="MINIMAL" | "LOW" | "MEDIUM" | "HIGH")`。
- **`thought_signature` 跨持久化无损回放**：Gemini 返回的二进制 `thought_signature` 在 `normalize_google_genai_response` 中编码为 JSON 可序列化的 base64 结构保存在 `assistant["google_content_parts"]` 中，可安全落盘到 SQLite / PostgreSQL，并在下一轮请求中无损还原为 `types.Part(thought_signature=bytes)`，彻底解决多轮工具调用中的签名丢失错误。
- **Schema 与多模态转换**：自动移除 Gemini 不支持的 JSON Schema 键（`$schema`、`$defs`、`additionalProperties`、`default`、`title` 等）并将可空联合类型折叠为 `nullable: True`；支持 `data:image/...;base64,...` 直接转为 `Part.from_bytes`；通过 `UsageInfo.from_google_genai` 完整记录 `cached_content_token_count` 与 `thoughts_token_count`。

---

## 4. 容错分类、故障转移、辅助路由与自定义扩展

### 4.1 `ErrorClassifier` 错误分类与恢复策略

`ErrorClassifier`（`hermes_core/providers/error_classifier.py`）统一解析 OpenAI、Anthropic、Google GenAI `APIError`、`httpx` 传输异常以及流式协议异常，输出结构化的 `ClassifiedError`：

| `FailoverReason` | 典型触发条件 | `retryable` | `should_compress` | `should_fallback` | 处理动作 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `rate_limit` | HTTP 429（非永久配额耗尽） | 是 | 否 | 是 | 解析 `Retry-After` / 消息重置时间后退避重试，耗尽后切备选路由 |
| `overloaded` / `server_error` | HTTP 500 / 502 / 503 / 504 / 529 | 是 | 否 | 是 | 指数退避重试 + 故障转移 |
| `timeout` / `stream_stall` | 请求超时 / 流静默超 `stream_stale_timeout` | 是 | 否 | 是 | 中断重连或切换备选模型 |
| `context_overflow` / `payload_too_large` | HTTP 413 / 400 token 超窗 | 否 | **是** | 否 | 自动触发上下文压缩，并解析错误中的真实上限收紧预算 |
| `billing` | HTTP 402 / Google 429 `Quota exceeded` | 否 | 否 | **是** | 立即故障转移至 `fallback_providers` |
| `auth` / `auth_permanent` | HTTP 401 / 403 | 否 | 否 | 是 | 标记凭证失效，切换备选路由或抛出明确错误 |
| `model_not_found` | HTTP 404 / 模型不存在或下线 | 否 | 否 | **是** | 切换备选路由 |
| `role_alternation` / `thinking_signature` / `invalid_encrypted_content` | 角色交替校验、思维签名或加密推理项被拒 | 否 | 否 | 否 | 自动触发单次消息修复 / 剥离失效推理块重试 |
| `grammar_schema_error` / `reasoning_configuration` | 工具 Schema 语法或推理参数不兼容 | 否 | 否 | 否 | 降级参数/上报明确错误 |
| `content_policy_blocked` | 安全策略拦截 / 敏感内容拒答 | 否 | 否 | 否 | 不盲目重试，向调用方清晰反馈 |

```python
from hermes_core.providers import ErrorClassifier, FailoverReason

classifier = ErrorClassifier()
classified = classifier.classify(
    RuntimeError("HTTP 429 Too Many Requests: Retry-After 12"),
    provider="openai",
    model="gpt-5",
)
if classified.reason is FailoverReason.rate_limit:
    delay = classified.retry_after_seconds or 5.0
```

### 4.2 有序故障转移链（`fallback_providers`）与辅助模型路由（`AuxiliaryClient`）

```mermaid
flowchart TD
    Req["Turn API 请求"] --> Primary["主路由 AgentConfig.provider"]
    Primary -->|"成功"| Done["返回 LLMResponse"]
    Primary -->|"异常"| Clf["ErrorClassifier.classify"]
    Clf -->|"context_overflow"| Compress["ContextEngine 压缩上下文"] --> Primary
    Clf -->|"rate_limit / 5xx (未达 max_retries)"| Retry["退避重试 (遵循 Retry-After)"] --> Primary
    Clf -->|"billing / auth / 重试耗尽"| FB["按序遍历 fallback_providers"]
    FB -->|"全部失败"| Err["抛出最终异常并发送 EventType.ERROR"]
```

除主对话模型与备选链外，`AIAgent` 内部的轻量辅助任务由 `AuxiliaryClient` 统一按任务名路由，调用 `AgentConfig.resolve_auxiliary_provider(task)` 的解析顺序为：

1. `auxiliary_providers[task]`（支持双向别名：`"smart_approval"` <-> `"approval"`，`"curator"` <-> `"skill_curator"`，以及 `"compression"`）
2. `auxiliary_providers["default"]`
3. 主路由 `AgentConfig.provider`

> **Hook 严格隔离**：辅助调用仅触发 `pre_auxiliary_call` / `post_auxiliary_call`，**绝不触发**主对话轮次的 `pre_llm_call` / `post_llm_call`，便于计费与审计系统精准区分主任务成本与后台压缩/审批/蒸馏成本。

```python
from hermes_core import AgentConfig, ApiMode, ProviderConfig

config = AgentConfig(
    provider=ProviderConfig(
        api_mode=ApiMode.ANTHROPIC,
        model="claude-sonnet-4-6",
        api_key="key-primary",
    ),
    fallback_providers=(
        ProviderConfig(
            api_mode=ApiMode.GOOGLE_GENAI,
            model="gemini-2.5-pro",
            api_key="key-fallback-1",
        ),
        ProviderConfig(
            api_mode=ApiMode.RESPONSES,
            model="gpt-5",
            api_key="key-fallback-2",
        ),
    ),
    auxiliary_providers={
        "default": ProviderConfig(
            api_mode=ApiMode.CHAT_COMPLETIONS,
            model="gpt-4o-mini",
            api_key="key-aux",
        ),
        "smart_approval": ProviderConfig(
            api_mode=ApiMode.GOOGLE_GENAI,
            model="gemini-2.5-flash",
            api_key="key-fast-judge",
        ),
    },
)
```

### 4.3 离线模型元数据注册表（`ModelMetadataRegistry`）

`ModelMetadataRegistry` 完全离线运行（零网络拉取、零磁盘缓存），内置主流 OpenAI / Anthropic / Google 模型的上下文窗口与输出上限，并支持按实例注入企业私有微调模型的覆盖配置与 CJK 感知 Token 粗估：

```python
from hermes_core.providers import ModelMetadata, ModelMetadataRegistry, estimate_tokens_rough

registry = ModelMetadataRegistry()
registry.register(
    ModelMetadata(
        model_id="corp-fin-llm-70b",
        context_length=128_000,
        max_output_tokens=16_384,
        provider="chat_completions",
        supports_reasoning=True,
        supports_prompt_cache=True,
    )
)
ctx_len = registry.get_context_length("corp-fin-llm-70b")
approx = estimate_tokens_rough("支持中英文混合的 Token 粗估")
```

### 4.4 自定义 `LLMClient` 与 `ClientFactory` 扩展

若企业内部使用私有 RPC（gRPC / Thrift）或需要动态轮换短期凭证，可继承 `LLMClient` 并通过 `ClientFactory.register(...)` 或 `AIAgent(..., client_factory=...)` 注入：

```python
from typing import Any
from hermes_core import (
    AgentConfig,
    AIAgent,
    ApiMode,
    ClientFactory,
    LLMClient,
    LLMResponse,
    ProviderConfig,
    UsageInfo,
)


class CorpRPCLLMClient(LLMClient):
    """接入企业自研 RPC 推理服务的最小 LLMClient 示例。"""

    def __init__(self, model: str) -> None:
        self._model = model

    @property
    def provider_name(self) -> str:
        return "corp-rpc"

    @property
    def model(self) -> str:
        return self._model

    @property
    def api_mode(self) -> str:
        return ApiMode.CHAT_COMPLETIONS.value

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        on_text_delta = kwargs.get("on_text_delta")
        reply = f"Echo from {self._model} ({len(messages)} messages)"
        if callable(on_text_delta):
            on_text_delta(reply)
        return LLMResponse(
            content=reply,
            finish_reason="stop",
            usage=UsageInfo(prompt_tokens=32, completion_tokens=12, total_tokens=44),
            model=self._model,
        )


factory = ClientFactory()
factory.register(
    ApiMode.CHAT_COMPLETIONS,
    lambda cfg, api_key, extra: CorpRPCLLMClient(model=cfg.model),
)

agent = AIAgent(
    AgentConfig(provider=ProviderConfig(model="corp-model-v1")),
    client_factory=factory.create,
)
```

---

## 下一步阅读

- 需要了解全部 8 个配置数据类与运行时热更新 `reconfigure()`：请参阅 [配置与热更新指南](./configuration.md)
- 需要了解如何将多协议能力整合进本地办公端与云端多租户平台：请参阅 [企业级 Harness 实战指南](./enterprise-harness-guide.md)
- 需要查阅所有导出类与方法签名：请参阅 [API 参考](./api-reference.md)
