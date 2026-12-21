# 模型协议与企业网关集成

先选择网关实际接受的协议，再配置模型标识、地址、认证和上下文窗口。`ProviderConfig.api_mode` 决定调用哪个 SDK 方法。`model` 传给服务端，也参与本地的参数选择和窗口估算。第三方网关使用模型别名时，建议显式填写 `context_length` 和 `max_output_tokens`。

[文档首页](./index.md) · [配置与热更新](./configuration.md) · [工具与 MCP](./tools-and-mcp.md) · [企业集成](./enterprise-harness-guide.md) · [API 参考](./api-reference.md)

## 1. 选择协议

| `ApiMode` | 客户端 | 默认服务地址 | 调用入口 |
| --- | --- | --- | --- |
| `CHAT_COMPLETIONS` | `OpenAIClient` | `https://api.openai.com/v1` | `chat.completions.create` |
| `RESPONSES` | `OpenAIClient` | `https://api.openai.com/v1` | `responses.create` |
| `ANTHROPIC` | `AnthropicClient` | `https://api.anthropic.com` | `messages.create` |
| `GOOGLE_GENAI` | `GoogleGenAIClient` | `https://generativelanguage.googleapis.com` | `models.generate_content` 或 `models.generate_content_stream` |

三套 SDK 随包安装，在适配器需要时导入。默认协议为 `chat_completions`。创建客户端时，`create_llm_client` 默认检查模型名非空，不会向服务端查询模型是否存在。

- **要运行完整回合**，使用 `AIAgent.run_conversation`、`arun_conversation` 或 `astream`。回合负责派发工具、切换路由、压缩上下文和更新会话。前两种方法返回 `TurnResult`，业务代码应检查 `completed`、`failure_reason` 与 `interrupted`。使用 `astream` 时检查 `TURN_END` 事件。`chat()` 只返回文本，可能包含未完成的部分回答。
- **只需一次模型响应**，使用 `client.complete` 或 `await client.acomplete` 获取 `LLMResponse`，再由宿主处理 `tool_calls`。内置适配器默认使用原生异步 SDK。只提供同步传输或自定义同步实现时，`acomplete` 将阻塞调用交给工作线程。
- **只想检查请求格式**，使用下表中的构造方法。它们可以离线运行。SDK 后续还可能合并请求头、序列化参数并应用传输配置。

| 协议 | 离线检查方法 | 重点检查 |
| --- | --- | --- |
| Chat | `build_chat_request_kwargs` | `messages`、嵌套函数声明、输出上限字段 |
| Responses | `build_responses_request_kwargs` | `instructions`、`input`、扁平函数声明、`store` |
| Anthropic | `build_request_kwargs` | `system`、`messages`、`input_schema`、思考和缓存块 |
| Gemini | `build_request_payload` | 返回模型名、`contents` 列表和配置字典，最后才转换成 SDK 类型 |

<a id="async-clients"></a>

### 异步客户端与预热

Chat 和 Responses 使用 `AsyncOpenAI`，Anthropic 使用 `AsyncAnthropic`，Gemini 使用 `Client.aio`。同步与异步共用请求构造、响应解析及协议内重试规则。`warmup()` 和 `await awarmup()` 分别加载对应的依赖并创建客户端，均不发送请求。首次导入和 TLS 初始化仍有同步开销，长驻服务可在 Worker 接流量前完成预热。

下面的函数演示在同一条已授权路由上复用客户端。调用时会发送真实请求。调用者需确保传入相互独立的会话 ID，并按上游配额限制并发。

```python
import asyncio

from hermes_core import AgentConfig, AIAgent, ToolRegistry, create_llm_client


async def run_batch(route, jobs):
    limit = asyncio.Semaphore(16)
    async with create_llm_client(route) as client:
        await client.awarmup()

        async def run(session_id, text):
            cfg = AgentConfig(provider=route, session_id=session_id)
            async with limit, AIAgent(cfg, llm_client=client, tool_registry=ToolRegistry()) as agent:
                return await agent.arun_conversation(text)

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(sid, text)) for sid, text in jobs]
        return [task.result() for task in tasks]
```

| 注入方式 | 同步调用 | 异步调用 |
| --- | --- | --- |
| 未指定传输 | 延迟创建同步 SDK | 每个事件循环独立创建并复用异步 SDK |
| 仅 `sdk_client` 或 `http_client` | 使用注入对象 | 在模型线程池执行同一同步调用 |
| 仅 `async_sdk_client` 或 `async_http_client` | 报错，避免意外访问其他端点 | 使用注入的异步 SDK 或 `httpx.AsyncClient`，绑定一个事件循环 |
| 同步和异步分别注入 | 使用同步对象 | 使用异步对象 |

同一方向同时指定两项时，直接注入的 SDK 优先。Gemini 的 `async_sdk_client` 应传提供 `models` 的异步对象，例如 `client.aio`。依赖同步辅助调用、压缩摘要或同步子代理的宿主，请同时提供同步传输或为这些任务提供独立的同步客户端。自定义覆盖 `complete()` 时，原有同步实现优先。

`llm_client=` 注入的适配器由宿主关闭。`client_factory=` 创建的适配器由 Agent 关闭。异步使用时应在循环退出前 `await client.aclose()` 或使用 `async with`，宿主注入的异步 SDK 和 HTTP 对象仍由宿主关闭。原有同步适配器会调用同步 SDK 的 `close()`，部分 SDK 会连带关闭它使用的同步 HTTP 客户端。复用边界至少应包含租户、认证身份、端点和 TLS 策略。复用 SDK 允许复用连接，实际 TCP 复用取决于响应是否完整读完和对端的连接策略。

原生异步流的回调运行在事件循环中，避免在回调里同步写日志或访问数据库。Agent 中断令牌能唤醒正在等待读取的原生异步请求。普通 `is_interrupted` 函数仍在事件到达时检查。直接消费适配器返回的部分响应时，检查 `finish_reason == "interrupted"`。中断的流保留已接收的文本和用量，并清空待执行的工具调用。通过 `Task.cancel()` 取消协程仍会传播 `CancelledError`。

### 用同一份工具声明检查四个协议

以下示例只构造字典。模型名称用于展示 SDK 的本地分支，实际可用性以接入端点为准。

```python
from hermes_core import AnthropicClient, GoogleGenAIClient, OpenAIClient

messages = [
    {"role": "system", "content": "仅查询指定订单。"},
    {"role": "user", "content": "查询订单 001"},
]
tools = [{
    "type": "function",
    "function": {
        "name": "order_lookup",
        "description": "按编号查订单",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}]
choice = {"type": "function", "function": {"name": "order_lookup"}}
options = {"tools": tools, "tool_choice": choice}

with OpenAIClient(model="gpt-5") as chat:
    payload = chat.build_chat_request_kwargs(messages, **options)
    assert payload["tool_choice"] == choice

with OpenAIClient(model="gpt-5", api_mode="responses") as responses:
    payload = responses.build_responses_request_kwargs(messages, **options)
    assert payload["store"] is False
    assert payload["tool_choice"] == {"type": "function", "name": "order_lookup"}
    assert payload["instructions"] == messages[0]["content"]

with AnthropicClient(model="claude-sonnet-4-6") as claude:
    payload = claude.build_request_kwargs(messages, **options)
    assert payload["tool_choice"] == {"type": "tool", "name": "order_lookup"}

with GoogleGenAIClient(model="gemini-2.5-flash") as gemini:
    model, contents, config = gemini.build_request_payload(messages, **options)
    policy = config["tool_config"]["function_calling_config"]
    assert policy == {"mode": "ANY", "allowed_function_names": ["order_lookup"]}
```

声明由 [ClientFactory](../hermes_core/providers/client_factory.py) 选择的适配器转换。需要接入可执行的工具处理器时，参考[工具注册与返回值](./tools-and-mcp.md)。

## 2. 配置网关和认证

宿主读取密钥，并将所选路由的参数传给 SDK。`ProviderConfig` 将 `api_key` 与 `default_headers` 排除在默认 `repr` 之外。`extra_body` 和地址可能直接出现在日志中，请避免把凭据放进这些字段。

```python
from hermes_core import AgentConfig, ApiMode, ProviderConfig


def gateway_config(gateway_token: str) -> AgentConfig:
    headers = {"Authorization": f"Bearer {gateway_token}", "X-Tenant-Id": "team-a"}
    primary = ProviderConfig(
        api_mode=ApiMode.RESPONSES,
        model="orders-primary",
        base_url="https://gateway.example.invalid/openai/v1",
        default_headers=headers,
        context_length=64_000,
        max_output_tokens=4_096,
        request_timeout=90,
        stream_stale_timeout=150,
        max_retries=1,
    )
    backup = ProviderConfig(
        api_mode=ApiMode.ANTHROPIC,
        model="orders-backup",
        base_url="https://gateway.example.invalid/anthropic",
        default_headers=headers,
        context_length=32_000,
        max_output_tokens=4_096,
        max_retries=0,
    )
    return AgentConfig(provider=primary, fallback_providers=(backup,), enabled_toolsets=())


cfg = gateway_config("offline-example")
cfg.provider.validate()
assert cfg.fallback_providers[0].context_length == 32_000
```

### 请求头、地址和扩展参数

| 需要 | 配置方式 |
| --- | --- |
| 厂商密钥 | 传入 `api_key`。企业网关若只接受自定义请求头，可留 `api_key=None` 并设置 `default_headers` |
| 路由地址 | OpenAI 传 SDK 基础地址，通常包含版本路径。Anthropic 适配器会去掉尾部 `/v1`，由 SDK 拼接 `/v1/messages` |
| Google API 版本 | 传 `api_version` 给 Google GenAI 的 `HttpOptions`。其他三个协议的默认工厂不会使用此字段。Google 客户端固定传 `vertexai=False`，未设置 `base_url` 时显式使用上表的默认服务地址 |
| 附加参数 | OpenAI 和 Anthropic 接受 `extra_body`，同名的单次请求值优先。Gemini 以这些字段补充 `GenerateContentConfig`，已构造的字段优先，未知字段可能在本地校验时失败 |
| 自定义路由身份 | 向 `create_llm_client(route, provider_name=...)` 或具体客户端传入名称。多个逻辑路由共用同一地址和模型时，建议分配不同的 `provider_name` |

仅用网关头鉴权时，适配器给底层 SDK 提供占位凭证，并在 HTTP 请求阶段移除对应的占位值。合并请求头前会统一 `Authorization`、`X-Api-Key`、`x-goog-api-key` 和 OpenAI 组织、项目头的大小写。OpenAI 在 SDK 支持 `Omit` 时会屏蔽未配置的组织与项目头。第三方 SDK 和宿主提供的 HTTP 客户端有各自的默认配置，升级依赖后建议复核最终请求。

下面用 `httpx.MockTransport` 截获实际 SDK 序列化后的请求，检查地址、请求头及 JSON。只使用示例值，不连接外部服务。

```python
import json
import httpx
from hermes_core import ApiMode, ProviderConfig, create_llm_client

route = ProviderConfig(
    api_mode=ApiMode.RESPONSES,
    model="gateway-model",
    base_url="https://gateway.example.invalid/v1",
    default_headers={"X-Gateway-Token": "fixture"},
    extra_body={"service_tier": "priority"},
)
seen = []


def capture(request):
    seen.append(request)
    return httpx.Response(200, json={
        "id": "resp_demo",
        "object": "response",
        "model": "gateway-model",
        "status": "completed",
        "output": [{
            "type": "message", "role": "assistant", "id": "msg_demo", "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    })


with httpx.Client(transport=httpx.MockTransport(capture)) as http:
    with create_llm_client(route, http_client=http) as client:
        result = client.complete([{"role": "user", "content": "ping"}], stream=False)

assert result.content == "ok" and result.usage.total_tokens == 6
assert len(seen) == 1 and seen[0].url.path == "/v1/responses"
assert seen[0].headers["X-Gateway-Token"] == "fixture"
assert "authorization" not in seen[0].headers
body = json.loads(seen[0].content)
assert body["store"] is False and body["service_tier"] == "priority"
```

### TLS、私有 CA 与超时

适配器自行创建 HTTP 客户端时，[build_httpx_client](../hermes_core/providers/base.py) 配置 TLS 上下文和同源检查。跟随重定向时会核对协议、主机与端口。跨源请求触发 `RedirectRefusedError`。自建 HTTPX 客户端设置 `trust_env=False`，OpenAI 和 Anthropic 只保留显式传入的自定义请求头。以前依赖环境变量代理或厂商 `*_CUSTOM_HEADERS` 的宿主应显式传入代理客户端或 `default_headers`。传入 `http_client` 或 `async_http_client` 时，宿主负责其代理、TLS、超时和重定向策略。

- `ssl_verify=True` 为默认值。[TLS 构造器](../hermes_core/runtime/ssl_verify.py) 优先使用 `truststore`，初始化失败时尝试标准库和可用的 `certifi` 证书。
- `ssl_verify="/etc/certs/company-ca.pem"` 使用指定 CA 文件构造独立的信任库。`client_cert` 接受合并的 PEM 路径或 `("/etc/certs/client.crt", "/etc/certs/client.key")`，用于双向认证。
- `request_timeout` 默认为 120 秒，传给 SDK 的 HTTP 请求。Gemini 转为毫秒并设置 1,000 毫秒下限。`stream_stale_timeout` 默认为 180 秒，某些模型和推理强度会抬高阈值。适配器在收到下一个事件时检查间隔，完全静默期间还依赖底层读取超时。若需限制整个回合时长，应由宿主另行管理。

## 3. 消息、工具与历史回放

`LLMResponse` 提供正文、工具调用、结束原因、用量、模型名、响应标识和协议专用数据。自行保存历史时，调用 `response.to_assistant_message()` 并保留工具结果对应的 `tool_call_id`。只保存正文会丢失工具调用和部分协议需要的回放信息。

```mermaid
flowchart LR
    History["会话历史"] --> Copy["出站副本"]
    Copy --> Request["协议适配器"]
    Request --> Response["LLMResponse"]
    Response -->|工具调用| Dispatch["执行并按 ID 回填结果"]
    Dispatch --> History
    Response -->|正常文本| Final["回合结果"]
    Response -->|长度耗尽| Continue["预算内续写"]
    Continue --> Copy
```

内置适配器对不符合 `[A-Za-z0-9_-]{1,64}` 的工具名生成确定性别名。每次请求检查名称冲突，收到工具调用后还原注册名。模型新生成的工具参数必须能解析为完整 JSON 对象。历史修复辅助函数只处理已有消息，不会替新调用补齐截断参数。

工具结果带有多模态标记时，回合会还原 `content` 块。Responses 将支持的图像转成 `input_image`，Anthropic 放入 `tool_result`，Gemini 将图片与 `function_response` 放在同一用户轮。Chat 工具消息仅保留文本和省略提示。没有工具声明或 `tool_choice="none"` 时，相关历史调用与结果会转换成助手文本，非文本部分用占位说明表示。

### OpenAI Chat Completions

- [Chat 适配器](../hermes_core/providers/openai_client.py) 过滤显示字段、时间戳、`token_count`、`metadata`、跨协议回放字段以及工具结果上的 `name`。默认端点和 `api.openai.com` 还会过滤助手历史中的推理字段。
- 显式指定输出上限后，第一方地址的 `o1`、`o3`、`o4`、`gpt-5` 前缀模型使用 `max_completion_tokens`，其他情况使用 `max_tokens`。未指定上限时，Chat 请求可省略该字段。
- 默认流式请求带 `stream_options={"include_usage": True}`。网关返回 400 或 422 且明确提到该字段时，适配器会移除字段重试一次。流缺少 `finish_reason` 时按断流处理。长度耗尽的工具调用不会执行。

### OpenAI Responses

- 系统消息和开发者消息合并到 `instructions`，用户消息与调用项进入 `input`。默认发送 `store=False`，需要多轮对话时由宿主保留会话历史。
- `_WireCallIds` 将调用 ID 限制为 64 个字符，按出现顺序匹配 `function_call` 和 `function_call_output`。`call_id` 用于配对，原生输出项的 `id` 用于回放。
- 启用推理强度后，适配器发送 `reasoning` 并请求 `reasoning.encrypted_content`。回放数据带提供方、端点及请求模型信息。自定义端点以地址摘要参与匹配。更换端点或模型后，适配器跳过不兼容推理项及关联条目 ID，保留正常消息和工具配对。
- 请求确实带有加密推理项且服务返回 `invalid_encrypted_content` 时，客户端在出站副本中移除这些项及关联 ID，额外尝试一次。再次拒绝时回合不会按普通瞬时错误重发。原历史不变，后续独立请求仍可能尝试回放原数据。
- `commentary` 和 `analysis` 阶段的结构化文本计入过程说明。`response.completed` 省略 `output` 时，适配器尝试从已收事件恢复文本和完整函数调用。明确标记 `incomplete` 或仍处于 `in_progress` 的调用会被拒绝。
- `status=failed` 或 `cancelled` 会通过 `ProviderStreamError` 传给错误分类器，非流式同样适用。`response.incomplete` 的 `max_output_tokens` 归一为 `length`。回合仅在有可续写文本和剩余预算时继续，最多追加 4 次。最终仍被截断时返回 `completed=False`。

### Anthropic Messages

[Anthropic 适配器](../hermes_core/providers/anthropic_adapter.py) 合并相邻同角色消息，校正 `tool_use` 与 `tool_result` 的配对，将工具结果放在对应用户轮的文本之前。思考模式下若最后是助手消息，会按需追加提示。启用图像淘汰时，优先移除较早的图片以控制数量和字节预算。

| 设置或事件 | 本地处理 |
| --- | --- |
| 模型名带发布日期 | 去掉八位日期再解析版本，`claude-sonnet-4-20250514` 与 `claude-sonnet-4` 采用同一版本判断 |
| 指定推理强度 | 对满足本地版本条件的模型使用 `adaptive` 和 `output_config.effort`。显式指定 `budget_tokens` 时走手动模式，早期 Haiku 等例外由适配器判断 |
| 手动模式 | 预算最低 1,024。`low`、`medium`、`high` 分别映射为 2,048、8,192、16,384。`max_tokens` 最低会提高到思考预算加 1,024，`temperature` 设为 1 |
| 自适应模式 | 省略冲突采样参数。适配器也会清理 `extra_body` 中冲突的 `temperature`、`top_p`、`top_k` |
| 签名被拒 | 识别到对应的 400 错误后，由当前客户端记录被拒的历史思考块。命中可标记的块时，关闭思考并重试一次 |
| 流结束 | 需要 `message_stop`。若网关在开启流时明确报告不支持流式请求，可回退至一次非流式调用 |

### Google GenAI

[Google 适配器](../hermes_core/providers/google_genai_adapter.py) 将用户与工具结果归到 `user`，助手消息归到 `model`，连续同角色消息合并。函数结果根据前一调用的 ID 恢复名称。二进制 `thought_signature` 编码为 Base64，保存在 `google_content_parts` 中，下一轮还原为 SDK 字节字段。

- 配置 `reasoning_effort` 时，Gemini 2.5 使用 `thinking_budget`，识别为 Gemini 3 及以上的模型使用 `thinking_level`。明确的非负 `budget_tokens` 优先于强度映射。关闭思考时发送零预算。
- 工具参数先解析文档内的 `$ref`，再移除 `$defs`、`additionalProperties` 等字段。外部、循环或不存在的引用会产生带工具名和字段路径的错误，不会联网下载 Schema。
- `SAFETY` 等明确拦截会归一为 `content_filter`。即使正文为空，回合也不会按空流重发。原始终止原因位于 `LLMResponse.provider_data["google_finish_reason"]`。

### 提示缓存

`ProviderConfig.prompt_caching` 默认开启。主回合会识别无工具、无助手或工具历史、至多一条用户消息且无显式缓存标记的单次请求，跳过本次主动设置缓存。实际命中与费用由服务端决定。

| 协议 | 请求处理 |
| --- | --- |
| Chat | 只在第一方地址自动将 `prompt_cache_key` 放入 `extra_body` |
| Responses | 将 `prompt_cache_key` 放到顶层。与 Chat 共用键生成逻辑，使用请求模型和会话 ID，无会话 ID 时尝试稳定系统前缀 |
| Anthropic | 清理请求副本上已有的缓存标记，再为系统前缀、工具和近期消息分配最多 4 个 `cache_control` 断点。主回合采用 5 分钟策略，直接调用适配器可传 `cache_ttl="1h"` |
| Gemini | 当前适配器记录服务端返回的缓存用量，不会因 `prompt_caching=True` 自行创建显式缓存 |

## 4. 故障转移、事件与用量

[同步回合](../hermes_core/agent/loop.py)和[异步回合](../hermes_core/agent/async_loop.py)都从 `AgentConfig.provider` 开始。失败时根据 [classify_api_error](../hermes_core/providers/error_classifier.py) 决定修复、重试或顺序切换 `fallback_providers`。成功切换后，本轮后续步骤沿用该路由。下一轮回到主路由，并同步上下文引擎的模型和窗口。

`max_retries` 默认 3，针对单条路由上的普通重试。值为 0 可关闭此类重试。协议兼容尝试、超窗恢复、角色修复和文本续写另有条件，因此 `TurnResult.api_calls` 不能直接充当 HTTP 计数器。

| 错误或状态 | 常见处理 |
| --- | --- |
| `rate_limit`、`overloaded`、`server_error`、`timeout`、`stream_stall` | 依据 `Retry-After` 等提示或抖动退避重试，预算耗尽后尝试下一条路由 |
| `incomplete_response` | 断流、无效返回或未完成工具调用。按预算恢复，不派发残缺调用 |
| `billing`、`auth`、`auth_permanent`、`model_not_found` | 有备用模型时可直接切换。凭据轮换需由宿主实现 |
| `context_overflow`、`payload_too_large` | 尝试从服务错误中解析窗口并触发压缩，每轮迭代在每条路由上最多做 2 次此类恢复 |
| 输出上限超出剩余空间 | 可解析的余量至少为 256 且还有尝试次数时，收紧输出上限后再发。余量太小或无法确定时尝试压缩 |
| `role_alternation` | 尝试一次角色和工具配对修复。之后仍失败时按分类和剩余预算处理 |
| `grammar_schema_error`、`reasoning_configuration`、`invalid_encrypted_content`、`cancelled` | 不按通用瞬时错误重试，检查配置或读取服务给出的原因 |
| `content_filter`、`length`、`incomplete` | 属于模型终止原因。未恢复成完整文本时检查 `failure_reason` 和 `final_response` |

### 跟踪请求与费用

- 流事件中的 `attempt_id` 区分同一迭代的不同请求尝试。已输出文本或思考增量后，回合重新尝试时会先发 `STATUS`，其中 `data["phase"] == "stream_reset"`。消费端应只清除失败尝试的临时显示，保留已经完成的步骤。
- 每次主模型返回可归一化响应后，检查 `USAGE` 的 `usage`、`data["model"]` 和 `data["route_index"]`。索引 0 对应主路由。按单次响应归集可区分同一轮中的不同模型。成功回合的 `post_llm_call` 包含最终模型与整轮用量，不能按单一模型给整轮不同路由定价。
- `TurnResult.usage` 是整轮统计，`agent.session_usage` 是当前实例的会话累计。回合按次尝试写入已收到的用量，后续失败或中断不会撤销已经保存的统计。若服务在异常前未返回用量，SDK 无法从错误推算账单。持久化异常请检查结果中的 `metadata`。
- `prompt_tokens` 表示总输入，Anthropic 会把缓存读写加回 `input_tokens`。Gemini 的 `completion_tokens` 来自候选输出，`reasoning_tokens` 来自思考用量。核对总数时优先使用 `total_tokens`，避免在已含推理的协议上重复计入。

```python
from hermes_core import UsageInfo
from hermes_core.providers import ErrorClassifier, FailoverReason

usage = UsageInfo.from_anthropic({
    "input_tokens": 100, "cache_read_input_tokens": 800,
    "cache_creation_input_tokens": 200, "output_tokens": 20,
})
assert (usage.prompt_tokens, usage.total_tokens) == (1100, 1120)

error = RuntimeError("Too many requests")
error.status_code = 429
error.headers = {"Retry-After": "12"}
verdict = ErrorClassifier().classify(error)
assert verdict.reason is FailoverReason.rate_limit
assert verdict.retryable and verdict.retry_after_seconds == 12
```

`ErrorClassifier(custom_classifiers=...)` 适合宿主单独调用。当前回合直接调用模块级 `classify_api_error`，单独在 `ClientFactory` 上设置分类器不会替换回合策略。

### 辅助模型

`AuxiliaryClient` 为压缩、智能审批和技能整理发起独立的非流式调用。依次查找任务名、别名、`default`，最后使用主路由。支持 `smart_approval` 与 `approval`、`curator` 与 `skill_curator` 两对别名。客户端按完整的 `ProviderConfig` 比较复用条件。同一模型的 `extra_body`、推理强度或输出上限不同，会分开构建客户端。

```python
from dataclasses import replace
from hermes_core import AgentConfig, ProviderConfig

main = ProviderConfig(model="main")
summary = ProviderConfig(model="aux", reasoning_effort="high", max_output_tokens=2048)
curator = replace(summary, reasoning_effort="low", max_output_tokens=512)
config = AgentConfig(
    provider=main,
    auxiliary_providers={"compression": summary, "skill_curator": curator},
)
assert config.resolve_auxiliary_provider("compression") == summary
assert config.resolve_auxiliary_provider("curator") == curator
assert config.resolve_auxiliary_provider("smart_approval") == main
```

辅助调用不带工具，传入 `prompt_cache=False`，使用 `pre_auxiliary_call` 和 `post_auxiliary_call`。主回合的模型钩子不覆盖这些请求。需要审计辅助用量时，单独记录 `post_auxiliary_call` 的 `task`、`model`、`usage`、`success` 和 `duration_ms`。

## 5. 自定义模型与客户端

### 显式覆盖窗口

[模型元数据](../hermes_core/providers/metadata.py) 采用静态表和名称匹配。查不到记录时，窗口估算回退至 256,000，查询默认输出上限时回退至 16,384。它们是当前代码的估计值，真实限制应从部署配置取得。`ModelMetadataRegistry` 的改动只影响使用这个实例的查询。下面将结果显式写入路由，保证 Agent 和适配器都能取到。

```python
from hermes_core import ProviderConfig
from hermes_core.providers import ModelMetadata, ModelMetadataRegistry, estimate_request_tokens_rough

registry = ModelMetadataRegistry()
registry.register(ModelMetadata(
    model_id="internal-qa", context_length=32_768, max_output_tokens=2_048,
))
route = ProviderConfig(
    model="internal-qa",
    context_length=registry.get_context_length("internal-qa"),
    max_output_tokens=registry.get_max_output_tokens("internal-qa"),
)
estimate = estimate_request_tokens_rough([{"role": "user", "content": "如何查订单？"}])
assert 0 < estimate < route.context_length
```

### 离线验证路由切换

`ClientFactory.register` 可为已有 `ApiMode` 替换构造器。工厂接收对应的 `ProviderConfig`、选定凭据和额外参数。示例模拟主模型第一次返回 503，备用模型完成首轮，第二轮恢复主模型。整个示例不访问网络。

```python
from hermes_core import AgentConfig, AIAgent, ApiMode, ClientFactory, EventType, LLMClient, LLMResponse, ProviderConfig


class OfflineClient(LLMClient):
    provider_name = "fixture"
    api_mode = "chat_completions"

    def __init__(self, route):
        self._model = route.model
        self.calls = 0

    @property
    def model(self):
        return self._model

    def complete(self, messages, **kwargs):
        self.calls += 1
        if self.model == "primary" and self.calls == 1:
            error = RuntimeError("Service unavailable")
            error.status_code = 503
            raise error
        return LLMResponse(content="ok", model=self.model)


factory = ClientFactory()
factory.register(ApiMode.CHAT_COMPLETIONS, lambda route, key, extra: OfflineClient(route))
cfg = AgentConfig(
    provider=ProviderConfig(model="primary", context_length=32_000, max_retries=0),
    fallback_providers=(ProviderConfig(model="backup", context_length=8_192),),
    enabled_toolsets=(),
)
events = []
with AIAgent(cfg, client_factory=factory.create, event_callback=events.append) as agent:
    first = agent.run_conversation("第一轮")
    assert first.completed and first.metadata["model"] == "backup"
    assert agent.context_engine.context_length == 8_192
    second = agent.run_conversation("第二轮")
    assert second.completed and second.metadata["model"] == "primary"
    assert agent.context_engine.context_length == 32_000

assert [e.data["route_index"] for e in events if e.type == EventType.USAGE] == [1, 0]
```

直接通过 `llm_client=...` 注入的主客户端由宿主关闭。通过 `client_factory` 创建的客户端由 Agent 管理。热更新时若宿主还要替换已注入的实例，应一并传入新的 `llm_client`。更多行为可对照[协议回归测试](../tests/test_provider_regressions.py)、[回合一致性测试](../tests/test_turn_consistency.py)和[主分支跟踪说明](./main-tracking.md)。
