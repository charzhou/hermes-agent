"""Shared SDK transports. A request owns its decoders, never its client's pool."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from hermes_core.providers.base import (
    LLMClient,
    LLMResponse,
    StreamCallbacks,
    StreamStallError,
    build_httpx_client,
    resolve_callbacks,
    restore_tool_names,
    tool_name_aliases,
)
from hermes_core.runtime.async_utils import safe_schedule_threadsafe
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.timeouts import resolve_stream_stale_timeout


def sdk_headers(headers: dict[str, Any]) -> dict[str, Any]:
    """Match SDK header spelling before their case-sensitive dict merges."""
    canonical = {
        "authorization": "Authorization", "x-api-key": "X-Api-Key", "x-goog-api-key": "x-goog-api-key",
        "openai-organization": "OpenAI-Organization", "openai-project": "OpenAI-Project",
    }
    return {canonical.get(key.lower(), key): value for key, value in headers.items()}


def make_isolated_sdk(factory: Any, options: dict[str, Any], *unused: str) -> Any:
    """Prevent optional SDK credentials from defaulting to host process values."""
    params = inspect.signature(factory).parameters
    disabled = {key: "" for key in unused if key in params}
    client = factory(**options, **disabled)
    for key in disabled:
        if getattr(client, key, None) == "":
            setattr(client, key, None)
    # Some SDK releases merge implicit headers even with explicit credentials.
    if hasattr(client, "_custom_headers"):
        client._custom_headers = dict(options["default_headers"])
    return client


def strip_sentinel(http: Any, header: str, value: str, *, asynchronous: bool) -> None:
    """Strip only our own auth placeholder, including on gateway redirects."""
    hooks = getattr(http, "event_hooks", None)
    if not isinstance(hooks, dict):
        return
    requests = hooks.setdefault("request", [])
    marker = (header, value)
    if any(getattr(fn, "_hermes_strip", None) == marker for fn in requests):
        return

    def strip(request: Any) -> None:
        if request.headers.get(header) == value:
            del request.headers[header]
        elif hasattr(request.headers, "get_list"):
            values = request.headers.get_list(header)
            if value in values:
                del request.headers[header]
                request.headers.update([(header, item) for item in values if item != value])

    async def astrip(request: Any) -> None:
        strip(request)

    hook = astrip if asynchronous else strip
    setattr(hook, "_hermes_strip", marker)
    requests.append(hook)


def _close(resource: Any) -> None:
    if resource is not None:
        with contextlib.suppress(Exception):
            resource.close()


async def _aclose(resource: Any) -> None:
    if resource is not None:
        with contextlib.suppress(Exception):
            close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result


class _Stopped(InterruptedError):
    """The caller's token woke a pending SDK operation."""


@contextlib.asynccontextmanager
async def _interruptible(token: InterruptToken | None) -> AsyncIterator[None]:
    if token is None:
        yield
        return
    # Wake a blocked socket read without a polling task. A late notification
    # only touches this exited scope, never the next request on the same task.
    loop = asyncio.get_running_loop()
    stop = asyncio.timeout(None)

    def interrupt() -> None:
        with contextlib.suppress(RuntimeError):
            stop.reschedule(loop.time())

    try:
        async with stop:
            unregister = token.register_callback(lambda: loop.call_soon_threadsafe(interrupt))
            try:
                if token.is_set():
                    raise _Stopped("Model request interrupted")
                yield
            finally:
                unregister()
    except TimeoutError as exc:
        if stop.expired():
            raise _Stopped("Model request interrupted") from exc
        raise


@dataclass(slots=True)
class Stream:
    """One parser shared by the blocking and asynchronous SDK iterators."""

    label: str
    callbacks: StreamCallbacks
    stale_timeout: float
    feed: Callable[[Any], None]
    finish: Callable[[bool], LLMResponse]

    def interrupted(self) -> bool:
        check = self.callbacks.is_interrupted
        return bool(check is not None and check())

    def check_gap(self, last: float) -> float:
        now = time.monotonic()
        if self.stale_timeout > 0 and now - last > self.stale_timeout:
            raise StreamStallError(
                f"{self.label} stream stalled for {now - last:.1f}s (limit {self.stale_timeout:.0f}s)"
            )
        return now

    def consume(self, raw: Any) -> LLMResponse:
        last = time.monotonic()
        try:
            for event in raw:
                last = self.check_gap(last)
                if self.interrupted():
                    break
                self.feed(event)
        finally:
            _close(raw)
        return self._finalize(self.interrupted())

    def _finalize(self, stopped: bool) -> LLMResponse:
        result = self.finish(stopped)
        if stopped:
            result.finish_reason = "interrupted"
            result.tool_calls.clear()
        return result

    async def aconsume(self, raw: Any, token: InterruptToken | None) -> LLMResponse:
        last = time.monotonic()
        count = 0
        stopped = False
        try:
            async with _interruptible(token):
                async for event in raw:
                    last = self.check_gap(last)
                    if self.interrupted():
                        break
                    self.feed(event)
                    # Buffered SDK iterators can produce many events without suspending.
                    count += 1
                    if count % 64 == 0:
                        await asyncio.sleep(0)
        except _Stopped:
            # Preserve usage from already accepted chunks, but never dispatch
            # partial tool calls or turn a cancelled stream into a success.
            stopped = True
        finally:
            await _aclose(raw)
        return self._finalize(stopped or self.interrupted())


@dataclass(slots=True)
class Request:
    """A single wire request with distinct open-only and protocol recovery rules."""

    create: Callable[..., Any]
    kwargs: dict[str, Any]
    normalize: Callable[[Any], LLMResponse]
    stream: Stream | None = None
    open_fallback: Callable[[Exception], Request | None] | None = None
    recover: Callable[[Exception], Request | None] | None = None

    def _send_once(self) -> LLMResponse:
        try:
            raw = self.create(**self.kwargs)
        except Exception as exc:
            if self.open_fallback and (fallback := self.open_fallback(exc)):
                return fallback._send_once()
            raise
        return self.stream.consume(raw) if self.stream else self.normalize(raw)

    async def _asend_once(self, token: InterruptToken | None) -> LLMResponse:
        try:
            async with _interruptible(token):
                raw = self.create(**self.kwargs)
                # Google SDKs may return an async iterator directly or via an awaitable.
                if inspect.isawaitable(raw):
                    raw = await raw
        except Exception as exc:
            if self.open_fallback and (fallback := self.open_fallback(exc)):
                return await fallback._asend_once(token)
            raise
        return await self.stream.aconsume(raw, token) if self.stream else self.normalize(raw)

    def send(self) -> LLMResponse:
        try:
            return self._send_once()
        except Exception as exc:
            if self.recover and (retry := self.recover(exc)):
                return retry._send_once()
            raise

    async def asend(self, token: InterruptToken | None) -> LLMResponse:
        try:
            return await self._asend_once(token)
        except Exception as exc:
            if self.recover and (retry := self.recover(exc)):
                return await retry._asend_once(token)
            raise


@dataclass(slots=True)
class _AsyncHandles:
    client: Any
    http: Any
    parent: Any = None

    async def aclose(self) -> None:
        try:
            if self.http is not None:
                await _aclose(self.client)
        finally:
            # Google owns a paired sync client but leaves injected httpx clients open.
            _close(self.parent)
            if self.http is not None and not self.http.is_closed:
                await _aclose(self.http)


class SDKClient(LLMClient):
    """One lazy sync client plus independent async connections per event loop."""

    def __init__(
        self, sdk_client: Any, http_client: Any, async_sdk_client: Any, async_http_client: Any,
    ) -> None:
        self._lock = threading.Lock()
        self._sdk_client = sdk_client
        self._provided_http_client = http_client
        self._owned_http_client: Any = None
        self._provided_async_sdk = async_sdk_client
        self._provided_async_http = async_http_client
        self._async_handles: dict[asyncio.AbstractEventLoop, _AsyncHandles] = {}
        self._injected_sync = sdk_client is not None or http_client is not None
        self._injected_async = async_sdk_client is not None or async_http_client is not None

    def _endpoint(self) -> str:
        raise NotImplementedError

    def _make_sdk(self, http: Any, *, asynchronous: bool) -> Any:
        raise NotImplementedError

    def _make_http(self, *, asynchronous: bool) -> Any:
        return build_httpx_client(
            timeout=self._request_timeout, ssl_verify=self._ssl_verify, ca_bundle=self._ca_bundle,
            client_cert=self._client_cert, expected_base_url=self._endpoint(), _async=asynchronous,
        )

    def _get_sdk_client(self) -> Any:
        with self._lock:
            if self._sdk_client is None:
                if self._injected_async and not self._injected_sync:
                    raise RuntimeError("Synchronous calls require a sync transport when only an async transport was injected")
                if self._injected_sync and self._provided_http_client is None:
                    raise RuntimeError("Injected sync SDK client has been closed")
                http = self._provided_http_client
                if http is None:
                    http = self._owned_http_client = self._make_http(asynchronous=False)
                try:
                    self._sdk_client = self._make_sdk(http, asynchronous=False)
                except BaseException:
                    _close(self._owned_http_client)
                    self._owned_http_client = None
                    raise
            return self._sdk_client

    async def _get_async_sdk_client(self) -> Any:
        loop = asyncio.get_running_loop()
        owned_http = None
        retired = []
        try:
            with self._lock:
                if handles := self._async_handles.get(loop):
                    return handles.client
                if self._injected_async and self._async_handles:
                    raise RuntimeError("An injected async transport belongs to one event loop")
                # Hosts sometimes use a fresh asyncio.run for each turn. Never
                # route an HTTP connection to another loop or retain dead loops.
                for old in tuple(self._async_handles):
                    if old.is_closed():
                        retired.append(self._async_handles.pop(old))
                if self._provided_async_sdk is not None:
                    handles = _AsyncHandles(self._provided_async_sdk, None)
                else:
                    http = self._provided_async_http
                    if http is None:
                        http = owned_http = self._make_http(asynchronous=True)
                    sdk = self._make_sdk(http, asynchronous=True)
                    if self.api_mode == "google_genai":
                        handles = _AsyncHandles(sdk.aio, owned_http, sdk)
                    else:
                        handles = _AsyncHandles(sdk, owned_http)
                self._async_handles[loop] = handles
                return handles.client
        except BaseException:
            await _aclose(owned_http)
            raise
        finally:
            for old_handles in retired:
                await old_handles.aclose()

    def warmup(self) -> None:
        """Load sync SDK dependencies and initialize the client without a model call."""
        self._get_sdk_client()

    async def awarmup(self) -> None:
        """Prepare the SDK on the worker loop without sending a request."""
        if self._injected_sync and not self._injected_async:
            self.warmup()
        else:
            await self._get_async_sdk_client()

    def _request(self, client: Any, messages: list[dict[str, Any]], **options: Any) -> tuple[Request, dict[str, str]]:
        aliases = tool_name_aliases(options["tools"])
        callbacks = resolve_callbacks(
            options.pop("callbacks"), on_text_delta=options.pop("on_text_delta"),
            on_thinking_delta=options.pop("on_thinking_delta"), on_first_delta=options.pop("on_first_delta"),
            on_tool_call_start=options.pop("on_tool_call_start"), is_interrupted=options.pop("is_interrupted"),
            tool_aliases=aliases,
        )
        options["model"] = options["model"] or self._model
        if options["extra_headers"]:
            options["extra_headers"] = sdk_headers(options["extra_headers"])
        reasoning = options["reasoning"]
        effort = options["reasoning_effort"] or (
            reasoning.get("effort") if isinstance(reasoning, dict)
            else (reasoning if isinstance(reasoning, str) else self._reasoning_effort)
        )
        configured = options.pop("stream_stale_timeout")
        timeout = configured if configured is not None else self._stream_stale_timeout
        stale = resolve_stream_stale_timeout(options["model"], timeout, reasoning_effort=effort)
        return self._prepare(client, messages, callbacks, stale, timeout, **options), aliases

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning: dict[str, Any] | str | None = None,
        reasoning_effort: str | None = None,
        service_tier: str | None = None,
        stream: bool = True,
        on_text_delta: Callable[[str], None] | None = None,
        on_thinking_delta: Callable[[str], None] | None = None,
        on_tool_call_start: Callable[[str], None] | None = None,
        on_first_delta: Callable[[], None] | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        callbacks: StreamCallbacks | None = None,
        prompt_cache: bool = True,
        cache_ttl: str = "5m",
        static_system_prefix: str | None = None,
        session_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float | None = None,
        stream_stale_timeout: float | None = None,
    ) -> LLMResponse:
        request, aliases = self._request(
            self._get_sdk_client(),
            messages,
            tools=tools,
            tool_choice=tool_choice,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            reasoning=reasoning,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
            stream=stream,
            on_text_delta=on_text_delta,
            on_thinking_delta=on_thinking_delta,
            on_tool_call_start=on_tool_call_start,
            on_first_delta=on_first_delta,
            is_interrupted=is_interrupted,
            callbacks=callbacks,
            prompt_cache=prompt_cache,
            cache_ttl=cache_ttl,
            static_system_prefix=static_system_prefix,
            session_id=session_id,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout,
            stream_stale_timeout=stream_stale_timeout,
        )
        return restore_tool_names(request.send(), aliases)

    async def _acomplete_request(self, messages: list[dict[str, Any]], **options: Any) -> LLMResponse:
        # A sync-only injection or a custom complete() must never fall through to
        # a network SDK client, even if that SDK is installed.
        if (
            (self._injected_sync and not self._injected_async)
            or getattr(self.complete, "__func__", None) is not SDKClient.complete
            or (not self._injected_async and getattr(self._get_sdk_client, "__func__", None) is not SDKClient._get_sdk_client)
        ):
            return await super()._acomplete_request(messages, **options)
        client = await self._get_async_sdk_client()
        request, aliases = self._request(client, messages, **options)
        check = options["is_interrupted"]
        if check is None:
            check = getattr(options["callbacks"], "is_interrupted", None)
        token = getattr(check, "__self__", None)
        if not isinstance(token, InterruptToken) or getattr(check, "__func__", None) not in (
            InterruptToken.is_set, InterruptToken.is_interrupted,
        ):
            token = None
        result = await request.asend(token)
        return restore_tool_names(result, aliases)

    def _detach(self) -> dict[asyncio.AbstractEventLoop, _AsyncHandles]:
        with self._lock:
            sdk, http = self._sdk_client, self._owned_http_client
            self._sdk_client = self._owned_http_client = None
            resources, self._async_handles = self._async_handles, {}
        _close(sdk)
        _close(http)
        return resources

    def close(self) -> None:
        for loop, handles in self._detach().items():
            if loop.is_running():
                safe_schedule_threadsafe(handles.aclose(), loop)
            else:
                from hermes_core.runtime.async_utils import run_async_in_sync

                run_async_in_sync(handles.aclose())

    async def aclose(self) -> None:
        current = asyncio.get_running_loop()
        for loop, handles in self._detach().items():
            if loop is current or not loop.is_running():
                await handles.aclose()
            elif future := safe_schedule_threadsafe(handles.aclose(), loop):
                await asyncio.wrap_future(future)
