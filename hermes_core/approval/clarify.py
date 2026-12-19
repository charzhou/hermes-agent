"""Headless ``ClarifyGate`` invoking a caller-injected ``ClarifyHandler``."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from hermes_core.events import EventCallback, EventType, StreamEvent
from hermes_core.runtime.async_utils import aresolve_maybe_awaitable, resolve_maybe_awaitable
from hermes_core.runtime.protocols import ClarifyHandler, ClarifyRequest, ClarifyResponse

logger = logging.getLogger(__name__)
MAX_CHOICES, MAX_QUESTIONS, MAX_CHOICE_CHARS = 4, 5, 8000
RECOMMENDED_LABEL = "(Recommended)"
_UNAVAILABLE = "Clarify is unavailable in this headless context: no ClarifyHandler is configured."

ClarifyOutcome = Literal["submitted", "cancelled", "unavailable", "invalid", "error"]
ClarifyCallable = Callable[[ClarifyRequest], ClarifyResponse | str | None | Awaitable[ClarifyResponse | str | None]]
_UNSET: Any = object()


def mark_recommended(choices: Sequence[str]) -> tuple[str, ...]:
    items = [str(c).strip() for c in choices if str(c).strip()]
    return (f"{items[0]} {RECOMMENDED_LABEL}", *items[1:]) if len(items) >= 2 and items[0] == strip_recommended(items[0]) else tuple(items)


def strip_recommended(text: str) -> str:
    s = str(text).strip()
    return s[: -len(RECOMMENDED_LABEL)].strip() if s.casefold().endswith(RECOMMENDED_LABEL.casefold()) else s


@dataclass(frozen=True, slots=True)
class ClarifyResult:
    answered: bool
    outcome: ClarifyOutcome
    response: ClarifyResponse | None = None
    message: str | None = None

    @property
    def answer(self) -> str: return self.response.answer if self.response is not None else ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"answered": self.answered, "outcome": self.outcome}
        if self.response is not None:
            out["answer"] = self.response.answer
            if self.response.selected_choice is not None:
                out["selected_choice"] = self.response.selected_choice
            if self.response.cancelled:
                out["cancelled"] = True
            if self.response.metadata:
                out["metadata"] = dict(self.response.metadata)
        if self.message:
            out["message"] = self.message
        return out


def _validate_req(question: str | ClarifyRequest, *, choices: Sequence[str], default: str | None, session_id: str, tool_call_id: str, metadata: Mapping[str, Any] | None) -> tuple[ClarifyRequest | None, str | None]:
    if isinstance(question, ClarifyRequest):
        q, rc, df, sid, tcid, meta = question.question.strip(), question.choices, question.default, session_id or question.session_id, tool_call_id or question.tool_call_id, {**question.metadata, **(dict(metadata) if metadata else {})}
    else:
        q, rc, df, sid, tcid, meta = str(question or "").strip(), tuple(choices), default, session_id, tool_call_id, dict(metadata) if metadata else {}
    if not q:
        return None, "Clarify question must be non-empty text."
    cleaned: list[str] = []
    if rc:
        for i, raw in enumerate(rc):
            if not isinstance(raw, str):
                return None, f"choices[{i}] must be a string."
            if len(item := raw.strip()) > MAX_CHOICE_CHARS:
                return None, f"choices[{i}] exceeds {MAX_CHOICE_CHARS} chars."
            if item:
                cleaned.append(item)
        if not cleaned:
            return None, "choices contained only blank entries."
        cleaned = cleaned[:MAX_CHOICES]
    return ClarifyRequest(question=q, choices=tuple(cleaned), default=df, session_id=sid, tool_call_id=tcid, metadata=meta), None


def _norm_resp(raw: Any) -> ClarifyResult:
    if raw is None:
        return ClarifyResult(False, "cancelled", ClarifyResponse(answer="", cancelled=True), "Clarification cancelled.")
    if isinstance(raw, str):
        c = strip_recommended(raw)
        return ClarifyResult(True, "submitted", ClarifyResponse(answer=c)) if c else ClarifyResult(False, "cancelled", ClarifyResponse(answer="", cancelled=True), "Empty response.")
    if isinstance(raw, ClarifyResponse):
        if raw.cancelled:
            return ClarifyResult(False, "cancelled", raw, "Clarification cancelled by handler.")
        ans, ch = strip_recommended(raw.answer), (strip_recommended(raw.selected_choice) if raw.selected_choice is not None else None)
        ok = bool(ans or ch)
        return ClarifyResult(ok, "submitted" if ok else "cancelled", ClarifyResponse(ans, ch, False, dict(raw.metadata)), None if ok else "Empty response.")
    return ClarifyResult(False, "error", None, f"Unsupported ClarifyHandler response type: {type(raw).__name__}.")


def _unpack(i: int, item: Mapping[str, Any] | ClarifyRequest) -> tuple[ClarifyRequest | str, tuple[str, ...], str | None, dict[str, Any] | None, str, list[str] | None] | dict[str, Any]:
    if isinstance(item, ClarifyRequest):
        return item, (), None, None, item.question, list(item.choices) or None
    if not isinstance(item, Mapping):
        return {"error": f"questions[{i}] must be an object or ClarifyRequest.", "outcome": "invalid"}
    if (rc := item.get("choices")) is not None and not isinstance(rc, (list, tuple)):
        return {"error": f"questions[{i}].choices must be a list of strings.", "outcome": "invalid"}
    meta = {"multi_select": bool(item.get("multi_select"))} if item.get("multi_select") else None
    qt = str(item.get("question") or "").strip()
    qc = [str(c).strip() for c in rc if str(c).strip()][:MAX_CHOICES] if rc else None
    return str(item.get("question") or ""), tuple(rc) if rc is not None else (), item.get("default"), meta, qt, qc


def _record_step(res: ClarifyResult, q_text: str, q_choices: list[str] | None, idx: int, overall: str, notice: str | None) -> tuple[dict[str, Any] | None, dict[str, Any], str, str | None]:
    if res.outcome == "invalid":
        return {"error": res.message or f"Invalid question at index {idx}.", "outcome": "invalid"}, {}, overall, notice
    if res.outcome in ("error", "unavailable") or (res.outcome == "cancelled" and overall == "submitted"):
        overall, notice = res.outcome, res.message
    entry = {"question": q_text, "choices_offered": q_choices, "status": "answered" if res.answered else ("skipped" if res.outcome == "cancelled" else "unanswered"), "user_response": res.answer if res.answered else None}
    return None, entry, overall, notice


class ClarifyGate:
    """Headless clarification gate delegating to a caller-injected ``ClarifyHandler``."""

    def __init__(self, handler: ClarifyHandler | ClarifyCallable | None = None, *, event_callback: EventCallback | None = None, handler_timeout: float | None = None) -> None:
        self._lock = threading.RLock()
        self._handler, self._event_callback, self._handler_timeout = handler, event_callback, handler_timeout

    @property
    def handler(self) -> ClarifyHandler | ClarifyCallable | None:
        with self._lock:
            return self._handler

    @property
    def is_available(self) -> bool:
        with self._lock:
            return self._handler is not None

    def reconfigure(
        self,
        *,
        handler: ClarifyHandler | ClarifyCallable | None = _UNSET,
        event_callback: EventCallback | None = _UNSET,
    ) -> None:
        """Atomically hot-swap the ``ClarifyHandler`` or event callback under lock."""
        with self._lock:
            if handler is not _UNSET:
                self._handler = handler
            if event_callback is not _UNSET:
                self._event_callback = event_callback

    def _emit(self, cb: EventCallback | None, req: ClarifyRequest) -> None:
        if cb is not None:
            try:
                cb(StreamEvent(type=EventType.CLARIFY_REQUIRED, session_id=req.session_id, tool_name="clarify", tool_call_id=req.tool_call_id, data={"question": req.question, "choices": list(req.choices), "default": req.default}))
            except Exception:
                logger.debug("Clarify event callback raised; continuing", exc_info=True)

    def _call(self, h: ClarifyHandler | ClarifyCallable, req: ClarifyRequest) -> Any:
        if hasattr(h, "clarify") and callable(h.clarify):
            return h.clarify(req)
        if callable(h):
            return h(req)
        raise TypeError(f"ClarifyHandler must expose .clarify(request) or be callable, got {type(h).__name__}")

    def ask(self, question: str | ClarifyRequest, *, choices: Sequence[str] = (), default: str | None = None, session_id: str = "", tool_call_id: str = "", metadata: Mapping[str, Any] | None = None) -> ClarifyResult:
        req, err = _validate_req(question, choices=choices, default=default, session_id=session_id, tool_call_id=tool_call_id, metadata=metadata)
        if err or req is None:
            return ClarifyResult(False, "invalid", None, err)
        with self._lock:
            h, cb = self._handler, self._event_callback
        if h is None:
            return ClarifyResult(False, "unavailable", None, _UNAVAILABLE)
        self._emit(cb, req)
        try:
            return _norm_resp(resolve_maybe_awaitable(self._call(h, req), timeout=self._handler_timeout))
        except Exception as exc:
            return ClarifyResult(False, "error", None, f"ClarifyHandler failed ({type(exc).__name__}: {exc}).")

    async def aask(self, question: str | ClarifyRequest, *, choices: Sequence[str] = (), default: str | None = None, session_id: str = "", tool_call_id: str = "", metadata: Mapping[str, Any] | None = None) -> ClarifyResult:
        req, err = _validate_req(question, choices=choices, default=default, session_id=session_id, tool_call_id=tool_call_id, metadata=metadata)
        if err or req is None:
            return ClarifyResult(False, "invalid", None, err)
        with self._lock:
            h, cb = self._handler, self._event_callback
        if h is None:
            return ClarifyResult(False, "unavailable", None, _UNAVAILABLE)
        self._emit(cb, req)
        try:
            coro = aresolve_maybe_awaitable(self._call(h, req))
            return _norm_resp(await asyncio.wait_for(coro, timeout=self._handler_timeout) if self._handler_timeout is not None else await coro)
        except Exception as exc:
            return ClarifyResult(False, "error", None, f"ClarifyHandler failed ({type(exc).__name__}: {exc}).")

    clarify, aclarify = ask, aask

    def _batch_err(self, qs: Sequence[Mapping[str, Any] | ClarifyRequest]) -> dict[str, Any] | None:
        if not isinstance(qs, Sequence) or isinstance(qs, (str, bytes)) or not qs:
            return {"error": "questions must be a non-empty array of question objects.", "outcome": "invalid"}
        if len(qs) > MAX_QUESTIONS:
            return {"error": f"questions supports at most {MAX_QUESTIONS} items.", "outcome": "invalid"}
        return {"error": _UNAVAILABLE, "outcome": "unavailable", "responses": []} if not self.is_available else None

    def ask_batch(self, questions: Sequence[Mapping[str, Any] | ClarifyRequest], *, session_id: str = "", tool_call_id: str = "") -> dict[str, Any]:
        if (err := self._batch_err(questions)) is not None:
            return err
        out, overall, notice = [], "submitted", None
        for i, item in enumerate(questions):
            if isinstance(u := _unpack(i, item), dict):
                return u
            res = self.ask(u[0], choices=u[1], default=u[2], session_id=session_id, tool_call_id=tool_call_id, metadata=u[3])
            bad, entry, overall, notice = _record_step(res, u[4], u[5], i, overall, notice)
            if bad is not None:
                return bad
            out.append(entry)
        return {"responses": out, "outcome": overall, **({"notice": notice} if notice else {})}

    async def aask_batch(self, questions: Sequence[Mapping[str, Any] | ClarifyRequest], *, session_id: str = "", tool_call_id: str = "") -> dict[str, Any]:
        if (err := self._batch_err(questions)) is not None:
            return err
        out, overall, notice = [], "submitted", None
        for i, item in enumerate(questions):
            if isinstance(u := _unpack(i, item), dict):
                return u
            res = await self.aask(u[0], choices=u[1], default=u[2], session_id=session_id, tool_call_id=tool_call_id, metadata=u[3])
            bad, entry, overall, notice = _record_step(res, u[4], u[5], i, overall, notice)
            if bad is not None:
                return bad
            out.append(entry)
        return {"responses": out, "outcome": overall, **({"notice": notice} if notice else {})}


__all__ = ["ClarifyCallable", "ClarifyGate", "ClarifyOutcome", "ClarifyResult", "MAX_CHOICES", "MAX_CHOICE_CHARS", "MAX_QUESTIONS", "RECOMMENDED_LABEL", "mark_recommended", "strip_recommended"]
