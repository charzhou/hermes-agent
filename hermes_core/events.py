"""Typed streaming and lifecycle events emitted by ``hermes-core``."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "EventCallback",
    "EventType",
    "StreamEvent",
]


class EventType(StrEnum):
    """Canonical lifecycle and streaming event kinds."""

    TURN_START = "turn_start"
    ITERATION_START = "iteration_start"
    TEXT_DELTA = "text_delta"
    THINKING_DELTA = "thinking_delta"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_END = "tool_call_end"
    TOOL_PROGRESS = "tool_progress"
    APPROVAL_REQUIRED = "approval_required"
    CLARIFY_REQUIRED = "clarify_required"
    COMPRESSION_START = "compression_start"
    COMPRESSION_END = "compression_end"
    SUBAGENT_START = "subagent_start"
    SUBAGENT_END = "subagent_end"
    STATUS = "status"
    USAGE = "usage"
    TURN_END = "turn_end"
    ERROR = "error"


@dataclass(frozen=True)
class StreamEvent:
    """Immutable event emitted throughout an agent turn."""

    type: EventType
    session_id: str = ""
    turn_id: str = ""
    iteration: int = 0
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        event_type = self.type if isinstance(self.type, EventType) else EventType(str(self.type))
        object.__setattr__(self, "type", event_type)
        object.__setattr__(self, "data", dict(self.data) if self.data else {})
        if self.usage is not None:
            object.__setattr__(self, "usage", dict(self.usage))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this event to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "type": self.type.value,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "iteration": self.iteration,
            "timestamp": self.timestamp,
        }
        if self.data:
            payload["data"] = dict(self.data)
        if self.text is not None:
            payload["text"] = self.text
        if self.tool_name is not None:
            payload["tool_name"] = self.tool_name
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.usage is not None:
            payload["usage"] = dict(self.usage)
        if self.error is not None:
            payload["error"] = self.error
        return payload


EventCallback = Callable[[StreamEvent], Any]
