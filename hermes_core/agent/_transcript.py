"""An append-only index over the last *private*, successfully committed history.

Only index ordinary, detached JSON trees. Callers, callbacks and model clients
always receive independent containers. Request-specific tools, model routing
and provider transformations are applied after reading this index.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hermes_core.agent.context_engine import DefaultContextEngine
from hermes_core.agent.message_flow import (
    _already_paired,
    _is_text_row,
    _snapshot_history,
    _wire_messages,
    clone_message_for_send,
    repair_message_sequence,
)
from hermes_core.providers.metadata import _estimate_text_batch, estimate_messages_tokens_rough

if TYPE_CHECKING:
    from hermes_core.agent.core import AIAgent

Rows = list[dict[str, Any]]
_MIN_ROWS = 32


def _independent_rows(rows: Rows) -> bool:
    """Reject custom objects, cycles, and shared mutable subtrees (deepcopy semantics)."""
    seen = set()
    stack = list(rows)
    while stack:
        item = stack.pop()
        kind = type(item)
        if item is None or kind is str or kind is int or kind is float or kind is bool:
            continue
        if id(item) in seen:
            return False
        seen.add(id(item))
        if kind is list:
            stack.extend(item)
        elif kind is dict and all(type(key) is str for key in item):
            stack.extend(item.values())
        else:
            return False
    return True


def _add_call_ids(ids: set[str], messages: Sequence[Mapping[str, Any]]) -> None:
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        for tc in msg.get("tool_calls") or ():
            if isinstance(tc, Mapping):
                for key in ("id", "call_id"):
                    val = tc.get(key)
                    if isinstance(val, str) and val:
                        ids.add(val)
        tid = msg.get("tool_call_id")
        if isinstance(tid, str) and tid:
            ids.add(tid)


@dataclass(slots=True)
class TranscriptIndex:
    history: Rows
    wire: Rows = field(default_factory=list)
    ids: set[str] = field(default_factory=set)
    tokens: int = 0
    flat: bool = True

    def extend(self, prompt: str) -> bool:
        """Validate only new rows. A committed turn must end at an assistant boundary."""
        start = len(self.wire)
        new = self.history[start:]
        if not new or type(new[-1]) is not dict or new[-1].get("role") != "assistant":
            return False
        plain_tokens = _estimate_text_batch(new)
        if plain_tokens is None and not _independent_rows(new):
            return False
        if any(type(row) is not dict for row in new):
            return False
        if prompt and self.history[0] != {"role": "system", "content": prompt}:
            return False
        if start and new[0].get("role") != "user":
            return False
        first = 1 if prompt and not start else 0
        if any(m.get("role") == "system" for m in new[first:]):
            return False
        # Verify aliases and multi-call blocks with the ordered repair passes.
        # A mutation is a cache miss, never repair a private snapshot in place.
        if not _already_paired(new) and repair_message_sequence(clone_message_for_send(new)):
            return False
        if plain_tokens is not None:
            if len({id(row) for row in new}) != len(new):
                return False
            self.tokens += plain_tokens
            self.wire.extend(new)
            return True
        self.tokens += estimate_messages_tokens_rough(new)
        _add_call_ids(self.ids, new)
        for original, wire in zip(new, _wire_messages(new), strict=True):
            # Plain messages can back both private views. Nested objects and
            # internal fields require a separately normalized wire template.
            if _is_text_row(original) and wire == original:
                self.wire.append(original)
            else:
                self.wire.append(wire)
                self.flat = False
        return True

    def detach(self, rows: Rows) -> Rows:
        return [m.copy() for m in rows] if self.flat else clone_message_for_send(rows)

    def prepare(self, messages: Rows) -> Rows:
        return self.detach(self.wire) + _wire_messages(messages[len(self.wire):])


def _standard_engine(agent: AIAgent) -> bool:
    engine = agent.context_engine
    return type(engine) is DefaultContextEngine and not any(
        name in vars(engine) for name in ("should_compress", "should_compress_info", "estimate_tokens", "prepare_messages")
    )


def load_history(
    agent: AIAgent, prompt: str, override: Sequence[Mapping[str, Any]] | None,
    state: dict[str, Any], *, asynchronous: bool,
) -> Rows:
    index, agent._transcript_index = agent._transcript_index, None
    if override is not None:
        clone = clone_message_for_send if asynchronous else copy.deepcopy
        history = [clone(dict(m)) for m in override if isinstance(m, Mapping)]
    else:
        if index is not None and index.history is agent._history and _standard_engine(agent):
            try:
                reusable = index.extend(prompt)
            except (ValueError, TypeError, RecursionError, OverflowError):
                # Unusual legacy data still follows the original normalization path.
                reusable = False
            if reusable:
                state["prefix"] = index
                return index.detach(index.history)
        history = clone_message_for_send(agent._history) if asynchronous else _snapshot_history(agent._history)
    messages = [{"role": "system", "content": prompt}] if prompt else []
    messages.extend(m for m in history if m.get("role") != "system")
    repair_message_sequence(messages)
    return messages


def commit_history(agent: AIAgent, messages: Rows, state: dict[str, Any], clone: Callable[[Rows], Rows]) -> None:
    """Publish the completed suffix under the agent's state lock."""
    prefix: TranscriptIndex | None = state.get("prefix")
    if prefix is not None:
        history = prefix.history + clone(messages[len(prefix.history):])
        prefix.history = history
    else:
        history = clone(messages)
    agent._history = history
    if (len(history) >= _MIN_ROWS and not agent._persistence_errors and not agent._using_fallback
            and not agent._closed and _standard_engine(agent)):
        agent._transcript_index = prefix if prefix is not None else TranscriptIndex(history)


def should_compress(agent: AIAgent, messages: Rows, state: dict[str, Any]) -> bool:
    engine = agent.context_engine
    prefix: TranscriptIndex | None = state.get("prefix")
    if prefix is None:
        return engine.should_compress(messages=messages)
    if not engine.enabled:
        return False
    rough = prefix.tokens + engine.estimate_tokens(messages[len(prefix.history):])
    return engine.should_compress(prompt_tokens=max(rough, engine.last_prompt_tokens))


def prior_call_ids(messages: Rows, state: dict[str, Any]) -> set[str]:
    prefix: TranscriptIndex | None = state.get("prefix")
    ids = prefix.ids.copy() if prefix else set()
    _add_call_ids(ids, messages[len(prefix.history):] if prefix else messages)
    return ids
