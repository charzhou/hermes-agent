"""``clarify`` tool wired strictly to ``ctx.clarify_gate`` / ``ctx.clarify_handler``.

Zero CLI stdin/curses prompts, zero gateway polling queues, zero module-global state.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from hermes_core.approval.clarify import (
    MAX_CHOICES,
    MAX_QUESTIONS,
    ClarifyGate,
    mark_recommended,
    strip_recommended,
)
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

CLARIFY_SCHEMA: dict[str, Any] = {
    "name": "clarify",
    "description": (
        "Ask the user one or more concise clarifying questions when requirements are "
        "genuinely ambiguous or a consequential choice cannot be inferred from context. "
        "Provide either a single 'question' (with optional up to 4 'choices') or a "
        "'questions' array of up to 5 structured questions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "A single clarifying question to present to the user.",
            },
            "choices": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": MAX_CHOICES,
                "description": (
                    f"Optional list of up to {MAX_CHOICES} concise answer options "
                    "(put the recommended option first; users can still provide custom input)."
                ),
            },
            "default": {
                "type": "string",
                "description": "Optional default answer if the user accepts the recommendation.",
            },
            "questions": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_QUESTIONS,
                "description": (
                    f"Batch of up to {MAX_QUESTIONS} structured questions to ask in one turn."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Question text.",
                        },
                        "choices": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": MAX_CHOICES,
                            "description": f"Optional up to {MAX_CHOICES} choices.",
                        },
                        "default": {
                            "type": "string",
                            "description": "Optional default option.",
                        },
                        "multi_select": {
                            "type": "boolean",
                            "description": "Whether multiple choices may be selected.",
                        },
                    },
                    "required": ["question"],
                },
            },
        },
        "required": [],
    },
}


def check_clarify_requirements(ctx: Optional[ToolExecutionContext] = None) -> bool:
    """Available when schema is resolved standalone or a clarify gate/handler is injected."""
    if ctx is None:
        return True
    if ctx.clarify_gate is not None:
        return bool(getattr(ctx.clarify_gate, "is_available", True))
    return ctx.clarify_handler is not None


def _resolve_gate(ctx: Optional[ToolExecutionContext]) -> ClarifyGate:
    if ctx is not None:
        if isinstance(ctx.clarify_gate, ClarifyGate):
            return ctx.clarify_gate
        if ctx.clarify_gate is not None and hasattr(ctx.clarify_gate, "ask"):
            return ctx.clarify_gate  # type: ignore[return-value]
        if ctx.clarify_handler is not None:
            return ClarifyGate(handler=ctx.clarify_handler)
    return ClarifyGate(handler=None)


def clarify_tool(
    args: dict[str, Any],
    ctx: Optional[ToolExecutionContext] = None,
) -> str:
    """Ask one or a batch of clarifying questions via the injected clarify gate/handler."""
    gate = _resolve_gate(ctx)
    session_id = ctx.session_id if ctx is not None else ""
    tool_call_id = ctx.tool_call_id if ctx is not None else ""

    questions = args.get("questions")
    question = args.get("question")

    if questions is not None and question is not None:
        return tool_error(
            "Provide either 'question' (single) or 'questions' (batch), not both."
        )

    if questions is not None:
        if not isinstance(questions, list) or not questions:
            return tool_error("'questions' must be a non-empty list of question objects.")
        if len(questions) > MAX_QUESTIONS:
            return tool_error(f"'questions' supports at most {MAX_QUESTIONS} items.")

        normalized_batch: list[dict[str, Any]] = []
        for idx, item in enumerate(questions):
            if not isinstance(item, dict):
                return tool_error(f"questions[{idx}] must be an object.")
            q_text = str(item.get("question") or "").strip()
            if not q_text:
                return tool_error(f"questions[{idx}].question must be non-empty.")
            entry: dict[str, Any] = {"question": q_text}
            raw_choices = item.get("choices")
            if raw_choices is not None:
                if not isinstance(raw_choices, list):
                    return tool_error(f"questions[{idx}].choices must be a list of strings.")
                entry["choices"] = list(mark_recommended([str(c) for c in raw_choices]))
            if item.get("default") is not None:
                entry["default"] = str(item["default"])
            if item.get("multi_select"):
                entry["multi_select"] = True
            normalized_batch.append(entry)

        payload = gate.ask_batch(
            normalized_batch,
            session_id=session_id,
            tool_call_id=tool_call_id,
        )
        return json.dumps(payload, ensure_ascii=False)

    if not isinstance(question, str) or not question.strip():
        return tool_error("Provide a non-empty 'question' or a 'questions' list.")

    raw_choices = args.get("choices")
    choices: tuple[str, ...] = ()
    if raw_choices is not None:
        if not isinstance(raw_choices, list):
            return tool_error("'choices' must be a list of strings.")
        choices = mark_recommended([str(c) for c in raw_choices])

    default_val = args.get("default")
    default_str = str(default_val) if default_val is not None else None

    res = gate.ask(
        question.strip(),
        choices=choices,
        default=default_str,
        session_id=session_id,
        tool_call_id=tool_call_id,
    )
    payload = res.to_dict()
    if res.outcome in ("unavailable", "invalid", "error") and "error" not in payload:
        payload["error"] = res.message or f"Clarify failed ({res.outcome})."
    return json.dumps(payload, ensure_ascii=False)


def register_clarify_tool(registry: ToolRegistry) -> None:
    """Register the ``clarify`` tool into *registry*."""
    registry.register(
        name="clarify",
        toolset="clarify",
        schema=CLARIFY_SCHEMA,
        handler=clarify_tool,
        check_fn=check_clarify_requirements,
        description="Ask the user structured clarifying questions via ClarifyHandler",
        is_builtin=True,
        deferrable=False,
    )


__all__ = [
    "CLARIFY_SCHEMA",
    "MAX_CHOICES",
    "MAX_QUESTIONS",
    "check_clarify_requirements",
    "clarify_tool",
    "mark_recommended",
    "register_clarify_tool",
    "strip_recommended",
]
