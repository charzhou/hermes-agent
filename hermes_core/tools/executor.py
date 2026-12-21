"""Per-instance tool executor with argument coercion, validation, hooks, redaction, and bounding.

Handles both synchronous and asynchronous tool handlers cleanly via
``hermes_core.runtime.async_utils``, fires ``pre_tool_call`` / ``post_tool_call``
on the caller's ``HookRegistry`` (supporting both argument inspection/mutation
and fail-closed blocking), resolves Tool Search bridge calls transparently,
applies secret redaction, and bounds error payloads.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from hermes_core.runtime.async_utils import (
    acall_with_timeout,
    aresolve_maybe_awaitable,
    call_with_timeout,
)
from hermes_core.runtime.context import InterruptToken
from hermes_core.runtime.fast_json import fast_dumps, fast_loads
from hermes_core.runtime.redaction import redact_terminal_output, redact_text
from hermes_core.tools.registry import (
    MAX_TOOL_ERROR_CHARS,
    ToolEntry,
    ToolExecutionContext,
    ToolRegistry,
    _bound_error_text,
    _bound_json_error_result,
    _call_with_optional_ctx,
    tool_error,
)
from hermes_core.tools.schemas import (
    resolve_local_schema_ref,
    resolve_tool_definitions,
    unrename_tool_args,
)
from hermes_core.tools.tool_search import (
    SearchLedger,
    ToolSearchConfig,
    dispatch_tool_describe,
    dispatch_tool_search,
    is_bridge_tool,
    resolve_underlying_call,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument coercion (harvested from tools/arg_coercion.py, per-registry)
# ---------------------------------------------------------------------------


def _exact_integer(value: str) -> Optional[int]:
    try:
        d = Decimal(value.strip())
    except InvalidOperation:
        return None
    return int(d) if d.is_finite() and d == d.to_integral_value() else None


def _coerce_number(value: str, integer_only: bool = False) -> Any:
    try:
        return int(value.strip())
    except (ValueError, OverflowError):
        pass
    try:
        f = float(value)
    except (ValueError, OverflowError):
        return value
    if f != f or f in (float("inf"), float("-inf")):
        return value
    if f == int(f):
        exact = _exact_integer(value)
        if exact is not None:
            return exact
    return value if integer_only else f


def _coerce_boolean(value: str) -> Any:
    return {"true": True, "false": False}.get(value.strip().lower(), value)


def _coerce_json(value: str, expected_python_type: type) -> Any:
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return value
    return parsed if isinstance(parsed, expected_python_type) else value


_SCALAR_COERCERS = {
    "integer": lambda v: _coerce_number(v, integer_only=True),
    "number": _coerce_number,
    "boolean": _coerce_boolean,
    "array": lambda v: _coerce_json(v, list),
    "object": lambda v: _coerce_json(v, dict),
}


def _schema_allows_null(schema: Optional[dict[str, Any]]) -> bool:
    if not isinstance(schema, dict):
        return False
    schema_type = schema.get("type")
    if schema_type == "null" or (
        isinstance(schema_type, list) and "null" in schema_type
    ):
        return True
    if schema.get("nullable") is True:
        return True
    return any(
        isinstance(variants := schema.get(union_key), list)
        and any(isinstance(v, dict) and v.get("type") == "null" for v in variants)
        for union_key in ("anyOf", "oneOf")
    )


def _schema_accepts_string(
    schema: Any,
    root_schema: Any = None,
    seen_schema_ids: frozenset[int] = frozenset(),
) -> bool:
    return _schema_accepts_kind(schema, "string", root_schema, seen_schema_ids)


def _coerce_value(
    value: str,
    expected_type: Any,
    schema: Optional[dict[str, Any]] = None,
    *,
    root_schema: Any = None,
) -> Any:
    # If the schema explicitly permits strings (including nullable string or union
    # with string like ["string", "integer"] / anyOf[string, null]), preserve the
    # string intact so "null", "0123", "true", etc. are never silently corrupted!
    if expected_type == "string":
        return value
    if isinstance(expected_type, list) and "string" in expected_type:
        return value
    if schema is not None and _schema_accepts_string(schema, root_schema):
        return value

    if _schema_allows_null(schema) and value.strip().lower() == "null":
        return None
    if isinstance(expected_type, list):
        return next(
            (
                r
                for t in expected_type
                if (r := _coerce_value(value, t, schema=schema, root_schema=root_schema)) is not value
            ),
            value,
        )
    coercer = _SCALAR_COERCERS.get(expected_type)
    if coercer is not None:
        return coercer(value)
    return None if expected_type == "null" and value.strip().lower() == "null" else value


def _union_branch_types(schema: dict[str, Any], root_schema: Any) -> Any:
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if not isinstance(branches, list) or not branches:
            continue
        types: list[str] = []
        for branch in branches:
            branch_type = (
                resolve_local_schema_ref(branch, root_schema).get("type")
                if isinstance(branch, dict)
                else None
            )
            if not isinstance(branch_type, str) or branch_type == "string":
                return None
            types.append(branch_type)
        unique = list(dict.fromkeys(types))
        return unique[0] if len(unique) == 1 else unique
    return None


def _schema_accepts_kind(
    schema: Any,
    kind: str,
    root_schema: Any = None,
    seen_schema_ids: frozenset[int] = frozenset(),
) -> bool:
    if not isinstance(schema, dict) or id(schema) in seen_schema_ids:
        return False
    seen_schema_ids = seen_schema_ids | {id(schema)}
    if root_schema is None:
        root_schema = schema
    schema = resolve_local_schema_ref(schema, root_schema)
    t = schema.get("type")
    if t == kind or (isinstance(t, list) and kind in t):
        return True
    return any(
        isinstance(branches := schema.get(union_key), list)
        and any(
            _schema_accepts_kind(b, kind, root_schema, seen_schema_ids)
            for b in branches
        )
        for union_key in ("anyOf", "oneOf", "allOf")
    )


def _normalize_json_strings_for_schema(
    value: Any,
    schema: Any,
    root_schema: Any = None,
) -> Any:
    if not isinstance(schema, dict):
        return value
    if root_schema is None:
        root_schema = schema
    schema = resolve_local_schema_ref(schema, root_schema)

    if isinstance(value, str):
        if _schema_accepts_string(schema, root_schema):
            return value
        trimmed = value.strip()
        expects_array = _schema_accepts_kind(schema, "array", root_schema)
        expects_object = _schema_accepts_kind(schema, "object", root_schema)
        if not (
            (expects_array and trimmed.startswith("["))
            or (expects_object and trimmed.startswith("{"))
        ):
            return value
        try:
            parsed = json.loads(trimmed)
        except (ValueError, TypeError):
            return value
        if not (
            (isinstance(parsed, list) and expects_array)
            or (isinstance(parsed, dict) and expects_object)
        ):
            return value
        value = parsed

    if isinstance(value, list):
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            return value
        out = [
            _normalize_json_strings_for_schema(
                item, items_schema, root_schema=root_schema
            )
            for item in value
        ]
        return out if any(n is not o for n, o in zip(out, value)) else value

    if isinstance(value, dict):
        props = schema.get("properties")
        if not isinstance(props, dict):
            return value
        out = dict(value)
        for k, prop_schema in props.items():
            if k in value and isinstance(prop_schema, dict):
                out[k] = _normalize_json_strings_for_schema(
                    value[k], prop_schema, root_schema=root_schema
                )
        return out if any(out[k] is not v for k, v in value.items()) else value

    return value


@dataclass(frozen=True, slots=True)
class _PropCoercionSpec:
    prop_schema: dict[str, Any]
    expected: Any
    allows_null: bool
    needs_container_norm: bool


@dataclass(frozen=True, slots=True)
class _CoercionPlan:
    parameters: dict[str, Any]
    props: dict[str, _PropCoercionSpec]
    needs_unrename: bool


def _schema_needs_unrename(schema: Any, root: Any, seen: Optional[set[int]] = None) -> bool:
    from hermes_core.tools.schemas import _collect_branch_properties, _rename_property_keys

    if not isinstance(schema, dict):
        return False
    visited = seen if seen is not None else set()
    if id(schema) in visited:
        return False
    visited.add(id(schema))

    resolved = resolve_local_schema_ref(schema, root)
    if not isinstance(resolved, dict):
        return False
    props = _collect_branch_properties(resolved, root)
    if props:
        if _rename_property_keys(props, "<check>"):
            return True
        for sub in props.values():
            if isinstance(sub, dict) and _schema_needs_unrename(sub, root, visited):
                return True
    items = resolved.get("items")
    if isinstance(items, dict) and _schema_needs_unrename(items, root, visited):
        return True
    return False


def _container_schema_needs_norm(prop_schema: dict[str, Any], root: dict[str, Any]) -> bool:
    """True only when an array/object property may contain nested arrays/objects needing JSON-string normalization."""
    resolved = resolve_local_schema_ref(prop_schema, root)
    if not isinstance(resolved, dict):
        return False
    t = resolved.get("type")
    if t == "array":
        items = resolved.get("items")
        if not isinstance(items, dict):
            return False
        items_resolved = resolve_local_schema_ref(items, root)
        if not isinstance(items_resolved, dict):
            return False
        it = items_resolved.get("type")
        if it in ("string", "integer", "number", "boolean", "null"):
            return False
        return True
    if t == "object":
        return isinstance(resolved.get("properties"), dict)
    return True


def _compile_coercion_plan(schema: Optional[dict[str, Any]]) -> Optional[_CoercionPlan]:
    parameters = (schema or {}).get("parameters") or {}
    properties = parameters.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    specs: dict[str, _PropCoercionSpec] = {}
    for key, raw_prop in properties.items():
        if not isinstance(raw_prop, dict):
            continue
        prop_schema = resolve_local_schema_ref(raw_prop, parameters)
        expected = prop_schema.get("type") or _union_branch_types(prop_schema, parameters)
        allows_null = _schema_allows_null(prop_schema)
        needs_norm = (
            expected in ("array", "object")
            and _container_schema_needs_norm(prop_schema, parameters)
        )
        specs[key] = _PropCoercionSpec(
            prop_schema=prop_schema,
            expected=expected,
            allows_null=allows_null,
            needs_container_norm=needs_norm,
        )
    return _CoercionPlan(
        parameters=parameters,
        props=specs,
        needs_unrename=_schema_needs_unrename(parameters, parameters),
    )


def _coerce_with_plan(plan: _CoercionPlan, args: dict[str, Any]) -> dict[str, Any]:
    if plan.needs_unrename:
        try:
            args = unrename_tool_args(plan.parameters, args)
        except Exception:
            pass

    props = plan.props
    parameters = plan.parameters
    result: Optional[dict[str, Any]] = None

    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            continue
        expected = spec.expected
        is_container = isinstance(value, (list, tuple))

        if expected == "array" and value is not None and not is_container:
            if result is None:
                result = dict(args)
            if isinstance(value, str):
                coerced = _coerce_value(
                    value, expected, schema=spec.prop_schema, root_schema=parameters
                )
                result[key] = coerced if coerced is not value else [value]
            else:
                result[key] = [value]
            continue

        if not isinstance(value, str):
            if spec.needs_container_norm and (
                (expected == "array" and is_container)
                or (expected == "object" and isinstance(value, dict))
            ):
                normalized = _normalize_json_strings_for_schema(
                    value, spec.prop_schema, root_schema=parameters
                )
                if normalized is not value:
                    if result is None:
                        result = dict(args)
                    result[key] = normalized
            continue

        if not expected and not spec.allows_null:
            continue
        if expected == "string":
            continue
        coerced = _coerce_value(
            value, expected, schema=spec.prop_schema, root_schema=parameters
        )
        if coerced is not value:
            if result is None:
                result = dict(args)
            if isinstance(coerced, (list, tuple, dict)):
                coerced = _normalize_json_strings_for_schema(
                    coerced, spec.prop_schema, root_schema=parameters
                )
            result[key] = coerced
    return result if result is not None else args


def coerce_tool_args(
    registry: ToolRegistry,
    tool_name: str,
    args: dict[str, Any],
    *,
    entry: Optional[ToolEntry] = None,
) -> dict[str, Any]:
    """Coerce string-typed model arguments to the types declared in *registry*'s schema."""
    if not args or not isinstance(args, dict):
        return args

    resolved_entry = entry if entry is not None else registry.get(tool_name)
    if resolved_entry is not None:
        plan = resolved_entry._coercion_plan
        if plan is None:
            plan = _compile_coercion_plan(resolved_entry.schema)
            resolved_entry._coercion_plan = plan if plan is not None else False
        if not plan:
            return args
        return _coerce_with_plan(plan, args)

    schema = registry._get_schema_readonly(tool_name)
    plan = _compile_coercion_plan(schema)
    if plan is None:
        return args
    return _coerce_with_plan(plan, args)


# ---------------------------------------------------------------------------
# Argument validation (harvested from tools/arg_validation.py, per-registry)
# ---------------------------------------------------------------------------

_OPEN_ROOT_KEYWORDS = ("anyOf", "oneOf", "allOf", "$ref", "patternProperties")


def _closed_parameters(
    registry: ToolRegistry, entry: Optional[ToolEntry]
) -> Optional[dict[str, Any]]:
    if entry is None or not registry.is_builtin(entry):
        return None
    params = entry.schema.get("parameters")
    if (
        not isinstance(params, dict)
        or not isinstance(params.get("properties"), dict)
        or not params["properties"]
    ):
        return None
    if params.get("additionalProperties") or any(
        key in params for key in _OPEN_ROOT_KEYWORDS
    ):
        return None
    return params


def _served_parameters(
    entry: ToolEntry,
    params: dict[str, Any],
    ctx: Optional[ToolExecutionContext],
) -> Optional[dict[str, Any]]:
    override_fn = entry.dynamic_schema_overrides
    if override_fn is None:
        return params
    try:
        overrides = _call_with_optional_ctx(override_fn, ctx)
        live = overrides.get("parameters") if isinstance(overrides, dict) else None
    except Exception:
        logger.debug(
            "Dynamic schema unavailable for %s; skipping argument checks",
            entry.name,
            exc_info=True,
        )
        return None
    if not isinstance(live, dict):
        return params
    return {
        **live,
        "properties": {**params["properties"], **(live.get("properties") or {})},
    }


def _missing_and_unknown(
    entry: ToolEntry, params: dict[str, Any], args: dict[str, Any]
) -> tuple[list[str], list[str]]:
    unknown = [
        key
        for key in args
        if key not in params["properties"] and key not in entry.compat_args
    ]
    if any(key in entry.compat_args for key in args):
        return [], unknown
    missing = [
        key
        for key in params.get("required") or ()
        if key not in args and key not in entry.self_checked_args
    ]
    return missing, unknown


def _with_choices(key: str, properties: dict[str, Any]) -> str:
    spec = properties.get(key)
    choices = spec.get("enum") if isinstance(spec, dict) else None
    return f"{key} (one of: {', '.join(map(str, choices))})" if choices else key


def _closed_schema_refusal(
    registry: ToolRegistry,
    entry: Optional[ToolEntry],
    args: Any,
    ctx: Optional[ToolExecutionContext],
) -> Optional[str]:
    if entry is None or not isinstance(args, dict) or registry.is_builtin(entry):
        return None
    params = entry.schema.get("parameters")
    if not isinstance(params, dict):
        return None
    properties = params.get("properties", {})
    if (
        not isinstance(properties, dict)
        or params.get("additionalProperties") is not False
        or any(key in params for key in _OPEN_ROOT_KEYWORDS)
    ):
        return None
    unknown = [key for key in args if key not in properties]
    if unknown and entry.dynamic_schema_overrides is not None:
        served = _served_parameters(entry, {**params, "properties": properties}, ctx)
        if (
            served is None
            or served.get("additionalProperties", False) is not False
            or any(key in served for key in _OPEN_ROOT_KEYWORDS)
        ):
            return None
        properties = served["properties"]
        unknown = [key for key in unknown if key not in properties]
    if not unknown:
        return None
    valid = ", ".join(properties) or "none"
    unwrap = (
        ' Do not wrap the arguments in an "arguments" field (that shape is only for tool_call);'
        " pass each one at the top level."
        if "arguments" in unknown
        else ""
    )
    return tool_error(
        f"{', '.join(unknown)}: not a parameter of {entry.name}. The tool was NOT invoked. "
        f"Valid parameters: {valid}.{unwrap}"
    )


def check_tool_args(
    registry: ToolRegistry,
    entry: Optional[ToolEntry],
    args: Any,
    *,
    ctx: Optional[ToolExecutionContext] = None,
) -> tuple[Optional[str], list[str], str]:
    """Validate arguments against *entry*'s schema -> ``(refusal, unknown, valid)``."""
    if (refusal := _closed_schema_refusal(registry, entry, args, ctx)) is not None:
        return refusal, [], ""
    if entry is None:
        return None, [], ""
    params = _closed_parameters(registry, entry)
    if params is None or not isinstance(args, dict):
        return None, [], ""
    missing, unknown = _missing_and_unknown(entry, params, args)
    if (missing or unknown) and entry.dynamic_schema_overrides is not None:
        params = _served_parameters(entry, params, ctx)
        if params is None:
            return None, [], ""
        missing, unknown = _missing_and_unknown(entry, params, args)
    valid = ", ".join(params["properties"])
    if missing:
        missing_desc = ", ".join(
            _with_choices(key, params["properties"]) for key in missing
        )
        return (
            tool_error(
                f"{entry.name} is missing required argument(s): {missing_desc}. "
                f"The tool was NOT invoked. Valid parameters: {valid}."
            ),
            [],
            valid,
        )
    return None, unknown, valid


def flag_unknown_args(result: Any, name: str, unknown: list[str], valid: str) -> Any:
    """Annotate *unknown* parameter names in ``_warning`` of a JSON-object tool result."""
    if not unknown or not isinstance(result, str):
        return result
    try:
        payload = fast_loads(result)
    except ValueError:
        return result
    if not isinstance(payload, dict):
        return result
    warning = (
        f"{', '.join(unknown)}: not a parameter of {name} and was probably ignored. "
        f"Valid parameters: {valid}."
    )
    previous = payload.get("_warning")
    if previous and (not isinstance(previous, str) or warning in previous):
        return result
    payload["_warning"] = f"{previous}\n{warning}" if previous else warning
    return fast_dumps(payload)


# ---------------------------------------------------------------------------
# Handler invocation & redaction helpers
# ---------------------------------------------------------------------------

_CTX_KW_NAMES = ("ctx", "context", "task_id", "session_id", "turn_id", "tool_call_id")


@dataclass(frozen=True, slots=True)
class _HandlerCallPlan:
    """Pre-analyzed handler invocation strategy so ``inspect.signature`` runs once."""

    mode: str  # "no_args" | "args_ctx" | "args_only" | "args_var_kw" | "args_kw" | "kw_var_kw" | "kw_only"
    kw_names: tuple[str, ...] = ()


def _compile_handler_plan(handler: Any) -> _HandlerCallPlan:
    try:
        sig = inspect.signature(handler)
    except (TypeError, ValueError):
        return _HandlerCallPlan("args_ctx")

    params = list(sig.parameters.values())
    if not params:
        return _HandlerCallPlan("no_args")

    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    pos_capable = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
    ]

    if not pos_capable:
        if has_var_kw:
            return _HandlerCallPlan("kw_var_kw")
        accepted = tuple(k for k in ("args",) + _CTX_KW_NAMES if k in sig.parameters)
        return _HandlerCallPlan("kw_only", accepted)

    first_name = pos_capable[0].name
    if len(pos_capable) >= 2:
        second = pos_capable[1]
        if second.kind is inspect.Parameter.VAR_POSITIONAL or second.name in ("ctx", "context"):
            return _HandlerCallPlan("args_ctx")

    if has_var_kw:
        return _HandlerCallPlan("args_var_kw")

    accepted_kw = tuple(
        k
        for k in _CTX_KW_NAMES
        if k != first_name
        and k in sig.parameters
        and sig.parameters[k].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    if accepted_kw:
        return _HandlerCallPlan("args_kw", accepted_kw)
    if len(pos_capable) >= 2 and pos_capable[1].default is inspect.Parameter.empty:
        return _HandlerCallPlan("args_ctx")
    return _HandlerCallPlan("args_only")


def _invoke_with_plan(
    plan: _HandlerCallPlan,
    handler: Any,
    args: dict[str, Any],
    ctx: ToolExecutionContext,
) -> Any:
    mode = plan.mode
    if mode == "args_ctx":
        return handler(args, ctx)
    if mode == "args_only":
        return handler(args)
    if mode == "no_args":
        return handler()
    if mode == "args_var_kw":
        return handler(args, ctx=ctx, task_id=ctx.task_id, session_id=ctx.session_id)
    if mode == "args_kw":
        ctx_map = {
            "ctx": ctx,
            "context": ctx,
            "task_id": ctx.task_id,
            "session_id": ctx.session_id,
            "turn_id": ctx.turn_id,
            "tool_call_id": ctx.tool_call_id,
        }
        return handler(args, **{k: ctx_map[k] for k in plan.kw_names})
    extras = {
        "args": args,
        "ctx": ctx,
        "context": ctx,
        "session_id": ctx.session_id,
        "turn_id": ctx.turn_id,
        "tool_call_id": ctx.tool_call_id,
        "task_id": ctx.task_id,
    }
    if mode == "kw_var_kw":
        return handler(**extras)
    return handler(**{k: extras[k] for k in plan.kw_names})


def _invoke_handler_raw(
    handler: Any,
    args: dict[str, Any],
    ctx: ToolExecutionContext,
    *,
    entry: Optional[ToolEntry] = None,
    use_async_slot: bool = False,
) -> Any:
    """Invoke *handler* adapting cleanly to ``(args, ctx)``, ``(args)``, or ``**kwargs``."""
    # The turn may have been cancelled while waiting for hooks or executor capacity.
    if ctx.interrupt_token is not None and ctx.interrupt_token.is_interrupted():
        return tool_error("Tool execution interrupted.", interrupted=True)
    if entry is not None:
        if use_async_slot:
            plan = entry._async_handler_plan
            if plan is None:
                plan = _compile_handler_plan(handler)
                entry._async_handler_plan = plan
        else:
            plan = entry._handler_plan
            if plan is None:
                plan = _compile_handler_plan(handler)
                entry._handler_plan = plan
        return _invoke_with_plan(plan, handler, args, ctx)
    return _invoke_with_plan(_compile_handler_plan(handler), handler, args, ctx)


def _redact_string(
    text: str,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    ctx: ToolExecutionContext,
) -> str:
    if not text or not ctx.redact_secrets:
        return text

    redactor = ctx.redactor
    if redactor is not None:
        if tool_name == "terminal" and hasattr(redactor, "redact_terminal"):
            cmd = args.get("command")
            return str(
                redactor.redact_terminal(
                    text, command=cmd if isinstance(cmd, str) else None
                )
            )
        if hasattr(redactor, "redact"):
            return str(redactor.redact(text, file_read=(tool_name == "read_file")))
        if callable(redactor):
            return str(redactor(text))

    extra = ctx.extra_secrets
    if tool_name == "terminal":
        cmd = args.get("command")
        return redact_terminal_output(
            text,
            command=cmd if isinstance(cmd, str) else None,
            extra_secrets=extra,
        )
    return redact_text(
        text,
        extra_secrets=extra,
        file_read=(tool_name == "read_file"),
    )


_BINARY_MEDIA_FIELDS = frozenset({"data", "b64_json", "image_base64"})


def _is_data_uri(value: str) -> bool:
    return value.startswith("data:") and ";base64," in value[:64]


def _redact_multimodal_obj(
    obj: Any,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    ctx: ToolExecutionContext,
    depth: int = 0,
) -> Any:
    """Recursively redact ALL string values inside a multimodal JSON structure while sparing base64 blobs."""
    if depth > 64:
        return "[redacted: nesting limit]"
    if isinstance(obj, str):
        if _is_data_uri(obj):
            return obj
        return _redact_string(obj, tool_name=tool_name, args=args, ctx=ctx)
    if isinstance(obj, Mapping):
        out: dict[Any, Any] = {}
        is_media_blk = obj.get("type") in ("image", "image_url", "audio", "video")
        for k, v in obj.items():
            if is_media_blk and k in _BINARY_MEDIA_FIELDS and isinstance(v, str):
                out[k] = v
            elif k == "url" and isinstance(v, str) and _is_data_uri(v):
                out[k] = v
            else:
                out[k] = _redact_multimodal_obj(
                    v, tool_name=tool_name, args=args, ctx=ctx, depth=depth + 1
                )
        return out
    if isinstance(obj, list):
        return [
            _redact_multimodal_obj(
                item, tool_name=tool_name, args=args, ctx=ctx, depth=depth + 1
            )
            for item in obj
        ]
    return obj


def _redact_tool_output(
    result: str,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    ctx: ToolExecutionContext,
) -> str:
    if not result or not ctx.redact_secrets:
        return result
    # Preserve multimodal JSON envelopes without corrupting base64 image blobs,
    # while recursively redacting EVERY other string value inside the envelope!
    if '"__hermes_multimodal__"' in result or '"_multimodal"' in result:
        try:
            payload = fast_loads(result)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and (
            payload.get("__hermes_multimodal__") is True
            or payload.get("_multimodal") is True
        ):
            redacted = _redact_multimodal_obj(
                payload, tool_name=tool_name, args=args, ctx=ctx
            )
            return fast_dumps(redacted, default=str)
    return _redact_string(result, tool_name=tool_name, args=args, ctx=ctx)


def _parse_arguments(arguments: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if arguments is None:
        return {}, None
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return {}, None
        try:
            parsed = fast_loads(stripped)
        except ValueError as exc:
            return None, tool_error(f"Invalid JSON tool arguments: {exc}")
        if not isinstance(parsed, dict):
            return None, tool_error(
                f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}."
            )
        return parsed, None
    if isinstance(arguments, Mapping):
        return dict(arguments), None
    return None, tool_error(
        f"Tool arguments must be a mapping or JSON string, got {type(arguments).__name__}."
    )


def _interpret_single_pre_hook_result(
    res: Any,
    current_args: dict[str, Any],
) -> tuple[dict[str, Any], Optional[str], bool]:
    """Interpret ONE ``pre_tool_call`` hook return -> ``(next_args, block_reason, mutated)``.

    Fail-closed on any unexpected non-``None`` / non-``Mapping`` return value
    (e.g., ``False``, ``"block"``, or unknown object).
    """
    if res is None:
        return current_args, None, False
    if not isinstance(res, Mapping):
        if res is True:
            return current_args, None, False
        if isinstance(res, str) and res.strip():
            return current_args, f"Blocked by pre_tool_call hook: {res.strip()}", False
        return (
            current_args,
            f"Blocked by pre_tool_call hook (fail-closed on non-mapping return {type(res).__name__}).",
            False,
        )
    action = str(res.get("action") or "").strip().lower()
    if (
        action in ("block", "deny", "reject")
        or res.get("block") is True
        or res.get("blocked") is True
        or res.get("allow") is False
        or res.get("allowed") is False
    ):
        reason = (
            res.get("message")
            or res.get("reason")
            or res.get("error")
            or "Blocked by pre_tool_call hook."
        )
        return current_args, str(reason), False
    for key in ("args", "modified_args", "arguments"):
        if key in res:
            candidate = res[key]
            if not isinstance(candidate, Mapping):
                return (
                    current_args,
                    f"Blocked by pre_tool_call hook: '{key}' must be a mapping.",
                    False,
                )
            return dict(candidate), None, True
    return current_args, None, False


def _run_pre_hooks_sync(
    hook_reg: Any,
    *,
    tool_name: str,
    args: dict[str, Any],
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], Optional[str], bool]:
    """Run ``pre_tool_call`` hooks sequentially so Hook N+1 sees args mutated by Hook N."""
    entries = hook_reg.list_hooks("pre_tool_call")
    if not entries:
        return args, None, False
    current_args = dict(args)
    any_mutated = False
    for entry in entries:
        payload = {
            "tool_name": tool_name,
            "args": current_args,
            "session_id": ctx.session_id,
            "turn_id": ctx.turn_id,
            "tool_call_id": ctx.tool_call_id,
            "task_id": ctx.task_id,
            "ctx": ctx,
        }
        try:
            res = hook_reg._run_sync_entry(entry, payload)
        except Exception as exc:
            logger.warning(
                "Hook 'pre_tool_call' callback failed (%s: %s); failing closed",
                type(exc).__name__,
                str(exc)[:200],
            )
            return (
                current_args,
                f"pre_tool_call hook raised {type(exc).__name__}: {str(exc)[:200]}",
                any_mutated,
            )
        current_args, block_reason, mutated = _interpret_single_pre_hook_result(
            res, current_args
        )
        any_mutated = any_mutated or mutated
        if block_reason is not None:
            return current_args, block_reason, any_mutated
    return current_args, None, any_mutated


async def _run_pre_hooks_async(
    hook_reg: Any,
    *,
    tool_name: str,
    args: dict[str, Any],
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], Optional[str], bool]:
    """Async sequential ``pre_tool_call`` pipeline with timeout & fail-closed guarantees."""
    from hermes_core.runtime.hooks import _prepare_entry_call

    entries = hook_reg.list_hooks("pre_tool_call")
    if not entries:
        return args, None, False
    current_args = dict(args)
    any_mutated = False
    timeout = getattr(hook_reg, "_callback_timeout", None)
    for entry in entries:
        payload = {
            "tool_name": tool_name,
            "args": current_args,
            "session_id": ctx.session_id,
            "turn_id": ctx.turn_id,
            "tool_call_id": ctx.tool_call_id,
            "task_id": ctx.task_id,
            "ctx": ctx,
        }
        try:
            call_args, call_kwargs, is_coro = _prepare_entry_call(entry, payload)
            if is_coro:
                coro = entry.callback(*call_args, **call_kwargs)
                res = await (asyncio.wait_for(coro, timeout=timeout) if timeout is not None else coro)
            elif timeout is not None:
                res = await asyncio.wait_for(
                    asyncio.to_thread(hook_reg._run_sync_entry, entry, payload),
                    timeout=timeout,
                )
            else:
                res = await aresolve_maybe_awaitable(entry.callback(*call_args, **call_kwargs))
        except Exception as exc:
            logger.warning(
                "Hook 'pre_tool_call' async callback failed (%s: %s); failing closed",
                type(exc).__name__,
                str(exc)[:200],
            )
            return (
                current_args,
                f"pre_tool_call hook raised {type(exc).__name__}: {str(exc)[:200]}",
                any_mutated,
            )
        current_args, block_reason, mutated = _interpret_single_pre_hook_result(
            res, current_args
        )
        any_mutated = any_mutated or mutated
        if block_reason is not None:
            return current_args, block_reason, any_mutated
    return current_args, None, any_mutated


def _extract_result_status(result_str: str) -> tuple[str, Optional[str]]:
    if '"error"' in result_str:
        try:
            parsed = fast_loads(result_str)
            if isinstance(parsed, dict) and parsed.get("error"):
                return "error", str(parsed["error"])
        except ValueError:
            pass
    return "ok", None


def _bounded_result(
    entry: ToolEntry, output: str, status: str, error: str | None
) -> tuple[str, str, str | None]:
    """Never splice a JSON object, array, or multimodal envelope into invalid JSON."""
    limit = entry.max_result_size_chars
    if limit is None or len(output) <= limit:
        return output, status, error
    size = int(limit)
    if output.lstrip().startswith(("{", "[")):
        error = error or f"Tool result exceeds limit of {size} characters"
        # Avoid reintroducing raw exception text after redaction.
        for replacement in (tool_error("Result too large"), tool_error("Too large"), '{"error":1}', '{}', '0'):
            if len(replacement) <= size:
                return replacement, "error", error
    marker = "… [truncated]" if size >= 14 else "…"
    return output[:size - len(marker)] + marker, status, error


@contextlib.contextmanager
def _handler_scope(
    entry: ToolEntry, ctx: ToolExecutionContext
) -> Iterator[ToolExecutionContext]:
    """Send cooperative cancellation to the timed-out handler only."""
    if entry.execution_timeout is None:
        yield ctx
        return
    parent = ctx.interrupt_token
    token = parent.create_child() if parent else InterruptToken()
    handler_ctx = ctx.with_call()
    handler_ctx.interrupt_token = token
    try:
        yield handler_ctx
    except TimeoutError as exc:
        reason = f"Tool '{entry.name}' timed out after {entry.execution_timeout:g}s"
        token.cancel(reason)
        raise TimeoutError(reason) from exc
    except asyncio.CancelledError:
        token.cancel("Tool execution cancelled")
        raise
    finally:
        if parent:
            parent.detach_child(token)


# ---------------------------------------------------------------------------
# ToolExecutor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome returned by :meth:`ToolExecutor.execute_detailed`."""

    tool_name: str
    output: str
    status: str  # "ok" | "error" | "blocked" | "interrupted"
    duration_ms: float
    error: Optional[str] = None
    blocked: bool = False


class ToolExecutor:
    """Per-instance executor running tools registered in a :class:`ToolRegistry`.

    Zero mutable process-global state: all registries, hooks, approvals, stores,
    and redactors are owned by the executor instance or passed via
    :class:`ToolExecutionContext`.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tool_search_config: Optional[ToolSearchConfig] = None,
        max_error_chars: int = MAX_TOOL_ERROR_CHARS,
    ) -> None:
        self._registry = registry
        self._tool_search_config = tool_search_config
        self._max_error_chars = max(64, int(max_error_chars))

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def _effective_context(
        self, ctx: Optional[ToolExecutionContext]
    ) -> ToolExecutionContext:
        if ctx is None:
            return ToolExecutionContext(registry=self._registry)
        if ctx.registry is None:
            # Attach this executor's registry without mutating caller's context.
            copied = ctx.with_call()
            copied.registry = self._registry
            return copied
        return ctx

    def _resolve_catalog_for_bridge(
        self,
        ctx: ToolExecutionContext,
        catalog: Optional[Sequence[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        if catalog is not None:
            return list(catalog)
        return resolve_tool_definitions(
            self._registry,
            ctx=ctx,
            enabled_toolsets=ctx.enabled_toolsets,
            disabled_toolsets=ctx.disabled_toolsets,
            enabled_tools=ctx.enabled_tools,
            skip_tool_search_assembly=True,
        )

    def _prepare_call(
        self,
        tool_name: str,
        arguments: Any,
        ctx: ToolExecutionContext,
        *,
        catalog: Optional[Sequence[dict[str, Any]]] = None,
        search_ledger: Optional[SearchLedger] = None,
    ) -> tuple[
        Optional[str],
        Optional[ToolEntry],
        str,
        dict[str, Any],
        list[str],
        str,
    ]:
        """Parse args, handle bridge tools, validate schema -> ``(immediate_out, entry, name, args, unknown, valid)``."""
        if ctx.interrupt_token is not None and ctx.interrupt_token.is_interrupted():
            return (
                tool_error("Tool execution interrupted.", interrupted=True),
                None,
                tool_name,
                {},
                [],
                "",
            )

        parsed_args, parse_err = _parse_arguments(arguments)
        if parse_err is not None or parsed_args is None:
            return (
                parse_err or tool_error("Invalid arguments."),
                None,
                tool_name,
                {},
                [],
                "",
            )
        args = parsed_args

        # Handle Tool Search progressive-disclosure bridge calls (deferred execution
        # for tool_search/tool_describe so pre_tool_call/post_tool_call hooks still run!).
        if is_bridge_tool(tool_name):
            raw_catalog = self._resolve_catalog_for_bridge(ctx, catalog)
            if tool_name == "tool_search":
                bridge_entry = ToolEntry(
                    name="tool_search",
                    toolset="tool_search",
                    schema={"name": "tool_search", "description": "Search deferred tools"},
                    handler=lambda a, _c=None: dispatch_tool_search(
                        a,
                        current_tool_defs=raw_catalog,
                        registry=self._registry,
                        config=self._tool_search_config,
                        ledger=search_ledger,
                    ),
                    is_builtin=True,
                )
                return None, bridge_entry, tool_name, args, [], ""
            if tool_name == "tool_describe":
                bridge_entry = ToolEntry(
                    name="tool_describe",
                    toolset="tool_search",
                    schema={"name": "tool_describe", "description": "Describe deferred tools"},
                    handler=lambda a, _c=None: dispatch_tool_describe(
                        a,
                        current_tool_defs=raw_catalog,
                        registry=self._registry,
                        config=self._tool_search_config,
                    ),
                    is_builtin=True,
                )
                return None, bridge_entry, tool_name, args, [], ""
            if tool_name == "tool_call":
                entries, bridge_err = resolve_underlying_call(
                    args,
                    current_tool_defs=raw_catalog,
                    registry=self._registry,
                    config=self._tool_search_config,
                )
                if bridge_err is not None or not entries:
                    err_str = bridge_err or tool_error("Invalid tool_call arguments.")
                    if not err_str.lstrip().startswith("{"):
                        err_str = tool_error(err_str)
                    return err_str, None, tool_name, args, [], ""
                if len(entries) == 1:
                    tool_name = entries[0]["name"]
                    args = dict(entries[0]["arguments"])
                else:
                    # Signal batch dispatch to execute_detailed / aexecute_detailed.
                    return (
                        None,
                        None,
                        "__batch_tool_call__",
                        {"entries": entries},
                        [],
                        "",
                    )

        entry = self._registry.get(tool_name)
        if entry is None:
            return (
                tool_error(f"Unknown tool: '{tool_name}'."),
                None,
                tool_name,
                args,
                [],
                "",
            )

        if ctx.enabled_tools is not None and tool_name not in ctx.enabled_tools:
            return (
                tool_error(f"Tool '{tool_name}' is not enabled for this session."),
                None,
                tool_name,
                args,
                [],
                "",
            )

        args = coerce_tool_args(self._registry, tool_name, args, entry=entry)
        refusal, unknown, valid = check_tool_args(
            self._registry, entry, args, ctx=ctx
        )
        if refusal is not None:
            return refusal, None, tool_name, args, [], ""

        return None, entry, tool_name, args, unknown, valid

    def _finalize_output(
        self,
        raw_result: Any,
        *,
        tool_name: str,
        args: Mapping[str, Any],
        unknown: list[str],
        valid: str,
        ctx: ToolExecutionContext,
    ) -> str:
        normalized = self._registry.normalize_handler_result(
            tool_name, raw_result, max_error_chars=self._max_error_chars
        )
        if isinstance(normalized, dict):
            # Multimodal envelope: recursively redact all string values while preserving media blobs.
            if ctx.redact_secrets:
                normalized = _redact_multimodal_obj(
                    normalized, tool_name=tool_name, args=args, ctx=ctx
                )
            return fast_dumps(normalized, default=str)
        if unknown:
            normalized = flag_unknown_args(normalized, tool_name, unknown, valid)
        normalized = _bound_json_error_result(
            normalized, max_chars=self._max_error_chars
        )
        return _redact_tool_output(
            normalized, tool_name=tool_name, args=args, ctx=ctx
        )

    def execute_detailed(
        self,
        tool_name: str,
        arguments: Any = None,
        ctx: Optional[ToolExecutionContext] = None,
        *,
        catalog: Optional[Sequence[dict[str, Any]]] = None,
        search_ledger: Optional[SearchLedger] = None,
    ) -> ToolExecutionResult:
        """Synchronously execute *tool_name* and return a :class:`ToolExecutionResult`."""
        started = time.monotonic()
        eff_ctx = self._effective_context(ctx)

        immediate, entry, resolved_name, args, unknown, valid = self._prepare_call(
            tool_name,
            arguments,
            eff_ctx,
            catalog=catalog,
            search_ledger=search_ledger,
        )
        if resolved_name == "__batch_tool_call__":
            batch_out = [
                {
                    "name": item["name"],
                    "result": self.execute(
                        item["name"],
                        item["arguments"],
                        eff_ctx,
                        catalog=catalog,
                        search_ledger=search_ledger,
                    ),
                }
                for item in args.get("entries", [])
            ]
            out = json.dumps({"results": batch_out}, ensure_ascii=False)
            return ToolExecutionResult(
                tool_name="tool_call",
                output=out,
                status="ok",
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        if immediate is not None or entry is None:
            out = immediate or tool_error(f"Unknown tool: '{resolved_name}'.")
            status, err = _extract_result_status(out)
            if eff_ctx.interrupt_token is not None and eff_ctx.interrupt_token.is_interrupted():
                status = "interrupted"
            return ToolExecutionResult(
                tool_name=resolved_name,
                output=out,
                status=status,
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
                error=err,
            )

        hook_reg = eff_ctx.hook_registry
        if hook_reg is not None and hook_reg.has_hooks("pre_tool_call"):
            args, block_reason, mutated = _run_pre_hooks_sync(
                hook_reg, tool_name=resolved_name, args=args, ctx=eff_ctx
            )
            if block_reason is None and mutated and not is_bridge_tool(resolved_name):
                args = coerce_tool_args(self._registry, resolved_name, args)
                refusal, unknown, valid = check_tool_args(
                    self._registry, entry, args, ctx=eff_ctx
                )
                if refusal is not None:
                    block_reason = refusal
            if block_reason is not None:
                blocked_out = (
                    block_reason
                    if block_reason.lstrip().startswith("{")
                    else tool_error(block_reason, blocked=True)
                )
                elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
                if hook_reg.has_hooks("post_tool_call"):
                    hook_reg.fire(
                        "post_tool_call",
                        tool_name=resolved_name,
                        args=args,
                        result=blocked_out,
                        duration_ms=elapsed_ms,
                        status="blocked",
                        error=block_reason,
                        session_id=eff_ctx.session_id,
                        turn_id=eff_ctx.turn_id,
                        tool_call_id=eff_ctx.tool_call_id,
                        task_id=eff_ctx.task_id,
                        ctx=eff_ctx,
                    )
                return ToolExecutionResult(
                    tool_name=resolved_name,
                    output=blocked_out,
                    status="blocked",
                    duration_ms=elapsed_ms,
                    error=block_reason,
                    blocked=True,
                )

        status = "ok"
        error_msg: Optional[str] = None
        try:
            with _handler_scope(entry, eff_ctx) as handler_ctx:
                resolved_res = call_with_timeout(
                    lambda: _invoke_handler_raw(entry.handler, args, handler_ctx, entry=entry),
                    entry.execution_timeout,
                )
            output = self._finalize_output(
                resolved_res,
                tool_name=resolved_name,
                args=args,
                unknown=unknown,
                valid=valid,
                ctx=eff_ctx,
            )
            status, error_msg = _extract_result_status(output)
        except Exception as exc:
            error_msg = _bound_error_text(
                f"{type(exc).__name__}: {exc}", max_chars=self._max_error_chars
            )
            status = "error"
            output = tool_error(f"Tool '{resolved_name}' failed: {error_msg}")
            output = _redact_tool_output(
                output, tool_name=resolved_name, args=args, ctx=eff_ctx
            )

        output, status, error_msg = _bounded_result(entry, output, status, error_msg)
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
        if hook_reg is not None and hook_reg.has_hooks("post_tool_call"):
            post_results = hook_reg.fire(
                "post_tool_call",
                tool_name=resolved_name,
                args=args,
                result=output,
                duration_ms=elapsed_ms,
                status=status,
                error=error_msg,
                session_id=eff_ctx.session_id,
                turn_id=eff_ctx.turn_id,
                tool_call_id=eff_ctx.tool_call_id,
                task_id=eff_ctx.task_id,
                ctx=eff_ctx,
            )
            for pr in post_results:
                if isinstance(pr, Mapping) and isinstance(pr.get("result"), str):
                    output, status, error_msg = _bounded_result(entry, pr["result"], status, error_msg)

        return ToolExecutionResult(
            tool_name=resolved_name,
            output=output,
            status=status,
            duration_ms=elapsed_ms,
            error=error_msg,
        )

    def execute(
        self,
        tool_name: str,
        arguments: Any = None,
        ctx: Optional[ToolExecutionContext] = None,
        *,
        catalog: Optional[Sequence[dict[str, Any]]] = None,
        search_ledger: Optional[SearchLedger] = None,
    ) -> str:
        """Synchronously execute *tool_name* and return the bounded, redacted result string."""
        return self.execute_detailed(
            tool_name,
            arguments,
            ctx,
            catalog=catalog,
            search_ledger=search_ledger,
        ).output

    async def aexecute_detailed(
        self,
        tool_name: str,
        arguments: Any = None,
        ctx: Optional[ToolExecutionContext] = None,
        *,
        catalog: Optional[Sequence[dict[str, Any]]] = None,
        search_ledger: Optional[SearchLedger] = None,
    ) -> ToolExecutionResult:
        """Asynchronously execute *tool_name*, awaiting async hooks and handlers natively."""
        started = time.monotonic()
        eff_ctx = self._effective_context(ctx)

        immediate, entry, resolved_name, args, unknown, valid = self._prepare_call(
            tool_name,
            arguments,
            eff_ctx,
            catalog=catalog,
            search_ledger=search_ledger,
        )
        if resolved_name == "__batch_tool_call__":
            batch_out = []
            for item in args.get("entries", []):
                res_str = await self.aexecute(
                    item["name"],
                    item["arguments"],
                    eff_ctx,
                    catalog=catalog,
                    search_ledger=search_ledger,
                )
                batch_out.append({"name": item["name"], "result": res_str})
            out = json.dumps({"results": batch_out}, ensure_ascii=False)
            return ToolExecutionResult(
                tool_name="tool_call",
                output=out,
                status="ok",
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
            )
        if immediate is not None or entry is None:
            out = immediate or tool_error(f"Unknown tool: '{resolved_name}'.")
            status, err = _extract_result_status(out)
            if eff_ctx.interrupt_token is not None and eff_ctx.interrupt_token.is_interrupted():
                status = "interrupted"
            return ToolExecutionResult(
                tool_name=resolved_name,
                output=out,
                status=status,
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
                error=err,
            )

        hook_reg = eff_ctx.hook_registry
        if hook_reg is not None and hook_reg.has_hooks("pre_tool_call"):
            args, block_reason, mutated = await _run_pre_hooks_async(
                hook_reg, tool_name=resolved_name, args=args, ctx=eff_ctx
            )
            if block_reason is None and mutated and not is_bridge_tool(resolved_name):
                args = coerce_tool_args(self._registry, resolved_name, args)
                refusal, unknown, valid = check_tool_args(
                    self._registry, entry, args, ctx=eff_ctx
                )
                if refusal is not None:
                    block_reason = refusal
            if block_reason is not None:
                blocked_out = (
                    block_reason
                    if block_reason.lstrip().startswith("{")
                    else tool_error(block_reason, blocked=True)
                )
                elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
                if hook_reg.has_hooks("post_tool_call"):
                    await hook_reg.afire(
                        "post_tool_call",
                        tool_name=resolved_name,
                        args=args,
                        result=blocked_out,
                        duration_ms=elapsed_ms,
                        status="blocked",
                        error=block_reason,
                        session_id=eff_ctx.session_id,
                        turn_id=eff_ctx.turn_id,
                        tool_call_id=eff_ctx.tool_call_id,
                        task_id=eff_ctx.task_id,
                        ctx=eff_ctx,
                    )
                return ToolExecutionResult(
                    tool_name=resolved_name,
                    output=blocked_out,
                    status="blocked",
                    duration_ms=elapsed_ms,
                    error=block_reason,
                    blocked=True,
                )

        status = "ok"
        error_msg: Optional[str] = None
        try:
            async_handler = getattr(entry.handler, "_hermes_async_handler", None)
            use_async = callable(async_handler)
            target_handler = async_handler if use_async else entry.handler
            with _handler_scope(entry, eff_ctx) as handler_ctx:
                resolved_res = await acall_with_timeout(
                    lambda: _invoke_handler_raw(
                        target_handler, args, handler_ctx, entry=entry, use_async_slot=use_async,
                    ),
                    entry.execution_timeout,
                    native_async=inspect.iscoroutinefunction(target_handler),
                    tool=True,
                )
            output = self._finalize_output(
                resolved_res,
                tool_name=resolved_name,
                args=args,
                unknown=unknown,
                valid=valid,
                ctx=eff_ctx,
            )
            status, error_msg = _extract_result_status(output)
        except Exception as exc:
            error_msg = _bound_error_text(
                f"{type(exc).__name__}: {exc}", max_chars=self._max_error_chars
            )
            status = "error"
            output = tool_error(f"Tool '{resolved_name}' failed: {error_msg}")
            output = _redact_tool_output(
                output, tool_name=resolved_name, args=args, ctx=eff_ctx
            )

        output, status, error_msg = _bounded_result(entry, output, status, error_msg)
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
        if hook_reg is not None and hook_reg.has_hooks("post_tool_call"):
            post_results = await hook_reg.afire(
                "post_tool_call",
                tool_name=resolved_name,
                args=args,
                result=output,
                duration_ms=elapsed_ms,
                status=status,
                error=error_msg,
                session_id=eff_ctx.session_id,
                turn_id=eff_ctx.turn_id,
                tool_call_id=eff_ctx.tool_call_id,
                task_id=eff_ctx.task_id,
                ctx=eff_ctx,
            )
            for pr in post_results:
                if isinstance(pr, Mapping) and isinstance(pr.get("result"), str):
                    output, status, error_msg = _bounded_result(entry, pr["result"], status, error_msg)

        return ToolExecutionResult(
            tool_name=resolved_name,
            output=output,
            status=status,
            duration_ms=elapsed_ms,
            error=error_msg,
        )

    async def aexecute(
        self,
        tool_name: str,
        arguments: Any = None,
        ctx: Optional[ToolExecutionContext] = None,
        *,
        catalog: Optional[Sequence[dict[str, Any]]] = None,
        search_ledger: Optional[SearchLedger] = None,
    ) -> str:
        """Asynchronously execute *tool_name* and return the bounded, redacted result string."""
        return (
            await self.aexecute_detailed(
                tool_name,
                arguments,
                ctx,
                catalog=catalog,
                search_ledger=search_ledger,
            )
        ).output

    # Friendly alias for callers accustomed to Hermes's dispatch terminology.
    dispatch = execute


__all__ = [
    "ToolExecutionResult",
    "ToolExecutor",
    "check_tool_args",
    "coerce_tool_args",
    "flag_unknown_args",
]
