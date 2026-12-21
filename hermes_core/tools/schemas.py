"""Per-instance tool schema resolution, cross-reference rewriting, and strict-backend sanitization.

Unlike legacy ``tools/schemas.py``, this module has:
- ZERO module-level side effects (no implicit tool/plugin/MCP discovery on import).
- ZERO process-global mutable caches or ``_last_resolved_tool_names`` globals.
- Strict per-registry resolution honoring ``enabled_toolsets``, ``disabled_toolsets``,
  ``enabled_tools``, ``disabled_tools``, dynamic per-session cross-reference rewriting
  (so NO tool description ever names a disabled tool), strict-backend JSON-Schema
  sanitization, and optional Snowball-stemmed BM25 Tool Search deferral.
"""

from __future__ import annotations

import copy
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import unquote

from hermes_core.providers.base import (
    strip_nullable_unions as _strip_nullable_unions_base,
)
from hermes_core.providers.base import (
    strip_pattern_and_format,
    strip_slash_enum,
)
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry
from hermes_core.tools.tool_search import (
    AssemblyResult,
    ToolSearchConfig,
    assemble_tool_defs,
)
from hermes_core.tools.toolsets import select_tool_names

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strict-backend JSON-Schema sanitizer (harvested from tools/schema_sanitizer.py)
# ---------------------------------------------------------------------------

_PROP_KEY_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")
_PROP_KEY_BAD_CHARS = re.compile(r"[^a-zA-Z0-9_.-]")
_UNION_KEYS = ("anyOf", "oneOf")
_UNION_META_KEYS = ("title", "description", "default", "examples")

_POINTER_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_POINTER_ESCAPE = re.compile(r"~(?![01])")

_REF_FORBIDDEN_SIBLINGS = frozenset({"default"})
_TOP_LEVEL_FORBIDDEN_KEYS = ("allOf", "anyOf", "oneOf", "enum", "not")

_CONST_PRIMITIVE_TYPES: dict[type, str] = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
}

_BARE_TYPE_NAMES = frozenset(
    {"object", "string", "number", "integer", "boolean", "array", "null"}
)
_NON_SCHEMA_LIST_KEYS = frozenset({"required", "enum", "examples", "dependentRequired"})
_SCHEMA_MAP_KEYS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
_SCHEMA_CHILD_KEYS = frozenset(
    {
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedItems",
        "unevaluatedProperties",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "anyOf",
        "oneOf",
        "allOf",
        "prefixItems",
    }
)


def _empty_object() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "required": []}


def _rewrite(schema: Any, fn: Callable[[dict[str, Any]], Any]) -> Any:
    """Bottom-up map over a schema tree: lists/dicts recurse, then *fn* sees each dict."""
    if isinstance(schema, list):
        return [_rewrite(item, fn) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return fn({k: _rewrite(v, fn) for k, v in schema.items()})


def sanitize_property_key(key: str) -> str:
    """Deterministically map an arbitrary property key to a provider-conforming one."""
    return _PROP_KEY_BAD_CHARS.sub("_", key)[:64] or "param"


def _rename_property_keys(props: dict[str, Any], path: str) -> dict[str, str]:
    """Return ``{original_key: conforming_key}`` for non-conforming keys in *props*."""
    renames: dict[str, str] = {}
    taken = {k for k in props if _PROP_KEY_RE.match(k)}
    for key in (k for k in props if not _PROP_KEY_RE.match(k)):
        base = sanitize_property_key(key)
        candidate, i = base, 2
        while candidate in taken:
            candidate, i = base[: 64 - len(f"_{i}")] + f"_{i}", i + 1
        taken.add(candidate)
        renames[key] = candidate
        logger.debug(
            "schema_sanitizer[%s]: renamed property key %r -> %r",
            path,
            key,
            candidate,
        )
    return renames


def resolve_local_schema_ref(
    schema: Any,
    root_schema: Any,
    seen_refs: Optional[set[str]] = None,
) -> Any:
    """Follow a document-local ``$ref`` in *schema* against *root_schema*."""
    if not isinstance(schema, dict) or not isinstance(root_schema, dict):
        return schema

    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#"):
        return schema
    pointer = unquote(ref[1:])
    if pointer and not pointer.startswith("/"):
        return schema
    seen = seen_refs or set()
    if ref in seen:
        return schema

    target: Any = root_schema
    for raw_token in pointer.split("/")[1:]:
        if _BAD_POINTER_ESCAPE.search(raw_token):
            return schema
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and token in target:
            target = target[token]
        elif (
            isinstance(target, list)
            and _POINTER_INDEX.fullmatch(token)
            and int(token) < len(target)
        ):
            target = target[int(token)]
        else:
            return schema
    if not isinstance(target, dict):
        return schema

    resolved = resolve_local_schema_ref(target, root_schema, seen | {ref})
    siblings = {key: value for key, value in schema.items() if key != "$ref"}
    if not siblings or not isinstance(resolved, dict):
        return resolved
    combined = dict(resolved)
    for key, value in siblings.items():
        combined.setdefault(key, value)
    return combined


def _collect_branch_properties(
    schema: dict[str, Any], root: Any, seen: Optional[set[int]] = None
) -> dict[str, Any]:
    """Collect property definitions from ``properties`` and ``anyOf``/``oneOf``/``allOf`` branches."""
    visited = seen if seen is not None else set()
    if id(schema) in visited:
        return {}
    visited.add(id(schema))

    resolved = resolve_local_schema_ref(schema, root)
    if not isinstance(resolved, dict):
        return {}

    merged: dict[str, Any] = {}
    props = resolved.get("properties")
    if isinstance(props, dict):
        merged.update(props)
    for comb in ("allOf", "anyOf", "oneOf"):
        branches = resolved.get(comb)
        if isinstance(branches, list):
            for branch in branches:
                if isinstance(branch, dict):
                    for k, v in _collect_branch_properties(branch, root, visited).items():
                        merged.setdefault(k, v)
    return merged


def unrename_tool_args(
    params_schema: Any,
    args: Any,
    root_schema: Any = None,
) -> Any:
    """Map sanitized property keys in model-emitted *args* back to original wire names."""
    root = params_schema if root_schema is None else root_schema
    if not isinstance(params_schema, dict) or not isinstance(args, dict):
        return args
    params_schema = resolve_local_schema_ref(params_schema, root)
    if not isinstance(params_schema, dict):
        return args

    props = _collect_branch_properties(params_schema, root)
    if not props:
        return args

    reverse = {v: k for k, v in _rename_property_keys(props, "<unrename>").items()}
    out: dict[str, Any] = {}
    for key, value in args.items():
        orig = reverse.get(key, key)
        sub = (
            resolve_local_schema_ref(props[orig], root)
            if isinstance(props.get(orig), dict)
            else {}
        )
        if isinstance(value, dict) and sub:
            value = unrename_tool_args(sub, value, root)
        elif isinstance(value, list) and isinstance(sub, dict):
            items_schema = sub.get("items")
            if not isinstance(items_schema, dict):
                for comb in ("anyOf", "oneOf", "allOf"):
                    branches = sub.get(comb)
                    if isinstance(branches, list):
                        for br in branches:
                            br_res = resolve_local_schema_ref(br, root)
                            if isinstance(br_res, dict) and isinstance(br_res.get("items"), dict):
                                items_schema = br_res["items"]
                                break
                    if isinstance(items_schema, dict):
                        break
            if isinstance(items_schema, dict):
                value = [
                    unrename_tool_args(items_schema, item, root)
                    if isinstance(item, dict)
                    else item
                    for item in value
                ]
        out[orig] = value
    return out


def _is_null_branch(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "null"


def _carry_union_meta(
    outer: dict[str, Any],
    replacement: dict[str, Any],
    *,
    skip_default_on_ref: bool,
) -> None:
    for meta_key in _UNION_META_KEYS:
        if (
            meta_key in outer
            and meta_key not in replacement
            and not (skip_default_on_ref and meta_key == "default" and "$ref" in replacement)
        ):
            replacement[meta_key] = outer[meta_key]


def strip_nullable_unions(schema: Any, *, keep_nullable_hint: bool = True) -> Any:
    """Collapse ``anyOf``/``oneOf`` nullable unions to the single non-null branch."""
    return _strip_nullable_unions_base(schema, keep_nullable_hint=keep_nullable_hint)


def _const_branch_type(branch: Any) -> Optional[str]:
    if (
        not isinstance(branch, dict)
        or "const" not in branch
        or set(branch) - {"const", "type", "title", "description"}
    ):
        return None
    json_type = _CONST_PRIMITIVE_TYPES.get(type(branch["const"]))
    return json_type if branch.get("type") in (None, json_type) else None


def collapse_const_unions(schema: Any) -> Any:
    """Collapse same-typed ``const`` ``anyOf``/``oneOf`` unions into ``enum``."""

    def collapse(out: dict[str, Any]) -> Any:
        for key in _UNION_KEYS:
            variants = out.get(key)
            if not isinstance(variants, list) or not variants:
                continue
            null_branches = [
                i for i in variants if _is_null_branch(i) and "const" not in i
            ]
            const_branches = [item for item in variants if item not in null_branches]
            if len(null_branches) > 1 or not const_branches:
                continue
            branch_types = {_const_branch_type(item) for item in const_branches}
            if len(branch_types) != 1 or None in branch_types:
                continue
            replacement: dict[str, Any] = {
                "type": branch_types.pop(),
                "enum": [item["const"] for item in const_branches],
            }
            if null_branches:
                replacement["nullable"] = True
            _carry_union_meta(out, replacement, skip_default_on_ref=False)
            return replacement
        return out

    return _rewrite(schema, collapse)


def normalize_type_array(value: list[Any], out: dict[str, Any]) -> None:
    """Normalize a JSON-Schema ``type: [...]`` array for strict LLM providers."""
    has_null = "null" in value
    non_null = [t for t in value if isinstance(t, str) and t != "null"]
    if not non_null:
        out["type"] = "null" if has_null else "object"
        return
    if len(non_null) == 1:
        out["type"] = non_null[0]
    else:
        out["anyOf"] = [{"type": t} for t in non_null]
    if has_null:
        out.setdefault("nullable", True)


def _strip_ref_siblings(node: Any) -> Any:
    def strip(out: dict[str, Any]) -> dict[str, Any]:
        for key in _REF_FORBIDDEN_SIBLINGS if "$ref" in out else ():
            out.pop(key, None)
        return out

    return _rewrite(node, strip)


def _merge_branch_into_top(
    out: dict[str, Any],
    branches: list[Any],
    *,
    combinator: str,
    root: dict[str, Any],
) -> None:
    """Merge sub-branch object ``properties`` (and common ``required``) before stripping a top-level combinator."""
    merged_props: dict[str, Any] = dict(out.get("properties")) if isinstance(out.get("properties"), dict) else {}
    existing_req: list[str] = list(out.get("required")) if isinstance(out.get("required"), list) else []
    branch_req_sets: list[set[str]] = []

    for raw_branch in branches:
        branch = resolve_local_schema_ref(raw_branch, root)
        if not isinstance(branch, dict):
            continue
        # Recurse if a branch itself contains nested allOf/anyOf/oneOf.
        for nested in ("allOf", "anyOf", "oneOf"):
            nested_branches = branch.get(nested)
            if isinstance(nested_branches, list):
                _merge_branch_into_top(out, nested_branches, combinator=nested, root=root)
                merged_props = dict(out.get("properties")) if isinstance(out.get("properties"), dict) else merged_props
        b_props = branch.get("properties")
        if isinstance(b_props, dict):
            for prop_name, prop_schema in b_props.items():
                merged_props.setdefault(prop_name, copy.deepcopy(prop_schema))
        b_req = branch.get("required")
        if isinstance(b_req, list):
            req_strs = {r for r in b_req if isinstance(r, str)}
            if combinator == "allOf":
                for r in b_req:
                    if isinstance(r, str) and r not in existing_req:
                        existing_req.append(r)
            else:
                branch_req_sets.append(req_strs)

    if combinator in ("anyOf", "oneOf") and branch_req_sets:
        common = set.intersection(*branch_req_sets)
        for r in sorted(common):
            if r not in existing_req:
                existing_req.append(r)

    out["properties"] = merged_props
    out["required"] = [r for r in existing_req if r in merged_props]


def _strip_top_level_combinators(
    params: dict[str, Any], *, path: str = "<tool>"
) -> dict[str, Any]:
    if not isinstance(params, dict):
        return params
    out = dict(params)
    for comb in ("allOf", "anyOf", "oneOf"):
        branches = out.get(comb)
        if isinstance(branches, list):
            _merge_branch_into_top(out, branches, combinator=comb, root=out)
    for key in [k for k in _TOP_LEVEL_FORBIDDEN_KEYS if k in out]:
        logger.debug(
            "schema_sanitizer[%s]: stripped top-level %r combinator", path, key
        )
        del out[key]
    return out


def _json_scalar(value: Any) -> bool:
    kind = type(value)
    return kind is str or kind is bool or kind is int or kind is float or value is None


def _sanitize_node(node: Any, path: str) -> Any:
    if isinstance(node, str):
        if node in _BARE_TYPE_NAMES:
            return _empty_object() if node == "object" else {"type": node}
        return _empty_object()
    if isinstance(node, list):
        return [_sanitize_node(item, f"{path}[{i}]") for i, item in enumerate(node)]
    if not isinstance(node, dict):
        return node

    props_in = node.get("properties")
    prop_renames = (
        _rename_property_keys(props_in, f"{path}.properties")
        if isinstance(props_in, dict)
        else {}
    )
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, list):
            normalize_type_array(value, out)
        elif key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            renames = prop_renames if key == "properties" else {}
            out[key] = {
                renames.get(k, k): _sanitize_node(
                    v, f"{path}.{key}.{renames.get(k, k)}"
                )
                for k, v in value.items()
            }
        elif key == "dependencies" and isinstance(value, dict):
            out[key] = {
                k: (
                    _sanitize_node(v, f"{path}.{key}.{k}")
                    if isinstance(v, dict)
                    else copy.deepcopy(v)
                )
                for k, v in value.items()
            }
        elif key in {"items", "additionalProperties"}:
            out[key] = (
                value
                if isinstance(value, bool)
                else _sanitize_node(value, f"{path}.{key}")
            )
        elif key in _NON_SCHEMA_LIST_KEYS:
            if key == "required" and isinstance(value, bool):
                continue
            if key == "required" and prop_renames and isinstance(value, list):
                out[key] = [
                    prop_renames.get(r, r) if isinstance(r, str) else r
                    for r in value
                ]
            else:
                out[key] = (
                    copy.deepcopy(value) if isinstance(value, (list, dict)) else value
                )
        elif key in _SCHEMA_CHILD_KEYS:
            out[key] = _sanitize_node(value, f"{path}.{key}")
        else:
            out[key] = value if _json_scalar(value) else copy.deepcopy(value)

    if isinstance(props_in, dict):
        lifted = [
            prop_renames.get(k, k)
            for k, v in props_in.items()
            if isinstance(v, dict) and v.get("required") is True
        ]
        if lifted:
            required = out.get("required", [])
            required = required if isinstance(required, list) else []
            out["required"] = required + [
                key for key in lifted if key not in required
            ]
    if out.get("type") == "object":
        if not isinstance(out.get("properties"), dict):
            out["properties"] = {}
        required = out.get("required")
        out["required"] = (
            [r for r in required if isinstance(r, str) and r in out["properties"]]
            if isinstance(required, list)
            else []
        )
    return out


def _can_sanitize_once(tool: dict[str, Any]) -> bool:
    """Check that _sanitize_node alone can detach and normalize the parameters."""
    if type(tool) is not dict or type(fn := tool.get("function")) is not dict:
        return False
    if type(params := fn.get("parameters")) is not dict:
        return False
    # Only the two wrappers will be shallow-copied. Preserve deepcopy semantics
    # for extensions, shared containers, custom objects and non-JSON inputs.
    for wrapper, child in ((tool, "function"), (fn, "parameters")):
        for key, value in wrapper.items():
            if type(key) is not str or (key != child and not _json_scalar(value)):
                return False
    stack = [params]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            return False
        seen.add(id(node))
        if type(node) is list:
            if any(not _json_scalar(v) for v in node):
                return False
        elif type(node) is dict:
            # Type arrays can synthesize anyOf during sanitization.
            if "$ref" in node or "anyOf" in node or "oneOf" in node or type(node.get("type")) is list:
                return False
            for key, value in node.items():
                if type(key) is not str:
                    return False
                if not _json_scalar(value):
                    stack.append(value)
        else:
            return False
    return True


def _sanitize_single_tool(tool: dict[str, Any]) -> dict[str, Any]:
    simple = _can_sanitize_once(tool)
    out = {**tool, "function": tool["function"].copy()} if simple else copy.deepcopy(tool)
    fn = out.get("function") if isinstance(out, dict) else None
    if not isinstance(fn, dict):
        return out
    params = fn.get("parameters")
    if not isinstance(params, dict):
        fn["parameters"] = _empty_object()
        return out
    name = str(fn.get("name", "<tool>"))
    top = _sanitize_node(params, path=name)
    top = top if isinstance(top, dict) else {}
    top["type"] = "object"
    if not isinstance(top.get("properties"), dict):
        top["properties"] = {}
    if not isinstance(top.get("required"), list):
        top["required"] = []
    if not simple:
        top = strip_nullable_unions(top, keep_nullable_hint=True)
        top = collapse_const_unions(top)
    top = _strip_top_level_combinators(top, path=name)
    fn["parameters"] = top if simple else _strip_ref_siblings(top)
    return out


def sanitize_tool_schemas(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return deep-copied OpenAI-format tool definitions sanitized for strict backends."""
    return [_sanitize_single_tool(tool) for tool in tools] if tools else tools


# ---------------------------------------------------------------------------
# Dynamic cross-reference rewriters (no tool description names a disabled tool)
# ---------------------------------------------------------------------------

SchemaRewriter = Callable[[dict[str, Any], set[str]], Optional[dict[str, Any]]]

TERMINAL_FILE_TOOL_NAMES: frozenset[str] = frozenset(
    {"read_file", "search_files", "patch", "write_file"}
)
TERMINAL_FILE_TOOLS_HINT = (
    " For file operations, prefer dedicated tools (read_file, search_files, patch, write_file)"
)
TERMINAL_EXECUTE_CODE_HINT = " and execute_code for multi-step scripts"


def _fn_def(schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": schema}


def _rewrite_terminal(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Only mention file tools / ``execute_code`` / ``process_manage`` when enabled."""
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    additions: list[str] = []
    if "process_manage" in available:
        hint = " Use process_manage to inspect, read logs from, send input to, wait on, or terminate background processes."
        if hint not in desc:
            additions.append(hint)
    if TERMINAL_FILE_TOOL_NAMES <= available:
        hint = (
            TERMINAL_FILE_TOOLS_HINT
            + (TERMINAL_EXECUTE_CODE_HINT if "execute_code" in available else "")
            + "."
        )
        if hint not in desc:
            additions.append(hint)
    elif "execute_code" in available:
        hint = " For multi-step Python workflows, prefer execute_code."
        if hint not in desc:
            additions.append(hint)
    if not additions:
        return td
    return _fn_def({**fn, "description": desc + "".join(additions)})


def _rewrite_write_file(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Only steer targeted edits to ``patch`` when ``patch`` is enabled."""
    if "patch" not in available:
        return td
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    hint = " For targeted edits to existing files, prefer patch."
    if hint not in desc:
        return _fn_def({**fn, "description": desc + hint})
    return td


def _rewrite_process_manage(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Only mention ``terminal`` when enabled."""
    if "terminal" not in available:
        return td
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    hint = " Use with processes started via terminal(background=true)."
    if hint not in desc:
        return _fn_def({**fn, "description": desc + hint})
    return td


def _rewrite_execute_code(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Rebuild ``execute_code`` description so only enabled sandbox tools are advertised."""
    from hermes_core.tools.builtin.code_execution import (
        SANDBOX_ALLOWED_TOOLS,
        build_execute_code_schema,
    )

    return _fn_def(build_execute_code_schema(SANDBOX_ALLOWED_TOOLS & available))


def _rewrite_delegate_task(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Append child tool restrictions only for sibling tools that are actually enabled."""
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    additions: list[str] = []
    blocked_present = [t for t in ("clarify", "memory") if t in available]
    if blocked_present:
        joined = " or ".join(blocked_present)
        line = f"- Children cannot call {joined}."
        if line not in desc:
            additions.append(line)
    if "execute_code" in available:
        line = "- For purely programmatic batch processing, prefer execute_code over delegation."
        if line not in desc:
            additions.append(line)
    if not additions:
        return td
    sep = "" if desc.endswith("\n") else "\n"
    return _fn_def({**fn, "description": f"{desc}{sep}" + "\n".join(additions)})


def _rewrite_memory(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Only mention ``skill_manage`` or ``session_search`` when enabled."""
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    additions: list[str] = []
    if "skill_manage" in available:
        hint = " For reusable multi-step procedures, use skill_manage instead."
        if hint not in desc:
            additions.append(hint)
    if "session_search" in available:
        hint = " To recall past conversations, use session_search."
        if hint not in desc:
            additions.append(hint)
    if not additions:
        return td
    return _fn_def({**fn, "description": desc + "".join(additions)})


def _rewrite_skills_list(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Mention ``skill_view`` only when it is enabled."""
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    if "skill_view" in available:
        hint = " Use skill_view to read full instructions for a skill."
        if hint not in desc:
            return _fn_def({**fn, "description": desc + hint})
    return td


def _rewrite_skill_manage(
    td: dict[str, Any], available: set[str]
) -> Optional[dict[str, Any]]:
    """Mention ``skill_view`` only when it is enabled."""
    fn = td.get("function", {})
    desc = str(fn.get("description", ""))
    if "skill_view" in available:
        hint = " Inspect existing skills with skill_view first."
        if hint not in desc:
            return _fn_def({**fn, "description": desc + hint})
    return td


_DEFAULT_SCHEMA_REWRITERS: dict[str, SchemaRewriter] = {
    "terminal": _rewrite_terminal,
    "process_manage": _rewrite_process_manage,
    "write_file": _rewrite_write_file,
    "execute_code": _rewrite_execute_code,
    "delegate_task": _rewrite_delegate_task,
    "memory": _rewrite_memory,
    "skills_list": _rewrite_skills_list,
    "skill_manage": _rewrite_skill_manage,
}


def apply_dynamic_schemas(
    tool_defs: list[dict[str, Any]],
    *,
    extra_rewriters: Optional[Mapping[str, SchemaRewriter]] = None,
) -> list[dict[str, Any]]:
    """Apply cross-reference rewriters against the exact enabled tool snapshot."""
    rewriters: dict[str, SchemaRewriter] = dict(_DEFAULT_SCHEMA_REWRITERS)
    if extra_rewriters:
        rewriters.update(extra_rewriters)

    available = {
        str(t.get("function", {}).get("name") or "")
        for t in tool_defs
        if isinstance(t, dict)
    }
    out: list[dict[str, Any]] = []
    for td in tool_defs:
        name = str(td.get("function", {}).get("name") or "")
        rewriter = rewriters.get(name)
        if rewriter is not None:
            td = rewriter(td, available)
        if td is not None:
            out.append(td)
    return out


# ---------------------------------------------------------------------------
# Main per-registry schema resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedToolSurface:
    """Complete result of resolving an agent's tool surface without any global state."""

    tool_defs: list[dict[str, Any]]
    raw_tool_defs: list[dict[str, Any]]
    selected_names: tuple[str, ...]
    resolved_names: tuple[str, ...]
    assembly: Optional[AssemblyResult] = None


def resolve_tool_definitions_with_metadata(
    registry: ToolRegistry,
    *,
    ctx: Optional[ToolExecutionContext] = None,
    enabled_toolsets: Optional[Iterable[str]] = None,
    disabled_toolsets: Optional[Iterable[str]] = None,
    enabled_tools: Optional[Iterable[str]] = None,
    disabled_tools: Optional[Iterable[str]] = None,
    defer_tool_search: bool = False,
    tool_search_config: Optional[ToolSearchConfig] = None,
    context_length: Optional[int] = None,
    sanitize: bool = True,
    skip_tool_search_assembly: bool = False,
    extra_rewriters: Optional[Mapping[str, SchemaRewriter]] = None,
) -> ResolvedToolSurface:
    """Resolve schemas for one agent/turn from *registry* with zero global state."""
    selected = select_tool_names(
        registry,
        enabled_toolsets=enabled_toolsets,
        disabled_toolsets=disabled_toolsets,
        enabled_tools=enabled_tools,
        disabled_tools=disabled_tools,
    )
    raw_defs = registry.get_definitions(selected, ctx=ctx)
    rewritten = apply_dynamic_schemas(raw_defs, extra_rewriters=extra_rewriters)

    if sanitize:
        try:
            rewritten = sanitize_tool_schemas(rewritten)
        except Exception as exc:
            logger.warning("Schema sanitization skipped: %s", exc)

    resolved_names = tuple(
        str(td.get("function", {}).get("name") or "")
        for td in rewritten
        if isinstance(td, dict)
    )

    assembly: Optional[AssemblyResult] = None
    final_defs = list(rewritten)
    if not skip_tool_search_assembly:
        effective_ts_cfg = tool_search_config
        if effective_ts_cfg is None and defer_tool_search:
            effective_ts_cfg = ToolSearchConfig(enabled="on")
        if effective_ts_cfg is not None and effective_ts_cfg.enabled != "off":
            assembly = assemble_tool_defs(
                rewritten,
                context_length=context_length,
                config=effective_ts_cfg,
                registry=registry,
            )
            final_defs = list(assembly.tool_defs)

    return ResolvedToolSurface(
        tool_defs=final_defs,
        raw_tool_defs=list(rewritten),
        selected_names=tuple(selected),
        resolved_names=resolved_names,
        assembly=assembly,
    )


def resolve_tool_definitions(
    registry: ToolRegistry,
    *,
    ctx: Optional[ToolExecutionContext] = None,
    enabled_toolsets: Optional[Iterable[str]] = None,
    disabled_toolsets: Optional[Iterable[str]] = None,
    enabled_tools: Optional[Iterable[str]] = None,
    disabled_tools: Optional[Iterable[str]] = None,
    defer_tool_search: bool = False,
    tool_search_config: Optional[ToolSearchConfig] = None,
    context_length: Optional[int] = None,
    sanitize: bool = True,
    skip_tool_search_assembly: bool = False,
    extra_rewriters: Optional[Mapping[str, SchemaRewriter]] = None,
) -> list[dict[str, Any]]:
    """Resolve OpenAI-format tool definitions from *registry* for an API call."""
    return resolve_tool_definitions_with_metadata(
        registry,
        ctx=ctx,
        enabled_toolsets=enabled_toolsets,
        disabled_toolsets=disabled_toolsets,
        enabled_tools=enabled_tools,
        disabled_tools=disabled_tools,
        defer_tool_search=defer_tool_search,
        tool_search_config=tool_search_config,
        context_length=context_length,
        sanitize=sanitize,
        skip_tool_search_assembly=skip_tool_search_assembly,
        extra_rewriters=extra_rewriters,
    ).tool_defs


# Friendly alias matching legacy ergonomics (explicit registry required).
get_tool_definitions = resolve_tool_definitions

__all__ = [
    "ResolvedToolSurface",
    "SchemaRewriter",
    "TERMINAL_EXECUTE_CODE_HINT",
    "TERMINAL_FILE_TOOL_NAMES",
    "TERMINAL_FILE_TOOLS_HINT",
    "apply_dynamic_schemas",
    "collapse_const_unions",
    "get_tool_definitions",
    "normalize_type_array",
    "resolve_local_schema_ref",
    "resolve_tool_definitions",
    "resolve_tool_definitions_with_metadata",
    "sanitize_property_key",
    "sanitize_tool_schemas",
    "strip_nullable_unions",
    "strip_pattern_and_format",
    "strip_slash_enum",
    "unrename_tool_args",
]
