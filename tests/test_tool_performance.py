"""Equivalence and ownership checks for the simple tool schema path."""

import copy
import json

import pytest
from hermes_core.tools import ToolRegistry, register_builtin_tools, schemas


def test_builtin_definitions_match_full_sanitizer(monkeypatch):
    registry = ToolRegistry()
    register_builtin_tools(registry)
    definitions = schemas.apply_dynamic_schemas(registry.get_definitions())
    assert any(schemas._can_sanitize_once(tool) for tool in definitions)
    fast = schemas.sanitize_tool_schemas(definitions)
    monkeypatch.setattr(schemas, "_can_sanitize_once", lambda tool: False)
    full = schemas.sanitize_tool_schemas(definitions)
    assert json.dumps(fast) == json.dumps(full)


def test_simple_schema_rewrites_and_detaches_dynamic_parameters():
    registry = ToolRegistry()
    params = {
        "properties": {
            "x y": {"type": "string", "enum": ["a", "b"], "required": True},
            "x_y": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["x_y"],
        "not": {"type": "null"},
    }
    registry.register(
        "status",
        "sample",
        {},
        lambda: None,
        dynamic_schema_overrides=lambda: {"parameters": params},
    )
    original = copy.deepcopy(params)
    assert schemas._can_sanitize_once(registry.definition_for("status"))
    result = schemas.resolve_tool_definitions(registry)[0]["function"]["parameters"]
    assert result["required"] == ["x_y", "x_y_2"]
    assert "not" not in result
    result["required"].clear()
    result["properties"]["x_y_2"]["enum"].append("c")
    result["properties"]["x_y"]["items"]["properties"]["new"] = {}
    assert params == original
    params["required"] = ["x y"]
    updated = schemas.resolve_tool_definitions(registry)[0]["function"]["parameters"]
    assert updated["required"] == ["x_y_2"]


@pytest.mark.parametrize(
    ("prop", "expected"),
    [
        ({"type": ["integer", "string"]}, {"anyOf": [{"type": "integer"}, {"type": "string"}]}),
        ({"$ref": "#/$defs/x", "default": "x"}, {"$ref": "#/$defs/x"}),
        ({"anyOf": [{"type": "null"}, {"type": "string"}]}, {"type": "string", "nullable": True}),
        ({"oneOf": [{"const": 1}, {"const": 2}]}, {"type": "integer", "enum": [1, 2]}),
    ],
)
def test_complex_properties_keep_full_rewriters(prop, expected):
    tool = {"function": {"name": "sample", "parameters": {"properties": {"item": prop}}}}
    result = schemas.sanitize_tool_schemas([tool])[0]["function"]["parameters"]
    assert result["properties"]["item"] == expected


def test_mutable_extensions_and_shared_containers_are_detached():
    shared = {"notes": ["a"]}
    tool = {"function": {"parameters": {"default": {"left": shared, "right": shared}}}}
    for extra in ({}, {"metadata": shared}):
        wrapper = {**tool, **extra}
        result = schemas.sanitize_tool_schemas([wrapper])[0]
        default = result["function"]["parameters"]["default"]
        default["left"]["notes"].append("b")
        assert default["right"]["notes"] == ["a"]
        if extra:
            result["metadata"]["notes"].clear()
        assert shared["notes"] == ["a"]
