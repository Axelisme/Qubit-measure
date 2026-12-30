"""Regression tests for ARRAY params in param_spec.

Root cause: J.JSON emits no "type" key in the MCP inputSchema, so MCP clients
stringify the whole array.  J.ARRAY must emit {"type": "array", "items":
{"type": "string"}} so the client passes the list through untouched.

Two invariants pinned here:
  1. build_input_schema emits {"type": "array"} for ARRAY params.
  2. validate_params rejects a stringified array instead of splitting it.
"""

from __future__ import annotations

import pytest
from zcu_tools.gui.remote.param_spec import (
    JsonType,
    ParamSpec,
    build_input_schema,
    schema_property,
    validate_params,
)

# ---------------------------------------------------------------------------
# Invariant 1: schema_property / build_input_schema for ARRAY
# ---------------------------------------------------------------------------


def test_array_schema_property_has_type_array():
    """ARRAY must emit {"type": "array"} so the MCP client does not stringify."""
    prop = schema_property(ParamSpec("paths", JsonType.ARRAY))
    assert prop.get("type") == "array"


def test_array_schema_property_has_string_items():
    """items must be {"type": "string"} — all current ARRAY params are string lists."""
    prop = schema_property(ParamSpec("paths", JsonType.ARRAY))
    assert prop.get("items") == {"type": "string"}


def test_array_schema_property_keeps_description():
    prop = schema_property(ParamSpec("ids", JsonType.ARRAY, description="some ids"))
    assert prop.get("description") == "some ids"
    assert prop.get("type") == "array"


def test_build_input_schema_marks_array_param():
    specs = (
        ParamSpec("paths", JsonType.ARRAY, required=True),
        ParamSpec("mode", JsonType.STRING, required=False, default="write"),
    )
    schema = build_input_schema(specs)
    props = schema["properties"]
    assert isinstance(props, dict)
    paths_prop = props["paths"]
    assert isinstance(paths_prop, dict)
    assert paths_prop.get("type") == "array"
    assert paths_prop.get("items") == {"type": "string"}
    assert schema.get("required") == ["paths"]


# ---------------------------------------------------------------------------
# Invariant 2: a stringified array is rejected
# ---------------------------------------------------------------------------


def test_array_param_rejects_a_stringified_array():
    """If MCP somehow sends a stringified array (the pre-fix failure mode),
    validate_params with ARRAY must reject it, not silently char-split."""
    specs = (ParamSpec("paths", JsonType.ARRAY),)
    stringified = "['lib/foo', 'lib/bar']"
    from zcu_tools.gui.remote.errors import RemoteError

    with pytest.raises(RemoteError, match="must be a list"):
        validate_params(specs, {"paths": stringified})
