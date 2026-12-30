"""Unit tests for wire.py field validators and request envelope parsing.

Exercises the strict field validators (require_*, optional_*) and
parse_request that guard the raw RPC params dict before any controller is
touched. The domain ``coerce_*`` builders that compose these primitives live in
dispatch.py and are tested in ``test_dispatch_coerce.py``.
"""

from __future__ import annotations

import pytest
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.remote.wire import (
    Response,
    optional_bool,
    optional_int,
    optional_str,
    parse_request,
    require_int,
    require_str,
)

# ---------------------------------------------------------------------------
# require_str
# ---------------------------------------------------------------------------


def testrequire_str_ok():
    assert require_str({"k": "hello"}, "k") == "hello"


def testrequire_str_missing():
    with pytest.raises(RemoteError) as exc_info:
        require_str({}, "k")
    assert exc_info.value.code == ErrorCode.INVALID_PARAMS


def testrequire_str_not_string():
    with pytest.raises(RemoteError):
        require_str({"k": 123}, "k")


def testrequire_str_empty():
    with pytest.raises(RemoteError):
        require_str({"k": ""}, "k")


# ---------------------------------------------------------------------------
# require_int
# ---------------------------------------------------------------------------


def testrequire_int_ok():
    assert require_int({"k": 42}, "k") == 42


def testrequire_int_rejects_bool():
    # bool is a subclass of int — must be explicitly rejected
    with pytest.raises(RemoteError):
        require_int({"k": True}, "k")


def testrequire_int_rejects_float():
    with pytest.raises(RemoteError):
        require_int({"k": 3.14}, "k")


def testrequire_int_rejects_none():
    with pytest.raises(RemoteError):
        require_int({}, "k")


# ---------------------------------------------------------------------------
# optional_bool
# ---------------------------------------------------------------------------


def testoptional_bool_default():
    assert optional_bool({}, "k", default=True) is True
    assert optional_bool({}, "k", default=False) is False


def testoptional_bool_ok():
    assert optional_bool({"k": False}, "k", default=True) is False


def testoptional_bool_not_bool():
    with pytest.raises(RemoteError):
        optional_bool({"k": "yes"}, "k", default=True)


# ---------------------------------------------------------------------------
# optional_str / optional_int
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("params", [{}, {"k": None}])
def test_optional_values_treat_null_as_absent(params):
    assert optional_str(params, "k") is None
    assert optional_int(params, "k") is None


def test_optional_str_keeps_empty_text():
    assert optional_str({"k": ""}, "k") == ""


@pytest.mark.parametrize(("read", "value"), [(optional_str, 1), (optional_int, True)])
def test_optional_values_reject_another_type(read, value):
    with pytest.raises(RemoteError) as caught:
        read({"k": value}, "k")
    assert caught.value.code == ErrorCode.INVALID_PARAMS


# ---------------------------------------------------------------------------
# Response.to_wire
# ---------------------------------------------------------------------------


def test_response_to_wire_ok():
    r = Response(id="1", ok=True, result={"val": 42})
    wire = r.to_wire()
    assert wire["ok"] is True
    assert wire["result"] == {"val": 42}
    assert "error" not in wire


def test_response_to_wire_error():
    from zcu_tools.gui.remote.errors import ErrorEnvelope

    env = ErrorEnvelope(code=ErrorCode.INVALID_PARAMS, message="bad")
    r = Response(id="2", ok=False, error=env)
    wire = r.to_wire()
    assert wire["ok"] is False
    assert "error" in wire


# ---------------------------------------------------------------------------
# parse_request
# ---------------------------------------------------------------------------


def test_parse_request_params_not_dict():
    with pytest.raises(RemoteError):
        parse_request({"id": "1", "method": "foo", "params": [1, 2]})


def test_parse_request_default_empty_params():
    req = parse_request({"id": "1", "method": "foo"})
    assert req.params == {}
