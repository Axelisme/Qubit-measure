"""Connecting the board, and reading and setting devices, over RPC."""

import time

import pytest
import zcu_tools.qick_remote as qick_remote
from zcu_tools.device import FakeDevice
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import load_soccfg

from ._helpers import await_operation
from ._point_application import PointApplication


def test_connect_replies_with_the_board_and_leaves_nothing_behind_when_it_fails(
    application: PointApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))

    def offline_proxy(ip: str, port: int) -> tuple[object, object]:
        if (ip, port) != ("192.0.2.1", 8888):
            raise OSError("no board answers")
        return board.soc, board.soccfg

    monkeypatch.setattr(qick_remote, "make_soc_proxy", offline_proxy)
    monkeypatch.setattr(qick_remote, "release_soc_proxy", lambda soc: None)

    failed = application.refusal("soc.connect", {"ip": "192.0.2.9", "port": 8888})
    assert "no board answers" in str(failed["message"])
    assert application.result("state.readiness", {})["soc"] is False
    assert application.refusal("soc.info", {})["code"] == "precondition_failed"

    connected = application.result("soc.connect", {"ip": "192.0.2.1", "port": 8888})
    assert application.result("state.readiness", {})["soc"] is True
    info = application.result("soc.info", {})
    assert connected == {"soc": {"description": info["description"]}}
    assert info == {
        "address": "192.0.2.1",
        "port": 8888,
        "description": info["description"],
    }
    for part in ("QICK running on", "Generators", "Readouts"):
        assert part in str(info["description"])

    full = application.result("soc.info", {"include_cfg": True})
    assert isinstance(full["cfg"], dict) and "fs" in full["cfg"]["gens"][0]


def register(application: PointApplication, device: FakeDevice) -> None:
    application.controller.session_services.device.register_device("bias", device)


def read(application: PointApplication) -> dict[str, object]:
    snapshot = application.result("device.snapshot", {"name": "bias"})["snapshot"]
    assert isinstance(snapshot, dict)
    return snapshot


def set_up(application: PointApplication, cfg: dict[str, object]) -> int:
    started = application.result("device.setup", {"name": "bias", "cfg": cfg})
    operation_id = started["operation_id"]
    assert isinstance(operation_id, int)
    return operation_id


def test_device_reads_describe_every_setting(application: PointApplication) -> None:
    register(application, FakeDevice(fast_mode=True, value_unit="V"))
    assert application.result("device.list", {}) == {
        "devices": [{"name": "bias", "type_name": "FakeDevice", "status": "connected"}]
    }
    snapshot = read(application)
    fields = snapshot.pop("fields")
    info = snapshot.pop("info")
    assert snapshot == {
        "name": "bias",
        "type_name": "FakeDevice",
        "address": "none",
        "status": "connected",
        "error": None,
        "unit": "V",
    }
    assert isinstance(info, dict) and (info["value"], info["value_unit"]) == (0.0, "V")
    assert isinstance(fields, list)
    by_name = {field.pop("name"): field for field in fields}
    assert by_name["value"] == {"type": "float", "current": 0.0, "settable": True}
    assert by_name["label"] == {"type": "str", "current": None, "settable": True}
    assert by_name["output"] == {
        "type": "enum",
        "choices": ["on", "off"],
        "current": "off",
        "settable": True,
    }
    fixed = {name for name, field in by_name.items() if not field["settable"]}
    assert fixed == {"type", "address"}
    unknown = application.refusal("device.snapshot", {"name": "missing"})
    assert unknown["code"] == "invalid_params"


def test_setting_the_wire_cannot_describe_is_an_error(
    application: PointApplication,
) -> None:
    class TraceInfo(FakeDeviceInfo):
        samples: list[int] = []

    class TraceDevice(FakeDevice):
        info_model = TraceInfo

        def get_info(self) -> TraceInfo:
            return TraceInfo(address="none")

    register(application, TraceDevice(fast_mode=True))
    error = application.refusal("device.snapshot", {"name": "bias"})
    assert "no wire type" in str(error["message"])


def test_setup_takes_the_request_whole_and_fills_nothing_from_the_device(
    application: PointApplication,
) -> None:
    device = FakeDevice(fast_mode=True)
    device.set_value(9.0)
    register(application, device)
    full: dict[str, object] = {"address": "none", "value": 1.0}
    for cfg, named in (
        ({"value": 1.0}, "address"),
        ({**full, "extra": 2}, "extra"),
        ({**full, "type": "YOKOGS200"}, "FakeDevice"),
        ({**full, "value": "1"}, "value"),
    ):
        error = application.refusal("device.setup", {"name": "bias", "cfg": cfg})
        assert error["code"] == "invalid_params", cfg
        assert named in str(error["message"])
    missing = application.refusal("device.setup", {"name": "missing", "cfg": full})
    assert missing["code"] == "precondition_failed"
    assert device.get_value() == 9.0

    operation_id = set_up(application, {"address": "none", "output": "on"})
    await_operation(application.client, operation_id)

    info = read(application)["info"]
    assert isinstance(info, dict) and (info["value"], info["output"]) == (0.0, "on")
    assert device.get_value() == 0.0


def test_ramp_can_be_followed_and_cancelled(application: PointApplication) -> None:
    register(application, FakeDevice(fast_mode=False))
    before = read(application)
    ramp: dict[str, object] = {"address": "none", "value": 0.25, "rampstep": 1e-5}
    operation = {"operation_id": set_up(application, ramp)}

    during = read(application)
    assert during == before | {"status": "setting_up"}
    deadline = time.monotonic() + 30
    while not application.result("operation.progress", operation)["active"]:
        assert time.monotonic() < deadline, "the ramp never showed its progress"
    cancelled = application.result("operation.cancel", operation)
    assert cancelled == {"status": "cancelling"}

    ended = await_operation(application.client, operation["operation_id"])
    assert ended["result"] == {"reason": "completed", "status": "cancelled"}
    assert read(application)["status"] == "connected"
