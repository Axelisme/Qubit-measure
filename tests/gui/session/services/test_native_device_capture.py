"""Cached native device info is captured by the session owner without I/O."""

import pytest
from zcu_tools.device.base import BaseDeviceInfo
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.gui.session.state import DeviceState, DeviceStatus

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui.app.measure.services._workflow_harness import StartHarness


def test_capture_uses_cached_native_models_not_live_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = StartHarness()
    service = harness.services.device
    harness.publish_devices("flux")
    assert harness.state.get_device("flux") is not None
    harness.state.set_device_info("flux", FakeDeviceInfo(address="none", value=0.12))
    driver = service.get_connected_devices()["flux"]

    def forbid_read() -> FakeDeviceInfo:
        raise AssertionError("cached capture read the driver")

    monkeypatch.setattr(driver, "get_info", forbid_read)
    captured = service.capture_native_device_info()
    assert tuple(captured) == ("flux",)
    assert isinstance(captured["flux"], FakeDeviceInfo)
    assert captured["flux"].model_dump()["value"] == 0.12
    assert harness.handles.live_count() == 0
    assert not harness.gate.snapshot()


def test_remembered_devices_are_not_startup_provenance() -> None:
    harness = StartHarness()
    harness.state.put_device(
        DeviceState(
            name="remembered",
            type_name="FakeDevice",
            address="none",
            status=DeviceStatus.MEMORY_ONLY,
            remember=True,
        )
    )
    assert harness.services.device.capture_native_device_info() == {}


@pytest.mark.parametrize(
    "info",
    [
        None,
        BaseDeviceInfo(address="none", type="unsupported"),
    ],
)
def test_live_device_without_native_cached_info_fails_instead_of_disappearing(
    info: BaseDeviceInfo | None,
) -> None:
    harness = StartHarness()
    harness.state.put_device(
        DeviceState(
            name="flux",
            type_name="FakeDevice",
            address="none",
            status=DeviceStatus.CONNECTED,
            remember=False,
            info=info,
        )
    )
    with pytest.raises(ValueError, match=".+"):
        harness.services.device.capture_native_device_info()


def test_read_connected_devices_commits_each_value_until_the_first_failure() -> None:
    harness = StartHarness()
    service = harness.services.device
    first, failed, last = SnapshotDevice(), SnapshotDevice(), SnapshotDevice()
    for name, device in (("first", first), ("failed", failed), ("last", last)):
        service.register_device(name, device)
        device.value = 0.25
        device.events.clear()
    failed.read_failure = OSError("no response")

    with pytest.raises(FailedPreconditionError, match="failed.*no response") as caught:
        service.read_connected_devices()

    assert caught.value.reason_code == "device_read_failed"
    assert caught.value.__cause__ is failed.read_failure
    assert first.events == failed.events == ["read"]
    assert last.events == []
    assert service.get_cached_device_value("first") == 0.25
    assert service.get_cached_device_value("failed") == 0.0
    assert service.get_cached_device_value("last") == 0.0

    failed.read_failure = None
    for device in (first, failed, last):
        device.events.clear()
    service.read_connected_devices()
    assert first.events == failed.events == last.events == ["read"]
    assert service.get_cached_device_value("failed") == 0.25
    assert service.get_cached_device_value("last") == 0.25


@pytest.mark.parametrize("kind", ["run", "workflow", "device"])
def test_read_connected_devices_admission_checks_all_hardware_before_reading(
    kind: str,
) -> None:
    harness = StartHarness()
    service = harness.services.device
    harness.gate.register(
        1,
        kind,
        owner_id="other",
        origin_kind="user",
        note="test hold",
        resource_id="other" if kind == "device" else None,
    )
    try:
        # Without connected devices the same hold is irrelevant.
        service.read_connected_devices()
    finally:
        harness.gate.release(1)
    driver = SnapshotDevice()
    service.register_device("first", driver)
    driver.events.clear()
    harness.gate.register(
        2,
        kind,
        owner_id="other",
        origin_kind="user",
        note="test hold",
        resource_id="other" if kind == "device" else None,
    )
    try:
        with pytest.raises(OperationConflictError) as caught:
            service.read_connected_devices()
        assert str(caught.value) == (
            f"Cannot read connected devices: {kind} is active for 'other'."
        )
        assert caught.value.reason_code == "device_busy"
        cause = caught.value.__cause__
        assert isinstance(cause, OperationConflictError)
        assert str(cause) == f"Cannot start device: {kind} is active for 'other'"
        assert driver.events == []
    finally:
        harness.gate.release(2)
