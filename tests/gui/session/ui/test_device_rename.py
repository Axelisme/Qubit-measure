"""Device rename acceptance with real keyboard/mouse input and synthetic drivers."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from zcu_tools.device import DeviceManager, FakeDevice
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.device_control import DeviceControlFacet
from zcu_tools.gui.session.hardware_gate import RunBlocksHardwareGate
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.operation_runner import (
    OperationInfrastructure,
    OperationRunner,
)
from zcu_tools.gui.session.services.device import DeviceService, DisconnectDeviceRequest
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.session.ui.device_dialog import DeviceDialog

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.session.ui._device_dialog_support import confirm_device_action


@pytest.fixture
def rename_ui(qapp, request: pytest.FixtureRequest) -> Iterator[ComponentDriver]:
    state = SessionState(SessionEnv(parameters=None, soc=None, soccfg=None))
    bus = BaseEventBus()
    gate = RunBlocksHardwareGate(run_kinds=("run",), bus=bus)
    handles = OperationHandles()
    background = BackgroundRunner()
    progress = ProgressService(QtProgressTransport())
    runner = OperationRunner(gate, handles, progress, background, bus)
    manager = DeviceManager()
    drivers = {
        name: FakeDevice(address=name, fast_mode=True)
        for name in ("live", "old", "occupied")
    }
    for name, driver in drivers.items():
        manager.register_device(name, driver)
    device = DeviceService(
        bus,
        state,
        OperationInfrastructure(
            gate=gate, background=background, runner=runner, handles=handles
        ),
        driver_factory=lambda type_name, address: drivers[address],
        device_registry=manager,
    )
    device.publish_initial_devices()
    for name in ("old", "occupied"):
        token = device.start_disconnect_device(DisconnectDeviceRequest(name))
        qt_until(
            lambda token=token: handles.outcome(token) is not None,
            label="published device disconnected",
        )
    facet = DeviceControlFacet(bus=bus, device=device, progress=progress)
    dialog = DeviceDialog(facet, parameter_provider=lambda: None)
    if getattr(request, "param", False):
        dialog.set_read_only(read_only=True)
    try:
        dialog.show()
        qapp.processEvents()
        yield ComponentDriver(dialog)
    finally:
        dialog.close()
        assert background.quiesce(timeout_ms=30_000)
        dialog.deleteLater()
        manager.close_all_devices()


def _visible_text(ui: ComponentDriver) -> str:
    return "\n".join(widget.text for widget in ui.visible().widgets)


@pytest.mark.parametrize("rename_ui", [True], indirect=True)
def test_readonly_device_dialog_disables_rename(
    rename_ui: ComponentDriver,
) -> None:
    ui = rename_ui
    ui.select_list_row("old (FakeDevice) [not connected]")
    assert any(widget.text == "Rename" for widget in ui.visible().widgets)
    assert not ui.observe("Rename").enabled
    assert not ui.observe(object_name="device_rename_name").enabled
    ui.click("Close")


def test_disconnected_device_can_be_renamed_and_reconnected(
    rename_ui: ComponentDriver,
) -> None:
    ui = rename_ui
    ui.select_list_row("live (FakeDevice)")
    assert any(widget.text == "Rename" for widget in ui.visible().widgets)
    assert not ui.observe("Rename").enabled
    assert "Disconnect" in ui.observe("Rename").tooltip
    ui.select_list_row("old (FakeDevice) [not connected]")
    assert ui.observe("Rename").enabled
    ui.click("Rename")
    assert "must not be empty" in _visible_text(ui)
    ui.enter_text(object_name="device_rename_name", value="occupied", commit=False)
    ui.click("Rename")
    assert "already in use" in _visible_text(ui)
    assert any(row.text == "old (FakeDevice) [not connected]" for row in ui.list_rows())
    ui.enter_text(object_name="device_rename_name", value="renamed", commit=False)
    ui.click("Rename")
    assert any(
        row.text == "renamed (FakeDevice) [not connected]" and row.selected
        for row in ui.list_rows()
    )
    assert "Aliases are unchanged" in _visible_text(ui)
    ui.click("Reconnect")
    qt_until(
        lambda: (
            any(row.text == "renamed (FakeDevice)" for row in ui.list_rows())
            or "Failed" in _visible_text(ui)
        ),
        label="renamed synthetic device reconnect",
    )
    assert any(row.text == "renamed (FakeDevice)" for row in ui.list_rows())
    assert not ui.observe("Rename").enabled
    ui.click("Drop")
    confirm_device_action("Drop")
    qt_until(
        lambda: any(
            row.text == "renamed (FakeDevice) [not connected]" for row in ui.list_rows()
        ),
        label="renamed synthetic device disconnect",
    )
    assert ui.observe("Rename").enabled
    ui.click("Close")
