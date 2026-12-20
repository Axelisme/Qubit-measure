"""DeviceDialog apply-time expression, direct-value and validation contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import pytest
from qtpy.QtWidgets import QLabel
from zcu_tools.device import BaseDeviceInfo
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.device.sgs100a import (
    MAX_FREQ_HZ,
    MAX_POWER_DBM,
    MIN_POWER_DBM,
    RohdeSchwarzSGS100AInfo,
)
from zcu_tools.device.yoko import MAX_CURRENT, MAX_VOLTAGE, YOKOGS200Info
from zcu_tools.gui.session.device_models import SetupDeviceRequest
from zcu_tools.gui.session.expression import EvalRef
from zcu_tools.gui.session.ui.device_dialog import DeviceDialog
from zcu_tools.gui.session.ui.eval_field import EvalNumericField

from tests.gui._user_input import ComponentDriver
from tests.gui.session.ui._device_dialog_support import (
    apply_button,
    connected_snapshot,
    device_entry,
    device_list,
    device_panel,
    labelled_field,
    make_device_control,
    make_device_dialog,
    make_parameter_control,
)


def test_eval_apply_resolves_expression_to_float(qapp):
    """Eval mode: apply resolves the expression to a concrete float and passes it
    to start_setup_device. The resolved info.value must be a float, not an EvalRef."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control(flx_int=0.5)
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    # Switch value field to eval mode and type an expression
    labelled_field(panel, "Value:", EvalNumericField).load_expression(
        "general.ext.flx_int"
    )
    ctrl.read_context.reset_mock()

    apply_button(dialog).click()

    ctrl.read_context.assert_called_once()
    ctrl.start_setup_device.assert_called_once()
    (req,) = ctrl.start_setup_device.call_args.args
    assert isinstance(req, SetupDeviceRequest)
    assert req.name == "fd"
    assert isinstance(req.info, FakeDeviceInfo)
    assert req.info.value == pytest.approx(0.5)
    assert isinstance(req.info.value, float)


def test_eval_apply_fast_fails_on_undefined_name(qapp):
    """An undefined expression displays an error without submitting setup."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control()
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    labelled_field(panel, "Value:", EvalNumericField).load_expression("missing_var")

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_not_called()
    assert any("fd:" in label.text() for label in dialog.findChildren(QLabel))


def test_eval_apply_fast_fails_on_syntax_error(qapp):
    """Eval mode: apply with a syntax-error expression fast-fails."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control()
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    labelled_field(panel, "Value:", EvalNumericField).load_expression("r_f[")

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_not_called()


def test_eval_apply_no_context_fast_fails(qapp):
    """When the parameter provider raises (no active context), apply fast-fails."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_device_control()
    ctrl.read_context.side_effect = RuntimeError("no active context")
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    labelled_field(panel, "Value:", EvalNumericField).load_expression(
        "general.ext.flx_int"
    )

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_not_called()


def test_direct_mode_apply_unchanged(qapp):
    """Direct mode (no eval): apply behaviour is identical to the pre-eval baseline."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control()
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none", value=3.14)
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_called_once()
    (req,) = ctrl.start_setup_device.call_args.args
    assert isinstance(req, SetupDeviceRequest)
    assert req.name == "fd"
    assert isinstance(req.info, FakeDeviceInfo)
    # value should be the float passed through unchanged
    assert req.info.value == pytest.approx(3.14)
    ctrl.read_context.assert_not_called()


def test_eval_apply_out_of_range_fast_fails(qapp):
    """Eval mode: rampstep expression resolves to 0 (below minimum=1e-9) → fast-fail.

    This is the concrete ZeroDivisionError guard: eval must reject rampstep=0 at
    apply time before the value ever reaches the driver's ramp logic.
    """
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control(flx_int=0.0)  # flx_int evaluates to 0.0
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    # rampstep_field has a positive minimum; the expression evaluates to 0.0
    field = labelled_field(device_panel(dialog), "Ramp step:", EvalNumericField)
    field.load_expression("general.ext.flx_int")
    bounds = field.read_raw()
    assert isinstance(bounds, EvalRef)

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_not_called()
    assert (
        "fd: field 'rampstep': value 0.0 out of range "
        f"[{bounds.minimum}, {bounds.maximum}]"
    ) in [label.text() for label in dialog.findChildren(QLabel)]


_SGS100A = RohdeSchwarzSGS100AInfo(
    address="sim", output="on", freq_Hz=5e9, power_dBm=-20.0
)


_LEAVE_CASES = pytest.mark.parametrize(
    ("info", "label", "attr", "expression"),
    [
        pytest.param(_SGS100A, "Freq (Hz):", "freq_Hz", "6.2", id="frequency-below"),
        pytest.param(_SGS100A, "Freq (Hz):", "freq_Hz", "25e9", id="frequency-above"),
        pytest.param(
            _SGS100A, "Power (dBm):", "power_dBm", "15 + 20", id="power-above"
        ),
        pytest.param(
            _SGS100A, "Power (dBm):", "power_dBm", "28", id="power-above-driver-limit"
        ),
        pytest.param(_SGS100A, "Power (dBm):", "power_dBm", "-200", id="power-below"),
        pytest.param(
            FakeDeviceInfo(address="none", rampstep=0.5),
            "Ramp step:",
            "rampstep",
            "0",
            id="rampstep-zero",
        ),
    ],
)


def _single_device_control(info: BaseDeviceInfo) -> MagicMock:
    ctrl = make_device_control()
    ctrl.list_devices.return_value = [device_entry("dev", info.type)]
    ctrl.get_device_snapshot.return_value = connected_snapshot("dev", info)
    ctrl.get_device_info.return_value = info
    return ctrl


def _leave_out_of_range_expression(
    dialog: DeviceDialog, info: BaseDeviceInfo, label: str, expression: str, shots: Path
) -> ComponentDriver:
    """Type expression in the labelled field, switch it back and return its driver."""
    dialog.show()
    window = ComponentDriver(dialog)
    window.select_list_row(f"dev ({info.type})")
    field = ComponentDriver(
        labelled_field(device_panel(dialog), label, EvalNumericField)
    )
    field.invoke_context_action(object_name="eval.numeric", action="Use expression")
    field.enter_text(object_name="eval.expression", value=expression, commit=False)
    preview = field.observe(object_name="eval.preview")
    assert preview.tooltip.startswith("out of range")
    window.screenshot(shots / "01-expression.png")
    field.invoke_context_action(
        object_name="eval.expression", action="Use direct value"
    )
    window.screenshot(shots / "02-direct.png")
    return field


@_LEAVE_CASES
def test_leaving_out_of_range_expression_shows_previous_value(
    qapp, tmp_path: Path, info: BaseDeviceInfo, label: str, attr: str, expression: str
) -> None:
    """The operator sees the value from before the expression, also after Apply."""
    dialog = make_device_dialog(_single_device_control(info))
    try:
        field = _leave_out_of_range_expression(
            dialog, info, label, expression, tmp_path
        )
        shown = field.text_input(object_name="qt_spinbox_lineedit").text
        assert float(shown) == getattr(info, attr)

        window = ComponentDriver(dialog)
        window.click("Apply Changes")
        window.screenshot(tmp_path / "03-applied.png")
        shown = field.text_input(object_name="qt_spinbox_lineedit").text
        assert float(shown) == getattr(info, attr)
    finally:
        dialog.close()
        dialog.deleteLater()


@_LEAVE_CASES
def test_leaving_out_of_range_expression_requests_previous_value(
    qapp, tmp_path: Path, info: BaseDeviceInfo, label: str, attr: str, expression: str
) -> None:
    """The device control never receives a range limit the operator did not enter."""
    ctrl = _single_device_control(info)
    dialog = make_device_dialog(ctrl)
    try:
        _leave_out_of_range_expression(dialog, info, label, expression, tmp_path)
        ComponentDriver(dialog).click("Apply Changes")
        (request,) = ctrl.start_setup_device.call_args.args
        assert getattr(request.info, attr) == getattr(info, attr)
    finally:
        dialog.close()
        dialog.deleteLater()


def _yoko(mode: Literal["current", "voltage"], value: float) -> YOKOGS200Info:
    return YOKOGS200Info(address="sim", mode=mode, output="on", value=value)


def test_yoko_apply_without_edit_keeps_readback(qapp, tmp_path: Path) -> None:
    info = _yoko("current", 0.00123456)
    ctrl = _single_device_control(info)
    dialog = make_device_dialog(ctrl)
    try:
        dialog.show()
        window = ComponentDriver(dialog)
        window.select_list_row("dev (YOKOGS200)")
        window.screenshot(tmp_path / "01-selected.png")
        window.click("Apply Changes")
        window.screenshot(tmp_path / "02-applied.png")
        (request,) = ctrl.start_setup_device.call_args.args
        assert request.info == info
    finally:
        dialog.close()
        dialog.deleteLater()


def test_yoko_keeps_typed_digits_below_one_microamp(qapp, tmp_path: Path) -> None:
    ctrl = _single_device_control(_yoko("current", 0.0))
    dialog = make_device_dialog(ctrl)
    try:
        dialog.show()
        window = ComponentDriver(dialog)
        window.select_list_row("dev (YOKOGS200)")
        window.enter_text(
            object_name="qt_spinbox_lineedit", value="0.00234567", commit=False
        )
        window.screenshot(tmp_path / "01-entered.png")
        window.click("Apply Changes")
        window.screenshot(tmp_path / "02-applied.png")
        (request,) = ctrl.start_setup_device.call_args.args
        assert request.info.value == 0.00234567
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize(
    ("info", "label", "attr", "entered", "reason", "corrected"),
    [
        pytest.param(
            _yoko("current", 0.001),
            "Value:",
            "value",
            "0.5",
            f"Value error, value exceeds current output limit {MAX_CURRENT}",
            "0.01",
            id="yoko-current",
        ),
        pytest.param(
            _yoko("voltage", 0.001),
            "Value:",
            "value",
            "25",
            f"Value error, value exceeds voltage output limit {MAX_VOLTAGE}",
            "2",
            id="yoko-voltage",
        ),
        pytest.param(
            _SGS100A,
            "Freq (Hz):",
            "freq_Hz",
            "25000000000",
            f"freq_Hz: Input should be less than or equal to {MAX_FREQ_HZ:.0f}",
            "6000000000",
            id="sgs100a-frequency",
        ),
        pytest.param(
            _SGS100A,
            "Power (dBm):",
            "power_dBm",
            "28",
            f"power_dBm: Input should be less than or equal to {MAX_POWER_DBM:.0f}",
            "20",
            id="sgs100a-power-28",
        ),
        pytest.param(
            _SGS100A,
            "Power (dBm):",
            "power_dBm",
            "35",
            f"power_dBm: Input should be less than or equal to {MAX_POWER_DBM:.0f}",
            "25",
            id="sgs100a-power-35",
        ),
        pytest.param(
            _SGS100A,
            "Power (dBm):",
            "power_dBm",
            "-130",
            f"power_dBm: Input should be greater than or equal to {MIN_POWER_DBM:.0f}",
            "-120",
            id="sgs100a-power-below",
        ),
        pytest.param(
            FakeDeviceInfo(address="none", rampstep=0.5),
            "Ramp step:",
            "rampstep",
            "0",
            "rampstep: Input should be greater than 0",
            "0.25",
            id="fake-rampstep",
        ),
    ],
)
def test_typed_value_outside_device_limits_is_explained_and_not_sent(
    qapp,
    tmp_path: Path,
    info: BaseDeviceInfo,
    label: str,
    attr: str,
    entered: str,
    reason: str,
    corrected: str,
) -> None:
    """The field keeps what was typed; only an accepted value reaches the device."""
    ctrl = _single_device_control(info)
    dialog = make_device_dialog(ctrl)
    try:
        dialog.show()
        window = ComponentDriver(dialog)
        window.select_list_row(f"dev ({info.type})")
        field = ComponentDriver(
            labelled_field(device_panel(dialog), label, EvalNumericField)
        )
        field.enter_text(object_name="qt_spinbox_lineedit", value=entered, commit=False)
        window.screenshot(tmp_path / "01-entered.png")
        shown = field.text_input(object_name="qt_spinbox_lineedit").text
        assert float(shown) == float(entered)

        window.click("Apply Changes")
        window.screenshot(tmp_path / "02-rejected.png")
        window.observe(f"dev: {reason}")  # LookupError unless the reason is visible.
        ctrl.start_setup_device.assert_not_called()

        field.enter_text(
            object_name="qt_spinbox_lineedit", value=corrected, commit=False
        )
        window.click("Apply Changes")
        window.screenshot(tmp_path / "03-corrected.png")
        (request,) = ctrl.start_setup_device.call_args.args
        assert getattr(request.info, attr) == float(corrected)
        with pytest.raises(LookupError):
            window.observe(f"dev: {reason}")
    finally:
        dialog.close()
        dialog.deleteLater()


def test_eval_apply_in_range_sends_setup(qapp):
    """Eval mode: rampstep expression resolves within [1e-9, 1e9] → setup dispatched."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control(flx_int=0.001)  # 0.001 is within [1e-9, 1e9]
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    labelled_field(panel, "Ramp step:", EvalNumericField).load_expression(
        "general.ext.flx_int"
    )

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_called_once()
    (req,) = ctrl.start_setup_device.call_args.args
    assert isinstance(req, SetupDeviceRequest)
    assert req.name == "fd"
    assert isinstance(req.info, FakeDeviceInfo)
    assert req.info.rampstep == pytest.approx(0.001)


def test_choice_field_unaffected_by_eval_mode(qapp):
    """The 'output' combo (choice field) is never wrapped in EvalRef regardless
    of whether any numeric field is in eval mode."""
    from zcu_tools.device.fake import FakeDeviceInfo

    ctrl = make_parameter_control()
    ctrl.list_devices.return_value = [device_entry("fd")]
    info = FakeDeviceInfo(address="none", output="on")
    ctrl.get_device_snapshot.return_value = connected_snapshot("fd", info)
    ctrl.get_device_info.return_value = info

    dialog = make_device_dialog(ctrl)
    device_list(dialog).setCurrentRow(0)

    panel = device_panel(dialog)
    labelled_field(panel, "Value:", EvalNumericField).load_expression(
        "general.ext.flx_int"
    )

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_called_once()
    (req,) = ctrl.start_setup_device.call_args.args
    assert req.info.output == "on"  # choice field passes through as plain string
