"""DeviceDialog apply-time expression, direct-value and validation contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
from qtpy.QtWidgets import QLabel
from zcu_tools.device import BaseDeviceInfo
from zcu_tools.device.fake import FakeDeviceInfo
from zcu_tools.device.sgs100a import RohdeSchwarzSGS100AInfo
from zcu_tools.gui.session.device_models import SetupDeviceRequest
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

    panel = device_panel(dialog)
    # rampstep_field has minimum=1e-9; expression evaluates to 0.0 → below minimum
    labelled_field(panel, "Ramp step:", EvalNumericField).load_expression(
        "general.ext.flx_int"
    )

    apply_button(dialog).click()

    ctrl.start_setup_device.assert_not_called()
    assert "fd: field 'rampstep': value 0.0 out of range [1e-09, 1000000000.0]" in [
        label.text() for label in dialog.findChildren(QLabel)
    ]


_SGS100A = RohdeSchwarzSGS100AInfo(
    address="sim", output="on", freq_Hz=5e9, power_dBm=-20.0
)


@pytest.mark.parametrize(
    ("info", "label", "attr", "expression"),
    [
        pytest.param(_SGS100A, "Freq (Hz):", "freq_Hz", "6.2", id="frequency-below"),
        pytest.param(_SGS100A, "Freq (Hz):", "freq_Hz", "25e9", id="frequency-above"),
        pytest.param(
            _SGS100A, "Power (dBm):", "power_dBm", "15 + 20", id="power-above"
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
def test_leaving_out_of_range_expression_keeps_previous_value(
    qapp, tmp_path: Path, info: BaseDeviceInfo, label: str, attr: str, expression: str
) -> None:
    """The device never receives a range limit that the operator did not enter."""
    previous = getattr(info, attr)
    ctrl = make_device_control()
    ctrl.list_devices.return_value = [device_entry("dev", info.type)]
    ctrl.get_device_snapshot.return_value = connected_snapshot("dev", info)
    ctrl.get_device_info.return_value = info
    dialog = make_device_dialog(ctrl)
    try:
        dialog.show()
        device_list(dialog).setCurrentRow(0)
        field = ComponentDriver(
            labelled_field(device_panel(dialog), label, EvalNumericField)
        )
        window = ComponentDriver(dialog)

        field.invoke_context_action(object_name="eval.numeric", action="Use expression")
        field.enter_text(object_name="eval.expression", value=expression, commit=False)
        assert field.observe(object_name="eval.preview").tooltip.startswith(
            "out of range"
        )
        window.screenshot(tmp_path / "01-expression.png")

        field.invoke_context_action(
            object_name="eval.expression", action="Use direct value"
        )
        window.screenshot(tmp_path / "02-direct.png")
        shown = field.text_input(object_name="qt_spinbox_lineedit").text
        assert float(shown) == previous

        window.click("Apply Changes")
        window.screenshot(tmp_path / "03-applied.png")
        (request,) = ctrl.start_setup_device.call_args.args
        assert getattr(request.info, attr) == previous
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
