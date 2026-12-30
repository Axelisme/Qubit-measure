"""Replayable synthetic readout and writeback component scenarios."""

from contextlib import contextmanager
from unittest.mock import MagicMock

from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget
from zcu_tools.cfg_model import (
    ConfigBase,
    ConstWaveformCfg,
    MuxReadoutCfg,
    MuxReadoutSpec,
    MuxReadoutTone,
    PulseReadoutCfg,
    PulseReadoutSpec,
    Template,
    TemplateDef,
)
from zcu_tools.gui.app.measure.writeback import ModuleWriteback, WritebackValues
from zcu_tools.gui.app.measure.writeback.widget import WritebackWidget
from zcu_tools.gui.form import FormEnv, FormState
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.session.library_entry import ModuleEntryForm
from zcu_tools.gui.widgets.form import FormEditor

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._cfg_fakes import parameter_capture


class PulsePlan(ConfigBase):
    readout: PulseReadoutCfg


class MuxPlan(ConfigBase):
    readout: MuxReadoutCfg


def pulse_spec() -> PulseReadoutSpec:
    return PulseReadoutSpec(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=6000.0,
        gain=0.2,
        ro_length=1.0,
        waveform=ConstWaveformCfg(length=1.0),
    )


def mux_spec() -> MuxReadoutSpec:
    return MuxReadoutSpec(
        gen_ch=0,
        nqz=1,
        mixer_freq=6000.0,
        length=1.0,
        ro_length=1.0,
        tones=[
            MuxReadoutTone(freq=6000.0, gain=0.2, ro_ch=0, label="A"),
            MuxReadoutTone(freq=6100.0, gain=0.3, ro_ch=1, label="B"),
        ],
    )


@contextmanager
def plan_editor(app: QApplication, *, mux: bool):
    spec = mux_spec() if mux else pulse_spec()
    form = Form(MuxPlan if mux else PulsePlan, {"readout": Template("readout")})
    form.bind_templates(
        {
            "readout": TemplateDef(
                type(spec),
                "Synthetic readout",
                spec.model_dump(mode="python", exclude={"type", "classifier"}),
            )
        },
        adapter="synthetic",
    )
    env = FormEnv()
    window = QWidget()
    window.setWindowTitle("Synthetic mux" if mux else "Synthetic pulse")
    layout = QVBoxLayout(window)
    editor = FormEditor(FormState(form.default_input(env)), env, window)
    layout.addWidget(editor)
    window.resize(900, 850)
    window.show()
    app.processEvents()
    try:
        yield ComponentDriver(window)
    finally:
        editor.detach()
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def exercise_pulse(app: QApplication) -> None:
    with plan_editor(app, mux=False) as driver:
        driver.click(object_name="form.fold.readout")
        driver.click(object_name="form.fold.group.readout.Advanced")
        assert (
            driver.observe(object_name="form.input.readout.classifier").text == "None"
        )
        driver.choose_option(
            object_name="form.input.readout.classifier", value="circle"
        )
        driver.click(object_name="form.fold.readout.classifier")
        driver.enter_text(
            object_name="form.input.readout.classifier.g_center", value="1+2j"
        )
        driver.enter_text(
            object_name="form.input.readout.classifier.e_center", value="3+4j"
        )
        assert (
            driver.observe(object_name="form.input.readout.classifier.g_center").text
            == "(1+2j)"
        )
        driver.choose_option(
            object_name="form.input.readout.classifier", value="linear"
        )
        driver.enter_text(
            object_name="form.input.readout.classifier.angle", value="0.5"
        )
        driver.enter_text(
            object_name="form.input.readout.classifier.threshold", value="2"
        )
        assert (
            float(
                driver.observe(
                    object_name="form.input.readout.classifier.threshold"
                ).text
            )
            == 2.0
        )
        driver.choose_option(
            object_name="form.input.readout.classifier", value="circle"
        )
        assert driver.observe(
            object_name="form.input.readout.classifier.g_center"
        ).visible


def exercise_mux(app: QApplication) -> None:
    with plan_editor(app, mux=True) as driver:
        driver.click(object_name="form.fold.readout")
        driver.click(object_name="form.fold.readout.tones")
        driver.click(object_name="form.fold.group.readout.tones.0.Advanced")
        driver.choose_option(
            object_name="form.input.readout.tones.0.classifier", value="linear"
        )
        driver.click(object_name="form.fold.readout.tones.0.classifier")
        driver.enter_text(
            object_name="form.input.readout.tones.0.classifier.angle",
            value="0.75",
        )
        driver.enter_text(
            object_name="form.input.readout.tones.0.classifier.threshold",
            value="4",
        )
        driver.choose_option(object_name="form.picker.readout.tones", value="1: B")
        driver.click(object_name="form.fold.group.readout.tones.1.Advanced")
        assert (
            driver.observe(object_name="form.input.readout.tones.1.classifier").text
            == "None"
        )
        driver.choose_option(
            object_name="form.input.readout.tones.1.classifier", value="circle"
        )
        driver.click(object_name="form.fold.readout.tones.1.classifier")
        driver.enter_text(
            object_name="form.input.readout.tones.1.classifier.g_center",
            value="5+6j",
        )
        driver.choose_option(object_name="form.picker.readout.tones", value="0: A")
        assert (
            driver.observe(object_name="form.input.readout.tones.0.classifier").text
            == "linear"
        )
        assert (
            float(
                driver.observe(
                    object_name="form.input.readout.tones.0.classifier.threshold"
                ).text
            )
            == 4.0
        )


def exercise_writeback(app: QApplication) -> None:
    spec = pulse_spec()
    form = ModuleEntryForm(spec, parameter_capture(), arb_names=())
    item = ModuleWriteback(
        target_name="readout", description="Synthetic calibration", proposal=spec
    )
    item.session_id = "ml-1"
    ctrl = MagicMock()
    ctrl.writeback_control.get_writeback_item_form_for_pane.return_value = form

    def preview(*_args, **_kwargs):
        proposed = form.result()
        return {
            "ml-1": WritebackValues(
                actual_path="readout",
                current=spec.model_dump(mode="python"),
                proposed=proposed.model_dump(mode="python")
                if isinstance(proposed, PulseReadoutSpec)
                else {},
                unit=None,
            )
        }

    ctrl.writeback_control.get_writeback_values_for_pane.side_effect = preview
    window = WritebackWidget(ctrl, tab_id="synthetic", pane="analysis")
    window.populate([item], preview())
    window.resize(850, 500)
    window.show()
    app.processEvents()
    driver = ComponentDriver(window)
    try:
        driver.click("Edit")
        driver.click(object_name="form.fold.group.Advanced")
        driver.press_key(Qt.Key.Key_PageDown, object_name="form.fold.group.Advanced")
        assert driver.observe(object_name="form.input.classifier").text == "None"
        driver.choose_option(object_name="form.input.classifier", value="linear")
        driver.click(object_name="form.fold.classifier")
        driver.enter_text(object_name="form.input.classifier.angle", value="0.25")
        driver.enter_text(object_name="form.input.classifier.threshold", value="1.5")
        assert (
            driver.observe(object_name="form.input.classifier.threshold").text == "1.5"
        )
        driver.click("Save")
        assert not driver.dialogs()
        proposed = driver.observe(object_name="writebackProposed")
        assert "classifier.mode  — → 'linear'" in proposed.tooltip
        assert "classifier.angle  — → 0.25" in proposed.tooltip
        assert "classifier.threshold  — → 1.5" in proposed.tooltip
    finally:
        window.detach()
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def run_scenarios(app: QApplication) -> None:
    """Replay user input without live I/O."""
    exercise_pulse(app)
    exercise_mux(app)
    exercise_writeback(app)
