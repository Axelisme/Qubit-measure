"""Form-local cfg diagnostics through real measure owners and visible inputs."""

from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Never, Self
from unittest.mock import MagicMock

import pytest
from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_core import InitErrorDetails
from qtpy.QtWidgets import QApplication, QLabel, QLineEdit
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Range
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.events.run import RunStartedPayload
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.app.measure.ui.exp_tab_widget import ExpTabWidget
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.form import FormCommandError, FormModel, InputCommand, InputConverter
from zcu_tools.gui.form_adapter import FixedElements, Form, FormContext
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.types import SessionEnv

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg
from tests.gui.widgets.form._text_input import commit_text
from tests.program._profiles import load_soccfg


class PrimaryMode(FormModel):
    kind: Literal["primary"] = "primary"


class AlternateMode(FormModel):
    kind: Literal["alternate"] = "alternate"


def reject_mode_change(*_args: object) -> Never:
    raise FormCommandError("Alternate mode requires a source that is not captured")


class DiagnosticTone(ConfigBase):
    name: str
    gain: float

    @field_validator("gain")
    @classmethod
    def reject_reserved_gain(cls, value: float) -> float:
        if value == 0.9:
            raise ValueError("Tone gain is reserved")
        return value


class DiagnosticCfg(SampleCfg):
    tones: Annotated[list[DiagnosticTone], FieldMeta(element_label="name")]
    participants: list[int]
    mode: Annotated[
        PrimaryMode | AlternateMode,
        Field(discriminator="kind"),
        InputConverter(reject_mode_change),
        InputCommand("alternate", "Activate alternate", (), reject_mode_change),
    ] = Field(default_factory=PrimaryMode)

    @field_validator("reps")
    @classmethod
    def reject_reserved_reps(cls, value: int) -> int:
        if value == 13:
            raise ValueError("13 is reserved in the synthetic core")
        return value

    @model_validator(mode="after")
    def check_run_combination(self) -> Self:
        if self.rounds == 13:
            raise ValueError("Rounds and acquisition mode conflict")
        if self.rounds == 14:
            issue = InitErrorDetails(
                type="value_error",
                loc=("sweep", "start"),
                input=self.sweep.start,
                ctx={"error": ValueError("Native sweep start conflicts with rounds")},
            )
            raise ValidationError.from_exception_data(type(self).__name__, [issue])
        if self.rounds == 15 and self.participants == [0]:
            issue = InitErrorDetails(
                type="value_error",
                loc=("participants", 0),
                input=0,
                ctx={"error": ValueError("Rounds require the other participant")},
            )
            raise ValidationError.from_exception_data(type(self).__name__, [issue])
        return self


def make_diagnostic_form(
    _ctx: FormContext, *, tone_gain: float = 0.1
) -> Form[DiagnosticCfg]:
    return Form(
        DiagnosticCfg,
        {
            "sweep": Range(5.0, 6.0, expts=11),
            "tones": [{"name": "A", "gain": tone_gain}, {"name": "B", "gain": 0.2}],
            "participants": [0],
        },
        fixed_elements=(FixedElements(("tones",), "name", ("participants",)),),
    )


@pytest.fixture
def diagnostic_window(
    qapp: QApplication,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Controller, MainWindow]]:
    tone_gain = float(getattr(request, "param", 0.1))
    registry = Registry()
    registry.register(
        "sample",
        Adapter(
            spec=replace(SampleAdapter.spec, cfg_type=DiagnosticCfg),
            make_form=partial(make_diagnostic_form, tone_gain=tone_gain),
            run=SampleAdapter.run,
            analysis=SampleAdapter.analysis,
            post_analysis=None,
            guide=None,
        ),
    )
    ctrl = Controller(
        State(SessionEnv(parameters=None, soc=MagicMock(), soccfg=load_soccfg())),
        registry,
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
    )
    soccfg = load_soccfg()
    ctrl.session_services.soc_connection.install_soc(soccfg, soccfg)
    window = MainWindow(ctrl, templates=lambda: {})
    ctrl.add_view(window)
    ctrl.entry_control.new_entry(EntryRequest("diagnostics"))
    ctrl.entry_control.new_point(PointCreateRequest("point", "", CommandOrigin("gui")))
    window.show()
    qapp.processEvents()
    try:
        yield ctrl, window
    finally:
        ctrl.close()
        window.dispose()
        qapp.processEvents()


def open_tab(ctrl: Controller, window: MainWindow) -> ExpTabWidget:
    tab_id = ctrl.tab_control.new_tab("sample")
    return next(
        tab for tab in window.findChildren(ExpTabWidget) if tab.tab_id == tab_id
    )


def reps_input(tab: ExpTabWidget) -> QLineEdit:
    return next(
        line
        for line in tab.findChildren(QLineEdit)
        if line.objectName() == "form.input.reps"
    )


def visible_status(window: MainWindow) -> str:
    status_bar = window.statusBar()
    assert status_bar is not None
    return "\n".join(
        label.text() for label in status_bar.findChildren(QLabel) if label.isVisible()
    )


def test_invalid_edit_disables_run_and_repair_restores_it(
    diagnostic_window: tuple[Controller, MainWindow],
) -> None:
    ctrl, window = diagnostic_window
    tab = open_tab(ctrl, window)
    assert tab.run_btn.isEnabled()
    ui = ComponentDriver(window)
    initial_status = ui.status().text
    ui.enter_text(object_name="form.input.reps", value="not-an-integer")
    assert not ui.observe("Run").enabled
    notice = ui.observe(object_name="run.cfg_error")
    assert notice.visible and notice.text == "Config invalid: 1 field"
    assert ui.status().text == initial_status
    assert tab.run_btn.toolTip() == "See the configuration form for errors"
    started: list[RunStartedPayload] = []
    subscription = ctrl.get_bus().subscribe(RunStartedPayload, started.append)
    tab.run_btn.click()
    subscription.unsubscribe()
    assert started == []
    assert ctrl.tab_control.get_running_tab_id() is None
    commit_text(reps_input(tab), "12")
    assert tab.run_btn.isEnabled()


def test_run_counts_local_invalid_paths_and_repairs_without_repeating_errors(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1500, 1100)
    initial_status = ui.status().text
    if ui.observe(object_name="form.fold.sweep").text.startswith("▸"):
        ui.click(object_name="form.fold.sweep")
    ui.screenshot(tmp_path / "00-valid.png")
    for path, value in (("sweep.start", "6000"), ("sweep.stop", "6100")):
        ui.enter_text(object_name=f"form.input.{path}", value=value)
    ui.screenshot(tmp_path / "01-filled.png")

    for index, path in enumerate(("sweep.start", "sweep.stop"), start=1):
        ui.enter_text(object_name=f"form.input.{path}", value="")
        ui.screenshot(tmp_path / f"02-invalid-{index}.png")
        suffix = "field" if index == 1 else "fields"
        assert ui.observe(object_name="run.cfg_error").text == (
            f"Config invalid: {index} {suffix}"
        )
        assert not ui.observe("Run").enabled
        assert ui.status().text == initial_status
    errors = [
        widget
        for widget in ui.visible().widgets
        if widget.object_name.startswith("form.error.")
    ]
    assert {widget.object_name for widget in errors} == {
        "form.error.sweep.start",
        "form.error.sweep.stop",
    }
    assert all(widget.text for widget in errors)
    assert not ui.observe(object_name="form.error.summary").visible
    assert ui.observe("Run").tooltip == "See the configuration form for errors"
    assert all(widget.text not in ui.observe("Run").tooltip for widget in errors)

    ui.enter_text(object_name="form.input.sweep.start", value="6000")
    ui.screenshot(tmp_path / "03-one-left.png")
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
    assert not ui.observe(object_name="form.error.sweep.start").visible
    assert ui.observe(object_name="form.error.sweep.stop").visible
    assert not ui.observe("Run").enabled
    assert ui.status().text == initial_status

    ui.enter_text(object_name="form.input.sweep.stop", value="6100")
    ui.screenshot(tmp_path / "04-repaired.png")
    assert ui.observe(object_name="run.cfg_error").text == ""
    assert not ui.observe(object_name="run.cfg_error").visible
    assert not ui.observe(object_name="form.error.sweep.stop").visible
    assert ui.observe("Run").enabled
    assert ui.status().text == initial_status


def test_run_cannot_use_old_start_after_folding_unaccepted_text(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 1050)
    fold = "form.fold.sweep"
    start = "form.input.sweep.start"
    error = "form.error.sweep.start"
    if ui.observe(object_name=fold).text.startswith("▸"):
        ui.click(object_name=fold)
    ui.screenshot(tmp_path / "00-valid.png")
    assert ui.observe("Run").enabled

    ui.enter_text(object_name=start, value="-", commit=False)
    ui.screenshot(tmp_path / "01-typed.png")
    ui.click(object_name=fold)
    ui.screenshot(tmp_path / "02-folded.png")
    folded = ui.observe(object_name="form.error.summary")
    ui.click(object_name=fold)
    ui.screenshot(tmp_path / "03-reopened.png")
    visible_start = ui.observe(object_name=start)
    visible_error = ui.observe(object_name=error)
    runnable = ui.observe("Run").enabled
    ui.click("Run")
    ui.screenshot(tmp_path / "04-run-click.png")

    assert visible_start.visible and visible_start.text == "-"
    assert not runnable, "Run offered the old cfg while Start still showed '-'."
    assert folded.visible and folded.text.startswith("sweep.start: ")
    assert visible_error.visible and visible_error.text
    assert not ui.observe("Run").enabled
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"

    ui.enter_text(object_name=start, value="5.0")
    ui.screenshot(tmp_path / "05-repaired.png")
    assert ui.observe("Run").enabled
    assert not ui.observe(object_name=error).visible


def test_run_merges_resource_and_local_errors_by_canonical_path(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1500, 1100)
    if ui.observe(object_name="form.fold.sweep").text.startswith("▸"):
        ui.click(object_name="form.fold.sweep")
    ui.enter_text(object_name="form.input.sweep.n", value="0")
    ui.screenshot(tmp_path / "00-resource-error.png")
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
    assert ui.observe("Run").tooltip == "See the configuration form for errors"

    # The resource still rejects n=0 while its replacement text is unparseable.
    ui.enter_text(object_name="form.input.sweep.n", value="-")
    ui.screenshot(tmp_path / "01-same-path-local-error.png")
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
    ui.enter_text(object_name="form.input.sweep.stop", value="")
    ui.screenshot(tmp_path / "02-resource-and-local-errors.png")
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 2 fields"
    assert not ui.observe("Run").enabled


def test_run_explains_lowering_and_local_text_at_the_same_field(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 850)
    error_path = "form.error.reps"
    input_path = "form.input.reps"

    ui.enter_text(object_name=input_path, value="12")
    ui.screenshot(tmp_path / "00-valid.png")
    assert ui.observe("Run").enabled

    ui.enter_text(object_name=input_path, value="13")
    ui.screenshot(tmp_path / "01-lowering.png")
    lowering = ui.observe(object_name=error_path)
    lowering_summary = ui.observe(object_name="form.error.summary")
    assert not ui.observe("Run").enabled
    ui.enter_text(object_name=input_path, value="-")
    ui.screenshot(tmp_path / "02-local-text.png")
    local_reason = ui.observe(object_name=error_path).text
    assert ui.observe(object_name=input_path).text == "-"
    assert not ui.observe("Run").enabled
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
    assert local_reason and "13 is reserved" not in local_reason

    ui.enter_text(object_name=input_path, value="12")
    ui.screenshot(tmp_path / "03-repaired.png")
    assert not ui.observe(object_name=error_path).visible
    assert not ui.observe(object_name="run.cfg_error").visible
    assert ui.observe("Run").enabled and not ui.observe("Run").tooltip
    assert "13 is reserved" in lowering.text
    assert lowering.visible
    assert not lowering_summary.visible


@pytest.mark.parametrize("operation", ["select", "command"])
def test_rejected_mode_change_notifies_without_joining_run_errors(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path, operation: str
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 850)
    ui.screenshot(tmp_path / "00-valid.png")
    assert ui.observe("Run").enabled
    assert ui.observe(object_name="form.input.mode").text == "primary"

    def try_alternate() -> None:
        if operation == "select":
            ui.choose_option(object_name="form.input.mode", value="alternate")
        else:
            ui.invoke_context_action(
                object_name="form.input.mode", action="Activate alternate"
            )

    try_alternate()
    ui.screenshot(tmp_path / "01-rejected.png")
    run = ui.observe("Run")
    status = ui.status().text
    assert ui.observe(object_name="form.input.mode").text == "primary"
    assert not ui.dialogs()
    notice = ui.observe(object_name="run.cfg_error")

    ui.enter_text(object_name="form.input.reps", value="-")
    try_alternate()
    ui.screenshot(tmp_path / "02-rejected-with-invalid-reps.png")
    assert not ui.observe("Run").enabled
    assert ui.observe(object_name="form.input.reps").text == "-"
    assert run.enabled
    assert not notice.visible
    assert "not applied" in status.lower() and "unchanged" in status.lower()
    assert "Alternate mode requires a source that is not captured" in status
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
    assert not ui.observe(object_name="form.error.mode").visible


@pytest.mark.parametrize("diagnostic_window", [0.9], indirect=True)
def test_open_expands_lowered_error_then_preserves_users_fold(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 1050)
    fold = "form.fold.tones"
    error = "form.error.tones.0.gain"
    summary = "form.error.summary"
    reason = "Tone gain is reserved"

    ui.screenshot(tmp_path / "00-open.png")
    assert ui.observe(object_name=fold).text.startswith("▾")
    assert ui.observe(object_name=error).visible
    assert reason in ui.observe(object_name=error).text
    assert not ui.observe(object_name=summary).visible
    assert not ui.observe("Run").enabled

    ui.click(object_name=fold)
    ui.screenshot(tmp_path / "01-user-fold.png")
    assert reason in ui.observe(object_name=summary).text
    assert not ui.observe(object_name=error).visible

    ui.enter_text(object_name="form.input.reps", value="12")
    ui.screenshot(tmp_path / "02-after-publication.png")
    assert reason in ui.observe(object_name=summary).text
    assert not ui.observe(object_name=error).visible
    assert not ui.observe("Run").enabled


def test_lowered_error_follows_the_visible_indexed_field(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 1050)
    fold = "form.fold.tones"
    picker = "form.picker.tones"
    error = "form.error.tones.0.gain"
    summary = "form.error.summary"
    reason = "Tone gain is reserved"

    ui.click(object_name=fold)
    ui.enter_text(object_name="form.input.tones.0.gain", value="0.9")
    ui.screenshot(tmp_path / "00-inline.png")
    assert reason in ui.observe(object_name=error).text
    assert ui.observe(object_name=error).visible
    assert not ui.observe(object_name=summary).visible

    ui.click(object_name=fold)
    ui.screenshot(tmp_path / "01-folded.png")
    folded = ui.visible()
    ui.click(object_name=fold)
    ui.select_combo("1: B", object_name=picker)
    ui.screenshot(tmp_path / "02-other-element.png")
    not_picked = ui.visible()
    assert ui.observe(object_name="form.input.tones.1.gain").text == "0.2"
    assert not ui.observe(object_name="form.error.tones.1.gain").visible
    assert not ui.observe("Run").enabled

    ui.select_combo("0: A", object_name=picker)
    ui.screenshot(tmp_path / "03-inline-again.png")
    assert ui.observe(object_name=error).visible
    assert not ui.observe(object_name=summary).visible
    ui.enter_text(object_name="form.input.tones.0.gain", value="0.1")
    ui.screenshot(tmp_path / "04-repaired.png")
    assert reason not in ui.observe(object_name="form.row.tones").tooltip
    assert not ui.observe(object_name="run.cfg_error").visible
    assert ui.observe("Run").enabled

    for observation in (folded, not_picked):
        displayed = [widget for widget in observation.widgets if reason in widget.text]
        assert [widget.object_name for widget in displayed] == [summary]
        assert displayed[0].text.startswith("tones.0.gain: ")


def test_native_index_error_points_to_editable_participants_list(
    diagnostic_window: tuple[Controller, MainWindow], tmp_path: Path
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 1050)
    participants = "form.input.participants"
    error = "form.error.participants"
    summary = "form.error.summary"
    ui.screenshot(tmp_path / "00-valid.png")
    assert ui.observe(object_name=participants).text == "[0]"
    assert ui.observe("Run").enabled

    ui.enter_text(object_name="form.input.rounds", value="15")
    ui.screenshot(tmp_path / "01-listed-index-invalid.png")
    inline = ui.observe(object_name=error)
    assert inline.visible
    assert inline.text.startswith("participants.0: ")
    assert "Rounds require the other participant" in inline.text
    assert not ui.observe(object_name=summary).visible
    assert not ui.observe("Run").enabled
    assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"

    ui.enter_text(object_name=participants, value="[1]")
    ui.screenshot(tmp_path / "02-repaired.png")
    assert not ui.observe(object_name=error).visible
    assert not ui.observe(object_name=summary).visible
    assert ui.observe("Run").enabled


@pytest.mark.parametrize(
    ("rounds", "reason"),
    [
        ("13", "Rounds and acquisition mode conflict"),
        ("14", "Native sweep start conflicts with rounds"),
    ],
)
def test_unmapped_lowering_reasons_only_appear_in_form_summary(
    diagnostic_window: tuple[Controller, MainWindow],
    tmp_path: Path,
    rounds: str,
    reason: str,
) -> None:
    ctrl, window = diagnostic_window
    open_tab(ctrl, window)
    ui = ComponentDriver(window)
    ui.resize_window(1300, 1050)
    if ui.observe(object_name="form.fold.sweep").text.startswith("▸"):
        ui.click(object_name="form.fold.sweep")
    assert ui.observe(object_name="form.input.sweep.start").visible
    ui.enter_text(object_name="form.input.rounds", value=rounds)
    ui.screenshot(tmp_path / "00-unmapped.png")
    assert not ui.observe("Run").enabled
    displayed = [widget for widget in ui.visible().widgets if reason in widget.text]
    assert [widget.object_name for widget in displayed] == ["form.error.summary"]
    if rounds == "14":
        assert displayed[0].text.startswith("sweep.start: ")
    assert reason not in ui.observe(object_name="form.row.sweep.start").tooltip
    assert "marked in red" not in ui.observe("Run").tooltip

    if rounds == "14":
        start = "form.input.sweep.start"
        start_error = "form.error.sweep.start"
        summary = "form.error.summary"
        ui.enter_text(object_name=start, value="-")
        ui.screenshot(tmp_path / "01-native-and-local.png")
        assert ui.observe(object_name=start).text == "-"
        assert ui.observe(object_name=start_error).visible
        assert reason not in ui.observe(object_name=start_error).text
        assert reason in ui.observe(object_name=summary).text
        assert (
            ui.observe(object_name="run.cfg_error").text == "Config invalid: 2 fields"
        )
        assert not ui.observe("Run").enabled

        ui.enter_text(object_name=start, value="5.0")
        ui.screenshot(tmp_path / "02-only-native.png")
        assert not ui.observe(object_name=start_error).visible
        assert reason in ui.observe(object_name=summary).text
        assert ui.observe(object_name="run.cfg_error").text == "Config invalid: 1 field"
        assert not ui.observe("Run").enabled

    ui.enter_text(object_name="form.input.rounds", value="10")
    ui.screenshot(tmp_path / "01-repaired.png")
    assert not ui.observe(object_name="form.error.summary").visible
    assert not ui.observe(object_name="run.cfg_error").visible
    assert ui.observe("Run").enabled and not ui.observe("Run").tooltip


def test_valid_refresh_preserves_unrelated_status(
    diagnostic_window: tuple[Controller, MainWindow],
) -> None:
    ctrl, window = diagnostic_window
    tab = open_tab(ctrl, window)
    commit_text(reps_input(tab), "not-an-integer")
    assert tab.run_btn.toolTip() == "See the configuration form for errors"
    window.show_status_message("Save completed")
    commit_text(reps_input(tab), "12")
    assert "Save completed" in visible_status(window)
    window.show_status_message("Device setup completed")
    commit_text(reps_input(tab), "14")
    assert "Device setup completed" in visible_status(window)


def test_cfg_changes_and_tab_switches_preserve_unrelated_status(
    diagnostic_window: tuple[Controller, MainWindow],
) -> None:
    ctrl, window = diagnostic_window
    first = open_tab(ctrl, window)
    second = open_tab(ctrl, window)
    window.show_status_message("Device setup completed")
    commit_text(reps_input(first), "not-an-integer")
    assert "Device setup completed" in visible_status(window)
    window.select_tab_widget(first.tab_id)
    assert first.run_btn.toolTip() == "See the configuration form for errors"
    window.select_tab_widget(second.tab_id)
    assert "Device setup completed" in visible_status(window)
    commit_text(reps_input(second), "also-invalid")
    assert second.run_btn.toolTip() == "See the configuration form for errors"
    commit_text(reps_input(first), "12")
    window.select_tab_widget(first.tab_id)
    assert "Device setup completed" in visible_status(window)
