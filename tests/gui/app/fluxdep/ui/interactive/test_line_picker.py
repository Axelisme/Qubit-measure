"""Session-backed line-picker controls and disposable Qt preview."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QCheckBox, QLabel
from zcu_tools.analysis.fluxdep.line_state import (
    FluxPickInputs,
    FluxPickState,
    analyze_flux_pick,
)
from zcu_tools.gui.app.fluxdep.interactive import LinePickContext
from zcu_tools.gui.app.fluxdep.ui.interactive.line_picker import LinePickerWidget
from zcu_tools.gui.interactive.flux_pick import SharedFluxPickPlugin
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import (
    picker_button,
    picker_control,
)


@pytest.fixture
def context():
    devs = np.linspace(-5.0, 5.0, 60)
    freqs = np.linspace(4.0, 5.0, 30)
    signals = np.asarray(
        np.exp(-(devs[:, None] ** 2)) * np.ones((1, 30)), dtype=np.complex128
    )
    inputs = FluxPickInputs(signals, devs, freqs)
    plugin = SharedFluxPickPlugin(
        inputs,
        FluxPickState(flux_half=0.0, flux_int=2.0, magnitude_only=True),
        build_result=lambda state: analyze_flux_pick(inputs, state),
    )
    session = plugin.open(ManualOwnerScheduler())
    yield LinePickContext("sample", plugin, session)
    session.dispose()


@pytest.fixture
def widget(qapp, context):
    view = LinePickerWidget(context, onetone=False)
    yield view
    view.teardown()
    view.close()
    view.deleteLater()
    qapp.processEvents()


def _event(widget: LinePickerWidget, kind: str, x: float) -> MouseEvent:
    widget.canvas.draw()
    axes = widget.figure.axes[0]
    px, py = axes.transData.transform((x, sum(axes.get_ylim()) / 2))
    return MouseEvent(kind, widget.canvas, px, py, button=MouseButton.LEFT)


def test_gui_controls_and_command_share_state_with_undo(widget, context):
    picker_control(widget, "conjugate", QCheckBox).click()
    assert context.session.snapshot().conjugate
    context.plugin.execute_command(
        context.session, "move_line", {"role": "half", "position": 0.5}
    )
    assert widget.get_result() == (0.5, 2.5)
    picker_button(widget, "swap").click()
    assert widget.get_result() == (2.5, 0.5)
    picker_button(widget, "undo").click()
    assert widget.get_result() == (0.5, 2.5)


def test_pointer_preview_does_not_commit_until_release(widget, context):
    before = context.session.snapshot()
    widget.on_press(_event(widget, "button_press_event", 0.0))
    widget.on_move(_event(widget, "motion_notify_event", 0.8))
    assert context.session.snapshot() == before
    widget.on_release(_event(widget, "button_release_event", 0.8))
    assert context.session.snapshot().flux_half == pytest.approx(0.8, abs=0.03)
    assert context.session.undo() == before


def test_visible_pointer_drag_pushes_close_lines_apart(widget, tmp_path: Path) -> None:
    widget.resize(1100, 700)
    widget.show()
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))

    def canvas_point(x: float) -> tuple[int, int]:
        px, py = widget.figure.axes[0].transData.transform((x, 4.5))
        canvas = widget.canvas
        point = canvas.mapToGlobal(QPoint(round(px), canvas.height() - round(py)))
        return point.x(), point.y()

    half = "fluxdep.picker.half"
    integer = "fluxdep.picker.integer"
    ui.screenshot(evidence / "j2-drag-initial.png")
    with ui.hold_at(*canvas_point(0.0)) as move:
        move(canvas_point(1.95))
        assert ui.text_input(object_name=half).text == "1.9"
        assert ui.text_input(object_name=integer).text == "2"
        assert not ui.observe("Undo").enabled
        ui.screenshot(evidence / "j2-drag-preview.png")
    status = ui.observe(object_name="fluxdep.picker.status")
    assert status.text == "half flux: 1.90\ninteger flux: 2.00\nflux period: 0.20"
    assert ui.observe("Undo").enabled
    ui.screenshot(evidence / "j2-drag-pushed.png")

    ui.enter_text(object_name=half, value="2")
    assert "must remain separated" in ui.observe(object_name=half).tooltip
    ui.click("Swap Lines")
    assert ui.text_input(object_name=half).text == "2"
    assert ui.text_input(object_name=integer).text == "1.9"
    assert "Press Enter" in ui.observe(object_name=half).tooltip
    ui.screenshot(evidence / "j2-drag-swapped.png")


@pytest.mark.parametrize("conjugate", [False, True])
def test_only_moved_lines_clear_rejected_input(widget, conjugate, tmp_path):
    widget.resize(1100, 700)
    widget.show()
    driver = ComponentDriver(widget)
    half, integer = ("fluxdep.picker.half", "fluxdep.picker.integer")
    normal_help = driver.observe(object_name=half).tooltip
    if conjugate:
        driver.click("Conjugate Line")

    driver.enter_text(object_name=half, value="invalid")
    rejected_help = driver.observe(object_name=half).tooltip
    assert "Enter a number" in rejected_help
    driver.enter_text(object_name=integer, value="3")

    assert driver.text_input(object_name=integer).text == "3"
    if conjugate:
        assert driver.text_input(object_name=half).text == "1"
        assert driver.observe(object_name=half).tooltip == normal_help
    else:
        assert driver.text_input(object_name=half).text == "invalid"
        assert driver.observe(object_name=half).tooltip == rejected_help
        assert driver.observe(object_name="fluxdep.picker.status").text == rejected_help
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    driver.screenshot(evidence / f"j2-rejected-after-edit-{conjugate}.png")


@pytest.mark.parametrize("previously_rejected", [False, True])
def test_equivalent_numeric_input_preserves_undo(
    widget, previously_rejected: bool
) -> None:
    widget.resize(1100, 700)
    widget.show()
    ui = ComponentDriver(widget)
    half = "fluxdep.picker.half"
    status = "fluxdep.picker.status"
    normal_help = ui.observe(object_name=half).tooltip
    ui.enter_text(object_name=half, value="-2")
    ui.enter_text(object_name=half, value="-1")
    normal_status = ui.observe(object_name=status).text

    if previously_rejected:
        ui.enter_text(object_name=half, value="2")
        tooltip = ui.observe(object_name=half).tooltip
        assert "must remain separated" in tooltip
        assert ui.observe(object_name=status).text == tooltip

    ui.enter_text(object_name=half, value="-1.0")
    assert ui.text_input(object_name=half).text == "-1"
    assert ui.observe(object_name=half).tooltip == normal_help
    assert ui.observe(object_name=status).text == normal_status
    ui.click("Undo")
    assert ui.text_input(object_name=half).text == "-2"
    ui.click("Undo")
    assert ui.text_input(object_name=half).text == "0"
    assert not ui.observe("Undo").enabled


def test_align_on_is_separate_from_display_and_undo(widget, context, tmp_path) -> None:
    widget.resize(1100, 700)
    widget.show()
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    align_on = "fluxdep.picker.align_signal"
    assert ui.observe(object_name=align_on).text == "Complex IQ"
    ui.enter_text(object_name="fluxdep.picker.half", value="0.5")
    main, loss = widget.figure.axes
    spectrum = main.get_images()[0].get_array().copy()
    iq_loss = loss.get_images()[0].get_array().copy()

    ui.select_combo("Magnitude", object_name=align_on)

    assert ui.observe(object_name=align_on).text == "Magnitude"
    assert ui.observe("Magnitude only").checked is True
    np.testing.assert_array_equal(main.get_images()[0].get_array(), spectrum)
    assert not np.array_equal(loss.get_images()[0].get_array(), iq_loss)
    ui.screenshot(evidence / "align-on-magnitude.png")
    ui.click("Magnitude only")
    assert ui.observe(object_name=align_on).text == "Magnitude"

    ui.click("Undo")
    assert ui.text_input(object_name="fluxdep.picker.half").text == "0"
    assert ui.observe(object_name=align_on).text == "Magnitude"
    assert ui.observe("Magnitude only").checked is False
    assert not ui.observe("Undo").enabled


def test_auto_align_shows_why_a_line_stayed(widget, context, tmp_path) -> None:
    context.plugin.bind_background(
        lambda compute, on_done, on_error: on_done(compute())
    )
    widget.resize(1100, 700)
    widget.show()
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    status = "fluxdep.picker.status"
    ui.enter_text(object_name="fluxdep.picker.half", value="0.2")
    ui.screenshot(evidence / "align-before.png")

    ui.click("Auto Align")

    assert ui.text_input(object_name="fluxdep.picker.integer").text == "2"
    assert abs(float(ui.text_input(object_name="fluxdep.picker.half").text)) < 0.1
    reason = ui.observe(object_name=status).text
    assert reason.startswith("no clear mirror symmetry for integer flux within")
    assert reason.endswith("Magnitude may align")
    ui.screenshot(evidence / "align-one-line.png")
    ui.enter_text(object_name="fluxdep.picker.integer", value="3")
    assert ui.observe(object_name=status).text.startswith("half flux:")


def test_command_cancels_old_pointer_preview(widget, context):
    widget.on_press(_event(widget, "button_press_event", 0.0))
    widget.on_move(_event(widget, "motion_notify_event", 0.8))
    context.plugin.execute_command(
        context.session, "move_line", {"role": "half", "position": 1.0}
    )
    widget.on_release(_event(widget, "button_release_event", 0.8))
    assert widget.get_result() == (1.0, 2.0)


def test_teardown_detaches_view_without_closing_owner_session(widget, context):
    widget.teardown()
    widget.teardown()
    context.plugin.actions.set_lines.execute(context.session, (1.0, 2.0))
    assert context.session.snapshot().flux_half == 1.0
    picker_button(widget, "swap").click()
    assert context.session.snapshot().flux_half == 1.0


@pytest.mark.parametrize("action", ["swap", "undo", "auto_align"])
def test_teardown_releases_button_connections(widget, action):
    button = picker_button(widget, action)
    assert button.receivers(button.clicked) > 0
    widget.teardown()
    assert button.receivers(button.clicked) == 0


def test_alignment_values_use_fixed_decimals(widget, context):
    context.plugin.actions.set_lines.execute(context.session, (0.5, 2.0))
    lines = picker_control(widget, "status", QLabel).text().splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "half flux",
        "integer flux",
        "flux period",
    ]
    for line in lines:
        assert re.fullmatch(r"[a-z ]+: -?\d+\.\d+", line), line


def test_axis_labels_stay_inside_a_resized_canvas(qapp, widget):
    widget.resize(700, 450)
    widget.show()
    qapp.processEvents()
    widget.canvas.draw()
    renderer = widget.canvas.get_renderer()
    for axes in widget.figure.axes:
        label = axes.yaxis.label.get_window_extent(renderer)
        assert label.x0 >= 0, axes.get_ylabel()
