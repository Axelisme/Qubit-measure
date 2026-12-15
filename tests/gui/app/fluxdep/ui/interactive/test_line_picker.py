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
    column_tops,
    picker_button,
    picker_control,
    unlabelled_inputs,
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

    ui.screenshot(evidence / "j2-drag-initial.png")
    ui.drag_at(canvas_point(0.0), canvas_point(1.95))
    status = ui.observe(object_name="fluxdep.picker.status")
    assert status.text == "half flux: 1.90\ninteger flux: 2.00\nflux period: 0.20"
    ui.screenshot(evidence / "j2-drag-pushed.png")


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


def test_finish_requests_owner_without_using_preview(widget, context):
    requests: list[tuple[float, float]] = []
    widget.finished.connect(lambda: requests.append(widget.get_result()))
    widget.on_press(_event(widget, "button_press_event", 0.0))
    widget.on_move(_event(widget, "motion_notify_event", 0.8))
    picker_button(widget, "finish").click()
    assert requests == [(0.0, 2.0)]
    assert context.session.snapshot().flux_half == 0.0


def test_control_column_runs_settings_edits_status_then_finish(widget):
    widget.resize(1000, 700)
    widget.show()
    tops = column_tops(
        widget, ["conjugate", "swap", "auto_align", "undo", "status", "finish"]
    )
    assert tops == sorted(tops) and len(set(tops)) == len(tops)
    finish = picker_button(widget, "finish")
    assert finish.mapTo(widget, finish.rect().bottomLeft()).y() > 0.9 * widget.height()
    assert widget.canvas.x() < finish.mapTo(widget, finish.rect().topLeft()).x()
    assert unlabelled_inputs(widget) == []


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
