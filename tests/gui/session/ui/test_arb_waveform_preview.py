"""Native QtAgg preview retirement and on-screen interaction."""

import gc
import weakref
from pathlib import Path

import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6 import sip
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtWidgets import QDialog, QPushButton, QTableWidget, QWidget
from zcu_tools.gui.session.ui.arb_waveform_dialog import ArbWaveformDialog
from zcu_tools.gui.widgets.screenshot import widget_to_png_bytes
from zcu_tools.resources.waveform_assets import ArbWaveformData

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

from ._arb_assets import FakeArbAssets
from ._waveform_timer import PreviewClock


def _native_canvas(dialog: ArbWaveformDialog) -> FigureCanvasQTAgg:
    canvas = dialog.findChild(FigureCanvasQTAgg)
    assert canvas is not None
    return canvas


def test_synchronous_screenshot_flushes_selected_asset(qapp) -> None:
    assets = FakeArbAssets()
    assets.set_formula(
        "curve", {"segments": [{"duration": 1, "formula": "t"}], "normalize": "none"}
    )
    dialog = ArbWaveformDialog(assets)
    canvas = _native_canvas(dialog)
    titles: list[str] = []
    cid = canvas.mpl_connect(
        "draw_event",
        lambda event: titles.append(event.canvas.figure.axes[0].get_title()),
    )
    try:
        dialog.show()
        qt_until(lambda: bool(titles), label="initial native frame")
        before = widget_to_png_bytes(dialog)
        titles.clear()

        table = dialog.findChild(QTableWidget, "waveform_assets")
        assert table is not None
        table.selectRow(0)
        assert not titles, "selection unexpectedly drew before synchronous capture"
        after = widget_to_png_bytes(dialog)
        assert titles == ["curve"], (
            "synchronous capture did not render the selected asset"
        )
        assert after != before
    finally:
        canvas.mpl_disconnect(cid)
        dialog.close()
        dialog.deleteLater()


def test_close_during_synchronous_grab_finishes_after_grab_returns(qapp) -> None:
    dialog = ArbWaveformDialog(FakeArbAssets())
    canvas = _native_canvas(dialog)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    finished: list[int] = []
    dialog.finished.connect(finished.append)
    states: list[tuple[bool, tuple[int, ...]]] = []

    def request_close(_event) -> None:
        dialog.reject()
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        states.append((sip.isdeleted(canvas), tuple(finished)))

    dialog.show()
    cid = canvas.mpl_connect("draw_event", request_close)
    try:
        assert not canvas.grab().isNull()
        assert states == [(False, ())]
        assert not finished and not sip.isdeleted(canvas)
        qt_until(lambda: bool(finished), label="close after synchronous grab")
        assert finished == [QDialog.DialogCode.Rejected]
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(canvas)
    finally:
        canvas.mpl_disconnect(cid)
        if not sip.isdeleted(dialog):
            dialog.close()
            dialog.deleteLater()


def test_deferred_close_retires_selection_and_editor_actions(
    qapp, preview_clock: PreviewClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = FakeArbAssets()
    for key, formula in [("first", "0.25"), ("second", "0.5")]:
        assets.set_formula(
            key,
            {"segments": [{"duration": 1, "formula": formula}], "normalize": "none"},
        )
    load_data = assets.load_data
    original = load_data("first").recipe
    loads: list[str] = []

    def record_load(key: str) -> ArbWaveformData:
        loads.append(key)
        return load_data(key)

    monkeypatch.setattr(assets, "load_data", record_load)
    dialog = ArbWaveformDialog(assets)
    canvas = _native_canvas(dialog)
    table = dialog.findChild(QTableWidget, "waveform_assets")
    segments = dialog.findChild(QTableWidget, "formula_segments")
    assert table is not None and segments is not None
    save = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Save")
    insert = next(
        b for b in dialog.findChildren(QPushButton) if b.text() == "Insert After"
    )
    finished: list[int] = []
    dialog.finished.connect(finished.append)
    during_draw: list[tuple[tuple[int, ...], str, int, str]] = []

    def request_close(_event) -> None:
        dialog.reject()
        save.click()
        table.selectRow(1)
        insert.click()
        formula = segments.item(0, 1)
        assert formula is not None
        during_draw.append(
            (
                tuple(finished),
                formula.text(),
                segments.rowCount(),
                canvas.figure.axes[0].get_title(),
            )
        )

    table.selectRow(0)
    draft = segments.item(0, 1)
    assert draft is not None
    draft.setText("0.75")
    assert save.isEnabled()
    assert loads == ["first"]
    loads.clear()
    cid = canvas.mpl_connect("draw_event", request_close)
    try:
        dialog.show()
        qt_until(lambda: bool(finished), label="finish after reentrant editor actions")
        assert loads == [], "retired editor read a waveform asset"
        assert load_data("first").recipe == original, "retired editor submitted Save"
        assert during_draw == [((), "0.75", 1, "first")]
        assert finished == [QDialog.DialogCode.Rejected]
    finally:
        canvas.mpl_disconnect(cid)
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("action", ["resize", "resize-and-close", "unchanged"])
def test_draw_event_redraw_preserves_geometry_and_close(
    qapp, preview_clock, action: str
) -> None:
    dialog = ArbWaveformDialog(FakeArbAssets())
    canvas = _native_canvas(dialog)
    finished: list[int] = []
    dialog.finished.connect(finished.append)
    frames: list[tuple[int, int]] = []
    new_sizes: list[tuple[int, int]] = []

    def on_draw(event) -> None:
        frames.append((int(event.renderer.width), int(event.renderer.height)))
        if len(frames) == 1 and action != "unchanged":
            dialog.resize(dialog.width() + 120, dialog.height() + 100)
            new_sizes.append(canvas.get_width_height(physical=True))
            if action == "resize-and-close":
                dialog.reject()
        # A listener can request draw_idle on every draw_event. An unchanged
        # frame must not schedule itself again.
        canvas.draw_idle()

    dialog.show()
    canvas.grab()  # Establish native geometry before issuing the tested redraw.
    initial = canvas.get_width_height(physical=True)
    cid = canvas.mpl_connect("draw_event", on_draw)
    try:
        canvas.draw_idle()
        qt_until(lambda: bool(frames), label="initial redraw delivered")
        assert frames[0] == initial
        expected = [initial]
        if action != "unchanged":
            (new_size,) = new_sizes
            assert new_size != initial, "reentrant Qt resize did not change the canvas"
            if action == "resize":
                qt_until(
                    lambda: new_size in frames,
                    label=f"new native renderer {new_size} after resize from {initial}",
                    watchdog_ms=2_000,
                )
                expected.append(new_size)
            else:
                qt_until(lambda: bool(finished), label="close after resize-in-draw")
                assert finished == [QDialog.DialogCode.Rejected]
        canvas.grab()  # Also exposes an extra pending draw, without pumping Qt.
        assert frames == expected
    finally:
        canvas.mpl_disconnect(cid)
        dialog.close()
        dialog.deleteLater()


def test_close_cancels_pending_redraw_and_debounce(qapp, preview_clock) -> None:
    dialog = ArbWaveformDialog(FakeArbAssets())
    canvas = _native_canvas(dialog)
    draws = []
    cid = canvas.mpl_connect("draw_event", draws.append)
    try:
        dialog.show()
        canvas.draw_idle()
        dialog.close()
        qapp.processEvents()
        preview_clock.drain()
        assert not draws, "closed dialog published a pending draw"
        assert not canvas.figure.axes[0].lines, "closed dialog rendered its draft"

        dialog.show()
        preview_clock.drain()
        qt_until(lambda: bool(draws), label="reopened preview draw")
        assert canvas.figure.axes[0].lines
    finally:
        canvas.mpl_disconnect(cid)
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("finish_by", ["window-close", "reject"])
def test_close_during_draw_finishes_after_native_draw(qapp, finish_by: str) -> None:
    dialog = ArbWaveformDialog(FakeArbAssets())
    canvas = _native_canvas(dialog)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    finished = []
    dialog.finished.connect(finished.append)
    states = []

    def request_close(_event) -> None:
        if finish_by == "window-close":
            dialog.close()
        else:
            dialog.reject()
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        states.append((sip.isdeleted(canvas), tuple(finished)))

    cid = canvas.mpl_connect("draw_event", request_close)
    try:
        dialog.show()
        qt_until(lambda: bool(finished), label="close after native draw")
        assert states == [(False, ())], "close completed inside the draw callback"
        assert finished == [QDialog.DialogCode.Rejected]
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(canvas)
    finally:
        canvas.mpl_disconnect(cid)
        if not sip.isdeleted(dialog):
            dialog.close()
            dialog.deleteLater()


class _CyclicParent(QWidget):
    retained: QWidget


@pytest.mark.parametrize("collect_in_draw", [False, True], ids=["normal", "gc"])
def test_active_draw_keeps_unreferenced_qt_parent(qapp, collect_in_draw: bool) -> None:
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        parent = _CyclicParent()
        parent.retained = parent
        parent_ref = weakref.ref(parent)
        dialog = ArbWaveformDialog(FakeArbAssets(), parent=parent)
        canvas = _native_canvas(dialog)
        dialog.show()
        dialog.hide()  # Deliver the queued draw without an enclosing QWidget paint.
        del parent, dialog
        states: list[tuple[bool, bool]] = []

        def sample_owner(_event) -> None:
            # Collect an unreferenced Python owner; no Qt destruction is requested.
            if collect_in_draw:
                gc.collect()
            states.append((parent_ref() is not None, sip.isdeleted(canvas)))

        cid = canvas.mpl_connect("draw_event", sample_owner)
        try:
            canvas.draw_idle()
            qt_until(lambda: bool(states), label="draw with an unreferenced Qt parent")
            assert states == [(True, False)], "active draw lost its Qt parent"
        finally:
            canvas.mpl_disconnect(cid)
            if (survivor := parent_ref()) is not None and not sip.isdeleted(survivor):
                survivor.deleteLater()
    finally:
        if was_enabled:
            gc.enable()


def _save_repaired_formula(ui: ComponentDriver, tmp_path: Path) -> None:
    ui.edit_table_value(
        "unknown_symbol", "0.5", object_name="formula_segments", column="formula"
    )
    assert ui.observe("Save").enabled
    ui.click("Save")
    ui.screenshot(tmp_path / "08-saved.png")
    assert ui.legends().texts == ("I:0.50", "Q:0.00", "Abs:0.50")
    assert any(
        row.selected and row.columns[0] == "curve"
        for row in ui.table_rows(object_name="waveform_assets")
    )


def _check_single_axis_resize(ui: ComponentDriver, screenshots: Path) -> None:
    def span() -> tuple[int, int]:
        x0, y0 = ui.plot_point(0.2, 0.2)
        x1, y1 = ui.plot_point(0.8, 0.6)
        return x1 - x0, y0 - y1

    ui.resize_window(980, 560)
    ui.screenshot(screenshots / "01-initial.png")
    initial = ui.window_size()
    base_width, _ = span()
    ui.resize_window(1120, initial.height())
    ui.screenshot(screenshots / "02-wide.png")
    wide = ui.window_size()
    assert wide.height() == initial.height()
    wide_width, wide_height = span()
    assert wide_width > base_width

    ui.resize_window(wide.width(), 690)
    ui.screenshot(screenshots / "03-tall.png")
    assert ui.window_size().width() == wide.width()
    _, tall_height = span()
    assert tall_height > wide_height


def _check_native_cursor(ui: ComponentDriver, screenshots: Path) -> None:
    origin = ui.plot_point(0.2, 0.2)
    ui.drag_at(origin, ui.plot_point(0.4, 0.2))
    ui.screenshot(screenshots / "04-left-drag.png")
    assert ui.legends().texts == ("I:0.45", "Q:0.40", "Abs:0.60")
    ui.click_at(*origin, button=Qt.MouseButton.MiddleButton)
    ui.screenshot(screenshots / "05-middle-click.png")
    assert ui.legends().texts == ("I:0.35", "Q:0.45", "Abs:0.57")
    ui.click_at(*ui.plot_point(0.8, 0.6), button=Qt.MouseButton.RightButton)
    ui.screenshot(screenshots / "06-right-click.png")
    assert ui.legends().texts == ("I:0.65", "Q:0.30", "Abs:0.72")


def test_native_preview_reflows_and_preserves_interaction(
    qapp, tmp_path: Path, preview_clock: PreviewClock
) -> None:
    assets = FakeArbAssets()
    formula = "0.25 + 0.5*t + I*(0.5 - 0.25*t)"
    assets.set_formula(
        "curve",
        {"segments": [{"duration": 1, "formula": formula}], "normalize": "none"},
    )
    dialog = ArbWaveformDialog(assets)
    dialog.show()
    ui = ComponentDriver(dialog)
    try:
        preview_clock.drain()
        ui.select_table_row("curve", object_name="waveform_assets")
        _check_single_axis_resize(ui, tmp_path)
        _check_native_cursor(ui, tmp_path)
        last_good = ui.legends().texts
        axes = ui.plots().axes[0]
        assert (axes.xlabel, axes.ylabel, axes.visible_curves) == (
            "Time (µs)",
            "Amplitude",
            4,
        )

        ui.edit_table_value(
            formula, "unknown_symbol", object_name="formula_segments", column="formula"
        )
        preview_clock.drain()
        ui.screenshot(tmp_path / "07-last-good.png")
        assert not ui.observe("Save").enabled
        assert any("unsupported" in item.text for item in ui.visible().widgets)
        assert ui.plots().axes[0] == axes
        assert ui.legends().texts == last_good

        _save_repaired_formula(ui, tmp_path)

        ui.edit_table_value(
            "0.5", "0.75", object_name="formula_segments", column="formula"
        )
        ui.screenshot(tmp_path / "09-pending-close.png")
        ui.click("Close")
        assert not ui.visible().widgets
        preview_clock.drain()
    finally:
        dialog.close()
        dialog.deleteLater()

    reopened = ArbWaveformDialog(assets)
    reopened.show()
    ui = ComponentDriver(reopened)
    try:
        preview_clock.drain()
        ui.select_table_row("curve", object_name="waveform_assets")
        ui.screenshot(tmp_path / "10-reopened.png")
        assert ui.legends().texts == ("I:0.50", "Q:0.00", "Abs:0.50")
        assert ui.table_rows(object_name="formula_segments")[0].columns[1] == "0.5"
        ui.click("Close")
        assert not ui.visible().widgets
    finally:
        reopened.close()
        reopened.deleteLater()
