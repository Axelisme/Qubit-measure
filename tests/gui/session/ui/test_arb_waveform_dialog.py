from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QLabel, QWidget
from zcu_tools.gui.session.services import arb_waveform
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.session.ui.arb_waveform_dialog import ArbWaveformDialog
from zcu_tools.gui.widgets import error_colour
from zcu_tools.resources.waveform_assets import ArbWaveformData, FormulaRecipe

from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

from ._waveform_timer import PreviewClock
from ._waveform_ui import FakeWaveformAssets as _FakeController
from ._waveform_ui import PlotGeometry as _Plot
from ._waveform_ui import plot_geometry as _plot_geometry
from ._waveform_ui import plot_point as _plot_point
from ._waveform_ui import readouts as _readouts


@pytest.fixture(autouse=True, name="_qt")
def fixture_qt(qapp):
    """Keep the QApplication available throughout each test."""
    yield


@pytest.fixture
def preview_clock(monkeypatch: pytest.MonkeyPatch):
    clock = PreviewClock()
    monkeypatch.setattr(
        "zcu_tools.gui.session.ui.arb_waveform_dialog.QTimer", clock.timer
    )
    try:
        yield clock
    finally:
        clock.close()


class _Editor:
    """Locate controls through the dialog's public Qt widget tree."""

    def __init__(self, dialog: ArbWaveformDialog) -> None:
        from qtpy.QtWidgets import QCheckBox, QGroupBox, QLabel, QLineEdit, QTableWidget

        self.dialog = dialog
        group = next(
            g for g in dialog.findChildren(QGroupBox) if g.title() == "Formula Recipe"
        )
        self.key = next(iter(group.findChildren(QLineEdit)))
        self.normalize = next(iter(group.findChildren(QCheckBox)))
        self.segments = next(iter(group.findChildren(QTableWidget)))
        self.warning = next(
            label for label in group.findChildren(QLabel) if not label.text()
        )
        self.assets = next(
            t for t in dialog.findChildren(QTableWidget) if t.columnCount() == 3
        )
        self.save = self.button("Save")

    def button(self, text: str):
        from qtpy.QtWidgets import QPushButton

        return next(
            b for b in self.dialog.findChildren(QPushButton) if b.text() == text
        )


def _preview_image(dialog: ArbWaveformDialog) -> QImage:
    preview = dialog.findChild(QWidget, "arb_preview")
    assert preview is not None
    return preview.grab().toImage()


def _preview_readout(dialog: ArbWaveformDialog) -> str:
    label = dialog.findChild(QLabel, "arb_preview_i")
    assert label is not None
    return label.text()


def _assert_formula_error_recovery(
    dlg: ArbWaveformDialog, editor: _Editor, preview_clock: PreviewClock
) -> None:
    """Verify formula errors recover Save availability and the rendered preview."""
    formula_item = editor.segments.item(0, 1)
    assert formula_item is not None
    # "unknown_symbol" has valid structure (non-empty string) but fails render.
    # With the new debounce design, render error surfaces only after the timer fires.
    formula_item.setText("unknown_symbol")
    preview_clock.drain()
    assert not editor.save.isEnabled()
    assert not editor.warning.isHidden()
    assert "unsupported" in editor.warning.text()

    # Fixing the formula triggers cheap validation immediately (no qWait needed).
    formula_item.setText("sin(2*pi*t)")
    assert editor.save.isEnabled()
    assert editor.warning.isHidden()
    preview_clock.drain()
    assert _preview_readout(dlg) == "I:0.00"


# ---------------------------------------------------------------------------
# Existing tests (updated for debounce state machine)
# ---------------------------------------------------------------------------


def test_dialog_validates_segments_and_saves_preview(
    qapp, monkeypatch, preview_clock: PreviewClock
) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import (
        QHeaderView,
        QLabel,
        QPushButton,
    )

    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)

    assert editor.key.text() == "arb_data1"
    assert editor.segments.rowCount() == 3
    default_formula_item = editor.segments.item(0, 1)
    assert default_formula_item is not None
    assert default_formula_item.text().startswith("exp(")
    assert editor.save.isEnabled()
    assert editor.warning.isHidden()
    button_texts = {button.text() for button in dlg.findChildren(QPushButton)}
    assert "New" not in button_texts
    assert "Create ML" not in button_texts
    assert "Preview" not in button_texts
    label_texts = [label.text() for label in dlg.findChildren(QLabel)]
    assert any("<b>I</b>=imaginary unit" in text for text in label_texts)
    assert editor.normalize.isChecked()

    editor.segments.selectRow(0)
    editor.button("Insert After").click()
    assert editor.segments.rowCount() == 4
    editor.button("Delete Segment").click()
    assert editor.segments.rowCount() == 3

    _assert_formula_error_recovery(dlg, editor, preview_clock)

    editor.normalize.setChecked(False)
    editor.save.click()
    assert "arb_data1" in ctrl.assets
    recipe = ctrl.assets["arb_data1"].recipe
    assert recipe is not None
    assert recipe.normalize == "none"
    duration_item = editor.assets.item(0, 1)
    assert duration_item is not None
    assert duration_item.text() == "1.00"

    header = editor.assets.horizontalHeader()
    assert header is not None
    assert editor.assets.horizontalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.ResizeToContents
    assert header.sectionResizeMode(2) == QHeaderView.ResizeMode.Stretch
    dlg.refresh()
    assert editor.assets.horizontalScrollBarPolicy() == (
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert header.sectionResizeMode(1) == QHeaderView.ResizeMode.ResizeToContents
    assert header.sectionResizeMode(2) == QHeaderView.ResizeMode.Stretch

    monkeypatch.setattr(
        "zcu_tools.gui.session.ui.arb_waveform_dialog.QInputDialog.getText",
        lambda *args, **kwargs: ("renamed_data", True),
    )
    editor.button("Rename").click()
    assert "renamed_data" in ctrl.assets
    assert "arb_data1" not in ctrl.assets


# ---------------------------------------------------------------------------
# A. Debounce state machine tests
# ---------------------------------------------------------------------------


def test_A1_cheap_structure_error_is_immediate(
    qapp, preview_clock: PreviewClock
) -> None:
    """Structural errors disable Save synchronously and cancel pending rendering."""
    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)
    preview_clock.drain()
    initial_image = _preview_image(dlg)
    assert not initial_image.isNull()
    assert editor.save.isEnabled()
    deliveries = preview_clock.deliveries

    duration_item = editor.segments.item(0, 0)
    assert duration_item is not None
    # A valid edit arranges a render which the next structural error must cancel.
    duration_item.setText("0.3")
    duration_item.setText("abc")
    assert not editor.save.isEnabled()
    assert not editor.warning.isHidden()
    assert "duration" in editor.warning.text()
    preview_clock.drain()
    assert preview_clock.deliveries == deliveries
    assert _preview_image(dlg) == initial_image


def test_A2_deep_render_error_surfaces_after_debounce(
    qapp, preview_clock: PreviewClock
) -> None:
    """Deep errors appear only on timeout; a burst renders only its final recipe."""
    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)
    preview_clock.drain()
    initial_image = _preview_image(dlg)
    assert not initial_image.isNull()
    deliveries = preview_clock.deliveries

    formula_item = editor.segments.item(0, 1)
    assert formula_item is not None
    formula_item.setText("sin(2*pi*t)")
    # These are virtual milliseconds, not a wall-clock performance assertion.
    preview_clock.advance(200)
    formula_item.setText("unknown_symbol")
    preview_clock.advance(50)  # The first deadline must have been replaced.
    assert preview_clock.deliveries == deliveries
    assert editor.save.isEnabled()
    assert editor.warning.isHidden()
    assert _preview_image(dlg) == initial_image

    preview_clock.drain()
    assert preview_clock.deliveries == deliveries + 1
    assert not editor.save.isEnabled()
    assert not editor.warning.isHidden()
    assert "unsupported" in editor.warning.text()
    assert _preview_image(dlg) == initial_image


def test_A3_data_key_change_does_not_trigger_render(
    qapp, preview_clock: PreviewClock
) -> None:
    """Key edits neither schedule timeouts nor replace the displayed preview."""
    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)
    preview_clock.drain()
    initial_image = _preview_image(dlg)
    assert not initial_image.isNull()
    deliveries = preview_clock.deliveries

    editor.key.setText("some_valid_key")
    preview_clock.drain()
    assert preview_clock.deliveries == deliveries
    assert _preview_image(dlg) == initial_image

    editor.key.setText("1invalid")
    assert not editor.save.isEnabled()
    editor.key.setText("valid_key")
    assert editor.save.isEnabled()
    preview_clock.drain()
    assert preview_clock.deliveries == deliveries
    assert _preview_image(dlg) == initial_image


def test_A4_save_uses_valid_recipe_without_waiting_for_debounce(
    qapp, preview_clock: PreviewClock
) -> None:
    """Save persists the latest edits before delivery and cancels pending preview work."""
    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)
    preview_clock.drain()
    deliveries = preview_clock.deliveries

    formula_item = editor.segments.item(0, 1)
    assert formula_item is not None
    formula_item.setText("sin(2*pi*t)")
    assert editor.save.isEnabled()
    editor.save.click()

    assert "arb_data1" in ctrl.assets
    stored_recipe = ctrl.assets["arb_data1"].recipe
    assert stored_recipe is not None
    assert stored_recipe.segments[0].formula == "sin(2*pi*t)"
    saved_image = _preview_image(dlg)
    assert _preview_readout(dlg) == "I:0.00"
    preview_clock.drain()
    assert preview_clock.deliveries == deliveries
    assert _preview_image(dlg) == saved_image


def test_A5_render_failure_leaves_no_half_baked_state(
    qapp, preview_clock: PreviewClock
) -> None:
    """Failed rendering retains the last good plot; recovery uses the final edits."""
    ctrl = _FakeController()
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)
    preview_clock.drain()
    initial_image = _preview_image(dlg)
    assert not initial_image.isNull()

    formula_item = editor.segments.item(0, 1)
    assert formula_item is not None
    formula_item.setText("unknown_symbol")
    preview_clock.drain()
    assert _preview_image(dlg) == initial_image
    assert not editor.save.isEnabled()
    assert not editor.warning.isHidden()

    formula_item.setText("cos(2*pi*t)")
    preview_clock.drain()
    assert editor.save.isEnabled()
    assert editor.warning.isHidden()
    assert _preview_image(dlg) != initial_image
    assert _preview_readout(dlg) == "I:1.00"
    # Save independently renders the current recipe through the asset collaborator.
    editor.save.click()
    saved_data = ctrl.assets["arb_data1"]
    assert saved_data.recipe is not None
    assert saved_data.recipe.segments[0].formula == "cos(2*pi*t)"


def test_A6_save_with_deep_invalid_formula_reports_save_failed(
    qapp, monkeypatch, preview_clock: PreviewClock
) -> None:
    """Save in the optimistic window with a render-failing formula shows 'Save failed'."""
    ctrl = _FakeController()
    dialogs = RecordingDialogPresenter()
    dlg = ArbWaveformDialog(ctrl, dialog_presenter=dialogs)
    editor = _Editor(dlg)
    preview_clock.drain()

    formula_item = editor.segments.item(0, 1)
    assert formula_item is not None
    formula_item.setText("unknown_symbol")
    # Do NOT wait for debounce — we're in the optimistic Save-enabled window.
    assert editor.save.isEnabled()

    editor.save.click()

    # Service attempted render → failed → "Save failed" box shown.
    assert len(dialogs.calls) == 1
    assert dialogs.calls[0].kind == "critical"
    assert dialogs.calls[0].title == "Save failed"
    # No asset was stored.
    assert "arb_data1" not in ctrl.assets


# ---------------------------------------------------------------------------
# B. save/load split try
# ---------------------------------------------------------------------------


def test_B7_reload_failure_reports_reload_failed_not_save_failed(
    qapp, monkeypatch, preview_clock: PreviewClock
) -> None:
    """When save succeeds but reload fails, the user sees 'Reload failed', not 'Save failed'.

    The patched load fails only on the first call so that the subsequent
    _on_asset_selection_changed triggered by refresh() can load normally;
    _on_asset_selection_changed only catches ArbWaveformError, not RuntimeError.
    """
    ctrl = _FakeController()
    dialogs = RecordingDialogPresenter()
    dlg = ArbWaveformDialog(ctrl, dialog_presenter=dialogs)
    editor = _Editor(dlg)
    preview_clock.drain()

    # Fail only the first call to load_data after save (simulates a
    # transient disk error exactly at reload time, not at subsequent selection loads).
    original_load = ctrl.load_data
    fail_next: list[bool] = [True]  # mutable cell; no nonlocal needed

    def failing_load_once(data_key: str) -> ArbWaveformData:
        if data_key in ctrl.assets and fail_next[0]:
            fail_next[0] = False
            raise RuntimeError("disk read failure")
        return original_load(data_key)

    monkeypatch.setattr(ctrl, "load_data", failing_load_once)

    editor.save.click()

    # Asset was saved successfully.
    assert "arb_data1" in ctrl.assets
    assert editor.assets.currentRow() >= 0
    selected = editor.assets.item(editor.assets.currentRow(), 0)
    assert selected is not None
    assert selected.text() == "arb_data1"
    # Error reported as "Reload failed", not "Save failed".
    assert len(dialogs.calls) == 1
    assert dialogs.calls[0].kind == "critical"
    assert dialogs.calls[0].title == "Reload failed"


def test_asset_load_failure_keeps_editor_state(
    qapp, monkeypatch, preview_clock: PreviewClock
) -> None:
    """Failed selection keeps the draft and cannot silently authorize overwrite."""
    from qtpy.QtWidgets import QMessageBox
    from zcu_tools.resources.waveform_assets import ArbWaveformError

    ctrl = _FakeController()
    ctrl.set_formula(
        "broken",
        {"segments": [{"duration": 0.002, "formula": "0.25"}], "normalize": "none"},
    )
    original_data = ctrl.assets["broken"]
    save_observer = MagicMock(wraps=ctrl.set_formula)
    monkeypatch.setattr(ctrl, "set_formula", save_observer)
    questions = MagicMock(return_value=QMessageBox.StandardButton.No)
    dialogs = RecordingDialogPresenter()
    monkeypatch.setattr(QMessageBox, "question", questions)
    dlg = ArbWaveformDialog(ctrl, dialog_presenter=dialogs)
    editor = _Editor(dlg)
    preview_clock.drain()
    draft_key = editor.key.text()

    # The real table lists the asset, but the public load boundary fails.
    load_calls: list[str] = []

    def _raise_load(data_key: str) -> ArbWaveformData:
        load_calls.append(data_key)
        raise ArbWaveformError("corrupt asset", reason="load_failed")

    monkeypatch.setattr(ctrl, "load_data", _raise_load)
    assert editor.assets.rowCount() == 1
    asset_item = editor.assets.item(0, 0)
    assert asset_item is not None
    assert asset_item.text() == "broken"
    editor.assets.selectRow(0)

    assert load_calls == ["broken"]
    assert editor.key.text() == draft_key
    # Warning is shown (the dialog is never .show()n in tests, so check the
    # explicit hidden flag rather than isVisible(), which needs a shown ancestry).
    assert not editor.warning.isHidden()
    assert "corrupt asset" in editor.warning.text()

    # Remembering the failed selection as the current asset would skip this
    # confirmation. Check the warning first: editing the key revalidates it.
    editor.key.setText("broken")
    editor.save.click()
    questions.assert_called_once_with(
        dlg,
        "Overwrite waveform",
        "Overwrite existing arbitrary waveform 'broken'?",
    )
    save_observer.assert_not_called()
    assert ctrl.assets["broken"] is original_data
    assert load_calls == ["broken"]
    dialogs.assert_no_unexpected_messages()


# ---------------------------------------------------------------------------
# E. Typed recipe
# ---------------------------------------------------------------------------


def test_E12_recipe_from_ui_returns_formula_recipe(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save delivers a typed FormulaRecipe, never a plain dict."""
    ctrl = _FakeController()
    observer = MagicMock(wraps=ctrl.set_formula)
    monkeypatch.setattr(ctrl, "set_formula", observer)
    dlg = ArbWaveformDialog(ctrl)
    editor = _Editor(dlg)

    assert editor.save.isEnabled()
    editor.save.click()
    observer.assert_called_once()
    assert observer.call_args is not None
    result = observer.call_args.args[1]
    assert isinstance(result, FormulaRecipe)
    assert len(result.segments) == 3
    assert result.normalize in ("peak", "none")


def test_save_button_persists_without_remote_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy.QtWidgets import QPushButton

    state = SessionState(
        SessionEnv(
            parameters=None,
            soc=None,
            soccfg=None,
            database_path=str(tmp_path),
        )
    )
    assets = arb_waveform.ArbWaveformService(state)
    dialogs = RecordingDialogPresenter()

    def unavailable(*_args: object, **_kwargs: object) -> str:
        raise OSError("PNG export unavailable")

    monkeypatch.setattr(arb_waveform, "render_preview_png", unavailable)
    dialog = ArbWaveformDialog(assets, dialog_presenter=dialogs)
    try:
        save = next(
            button
            for button in dialog.findChildren(QPushButton)
            if button.text() == "Save"
        )
        assert save.isEnabled()
        save.click()
        assert assets.list_data_keys() == ["arb_data1"]
        assert assets.load_data("arb_data1").recipe is not None
        assert state.version.get("arb_waveforms") == 1
        dialogs.assert_no_unexpected_messages()
    finally:
        dialog.close()


def test_close_retires_pending_preview_before_reopening(
    qtbot, preview_clock: PreviewClock, resize_clock: PreviewClock, tmp_path: Path
) -> None:
    assets = _FakeController()
    assets.set_formula(
        "pulse", {"segments": [{"duration": 1, "formula": "1"}], "normalize": "none"}
    )
    dialog = ArbWaveformDialog(assets)
    qtbot.addWidget(dialog)
    dialog.show()
    driver = ComponentDriver(dialog)
    driver.select_table_row("pulse", object_name="waveform_assets")
    preview_clock.drain()
    driver.resize_window(980, 620)
    resize_clock.drain()

    driver.edit_table_value(
        "1", "unknown_symbol", object_name="formula_segments", column="formula"
    )
    assert driver.observe("Save").enabled
    pending = _plot_geometry(driver, driver.screenshot(tmp_path / "01-pending.png"))
    deliveries = resize_clock.deliveries
    driver.resize_window(1300, 620)
    driver.click("Close")
    assert driver.dialogs() == ()
    resize_clock.drain()
    assert resize_clock.deliveries == deliveries, "resize delivered after Close"

    # Show may render the new viewport, but it must not revalidate the old draft.
    dialog.show()
    resize_clock.drain()
    preview_clock.drain()
    assert driver.observe("Save").enabled, "closed draft rendered after reopening"
    reopened = _plot_geometry(driver, driver.screenshot(tmp_path / "02-reopened.png"))
    assert reopened.width - pending.width > 160
    assert _readouts(driver) == (1.0, 0.0, 1.0)

    # Reopening must also accept fresh edits, not silence all later deliveries.
    driver.edit_table_value(
        "unknown_symbol",
        "another_unknown",
        object_name="formula_segments",
        column="formula",
    )
    preview_clock.drain()
    assert not driver.observe("Save").enabled
    driver.screenshot(tmp_path / "03-fresh-edit-delivered.png")


def test_preview_and_close_remain_visible_when_window_shrinks(tmp_path: Path) -> None:
    formula = "0.8*(1-t) + 0.6*I*t"
    assets = _FakeController()
    assets.set_formula(
        "ramp",
        {"segments": [{"duration": 1, "formula": formula}], "normalize": "none"},
    )
    dialog = ArbWaveformDialog(assets)
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        driver.resize_window(1100, 700)
        qt_until(
            lambda: driver.observe(object_name="arb_preview_i").visible,
            label="initial normalized draft",
        )
        driver.screenshot(tmp_path / "01-open.png")
        driver.select_table_row("ramp", object_name="waveform_assets")
        asset = driver.screenshot(tmp_path / "02-asset.png")
        assert _readouts(driver) == (0.80, 0.00, 0.80)

        driver.drag_at(
            _plot_point(driver, asset, 0.1), _plot_point(driver, asset, 0.25)
        )
        driver.screenshot(tmp_path / "03-drag.png")
        assert _readouts(driver) == pytest.approx((0.60, 0.15, 0.62), abs=0.01)

        driver.resize_window(980, 560)
        # Observe the real Qt timer via the complete frame, not a fixed delay.
        narrow = tmp_path / "04-narrow.png"
        preview_bounds = driver.observe(object_name="arb_preview").bounds
        assert preview_bounds is not None
        qt_until(
            lambda: (
                _plot_geometry(driver, driver.screenshot(narrow)).width
                > 0.8 * preview_bounds[2]
            ),
            label="narrow frame fills its viewport",
        )
        size = driver.window_size()
        assert size.width() <= 980
        assert size.height() <= 560
        close = driver.observe("Close")
        assert close.enabled and close.fully_visible
        assert _readouts(driver) == pytest.approx((0.60, 0.15, 0.62), abs=0.01)

        driver.drag_at(
            _plot_point(driver, narrow, 0.25), _plot_point(driver, narrow, 0.75)
        )
        driver.screenshot(tmp_path / "05-narrow-drag.png")
        assert _readouts(driver) == pytest.approx((0.20, 0.45, 0.49), abs=0.01)

        driver.edit_table_value(
            formula, "unknown_symbol", object_name="formula_segments", column="formula"
        )
        qt_until(lambda: not driver.observe("Save").enabled, label="formula error")
        driver.screenshot(tmp_path / "06-invalid-retains-plot.png")
        assert _readouts(driver) == pytest.approx((0.20, 0.45, 0.49), abs=0.01)
        assert any("unsupported" in widget.text for widget in driver.visible().widgets)

        driver.click("Close")
        assert driver.dialogs() == ()
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.fixture
def resize_clock(monkeypatch: pytest.MonkeyPatch):
    """Control external resize delivery without waiting for wall-clock time."""
    clock = PreviewClock()
    monkeypatch.setattr(
        "zcu_tools.gui.session.ui._arb_preview_widget.QTimer",
        clock.timer,
        raising=False,
    )
    try:
        yield clock
    finally:
        clock.close()


def _resize_preview(
    driver: ComponentDriver,
    clock: PreviewClock,
    screenshot: Path,
    width: int,
    height: int,
) -> _Plot:
    driver.resize_window(width, height)
    clock.drain()
    size = driver.window_size()
    assert (size.width(), size.height()) == (width, height)
    assert driver.observe("Close").fully_visible
    return _plot_geometry(driver, driver.screenshot(screenshot))


def test_preview_axes_grow_when_only_the_window_width_grows(
    qtbot, preview_clock: PreviewClock, resize_clock: PreviewClock, tmp_path: Path
) -> None:
    formula = "0.8*(1-t) + 0.6*I*t"
    assets = _FakeController()
    assets.set_formula(
        "ramp", {"segments": [{"duration": 1, "formula": formula}], "normalize": "none"}
    )
    dialog = ArbWaveformDialog(assets)
    qtbot.addWidget(dialog)
    dialog.show()
    driver = ComponentDriver(dialog)
    driver.select_table_row("ramp", object_name="waveform_assets")
    preview_clock.drain()

    narrow = _resize_preview(driver, resize_clock, tmp_path / "01-narrow.png", 980, 620)
    driver.drag_at(narrow.point(0.1), narrow.point(0.25))
    driver.screenshot(tmp_path / "02-narrow-drag.png")
    before = _readouts(driver)
    assert before == pytest.approx((0.60, 0.15, 0.62), abs=0.01)

    deliveries = resize_clock.deliveries
    driver.resize_window(1100, 620)
    driver.resize_window(1210, 620)
    wide = _resize_preview(driver, resize_clock, tmp_path / "03-wide.png", 1300, 620)
    assert wide.width - narrow.width > 160, (narrow.width, wide.width)
    assert resize_clock.deliveries == deliveries + 1
    assert wide.cursor_fraction == pytest.approx(0.25, abs=0.01)
    assert _readouts(driver) == before

    driver.edit_table_value(
        formula, "unknown_symbol", object_name="formula_segments", column="formula"
    )
    tall = _resize_preview(
        driver, resize_clock, tmp_path / "04-tall-pending.png", 1300, 800
    )
    assert tall.height - wide.height > 45, (wide.height, tall.height)
    assert driver.observe("Save").enabled, "resize must not validate a pending draft"
    assert tall.cursor_fraction == pytest.approx(0.25, abs=0.01)
    assert _readouts(driver) == before

    preview_clock.drain()
    assert not driver.observe("Save").enabled
    invalid = _resize_preview(
        driver, resize_clock, tmp_path / "05-resized-invalid.png", 1150, 800
    )
    assert invalid.width < tall.width - 75
    assert invalid.cursor_fraction == pytest.approx(0.25, abs=0.01)
    assert _readouts(driver) == before
    assert not driver.observe("Save").enabled
    assert any("unsupported" in widget.text for widget in driver.visible().widgets)
    driver.drag_at(invalid.point(0.25), invalid.point(0.75))
    dragged = _plot_geometry(
        driver, driver.screenshot(tmp_path / "06-resized-drag.png")
    )
    assert dragged.cursor_fraction == pytest.approx(0.75, abs=0.01)
    assert _readouts(driver) == pytest.approx((0.20, 0.45, 0.49), abs=0.01)
    driver.click("Close")


@pytest.fixture
def density_editor(qapp):
    assets = _FakeController()
    recipe: dict[str, object] = {
        "segments": [{"duration": 0.01, "formula": "0.5"}],
        "normalize": "none",
    }
    assets.set_formula("dense", {**recipe, "render_samples_per_us": 2500})
    assets.set_formula("legacy", recipe)
    dialog = ArbWaveformDialog(assets)
    dialog.show()
    try:
        yield ComponentDriver(dialog), assets
    finally:
        dialog.close()
        qapp.processEvents()
        dialog.deleteLater()


def test_formula_editor_loads_asset_density(density_editor, tmp_path: Path) -> None:
    ui, _ = density_editor
    qt_until(
        lambda: ui.observe(object_name="arb_preview_i").visible,
        label="default waveform preview",
    )
    ui.screenshot(tmp_path / "01-default-draft.png")
    assert _readouts(ui) == (0.0, 0.0, 0.0)
    assert ui.text_input(object_name="render_samples_per_us").text == "1000"

    ui.select_table_row("dense", object_name="waveform_assets")
    ui.screenshot(tmp_path / "02-dense-asset.png")
    assert ui.text_input(object_name="render_samples_per_us").text == "2500"

    ui.select_table_row("legacy", object_name="waveform_assets")
    ui.screenshot(tmp_path / "03-legacy-asset.png")
    assert ui.text_input(object_name="render_samples_per_us").text == "1000"


def test_formula_edit_preserves_density_when_saved(
    density_editor, tmp_path: Path
) -> None:
    ui, assets = density_editor
    ui.select_table_row("dense", object_name="waveform_assets")
    ui.edit_table_value(
        "0.5", "-0.25", object_name="formula_segments", column="formula"
    )
    qt_until(
        lambda: ui.observe(object_name="arb_preview_i").text == "I:-0.25",
        label="edited formula preview",
    )
    ui.screenshot(tmp_path / "04-formula-preview.png")
    ui.click("Save")
    ui.screenshot(tmp_path / "05-formula-saved.png")

    stored = assets.load_data("dense")
    assert stored.recipe is not None
    assert stored.recipe.segments[0].formula == "-0.25"
    assert stored.recipe.render_samples_per_us == 2500
    assert stored.time.size == 26


def test_density_edit_updates_preview_and_saved_samples(
    preview_clock: PreviewClock, density_editor, tmp_path: Path
) -> None:
    ui, assets = density_editor
    ui.select_table_row("legacy", object_name="waveform_assets")
    # With 1000 samples/µs the preview connects peaks only. At 2000, its
    # midpoint is the eleventh sample step, which falls on a trough.
    ui.edit_table_value(
        "0.01", "0.011", object_name="formula_segments", column="duration (us)"
    )
    ui.edit_table_value(
        "0.5", "cos(2000*pi*t)", object_name="formula_segments", column="formula"
    )
    preview_clock.drain()
    legacy = ui.screenshot(tmp_path / "06-legacy-preview.png")
    ui.click_at(*_plot_point(ui, legacy, 0.5))
    assert _readouts(ui)[0] == 1.0

    ui.enter_text("Samples/µs", "2000", commit=False)
    preview_clock.drain()
    dense = ui.screenshot(tmp_path / "07-density-preview.png")
    ui.click_at(*_plot_point(ui, dense, 0.5))
    ui.screenshot(tmp_path / "08-density-cursor.png")
    assert _readouts(ui)[0] < -0.8
    ui.click("Save")
    ui.screenshot(tmp_path / "09-density-saved.png")
    stored = assets.load_data("legacy")
    assert stored.recipe is not None
    assert stored.recipe.render_samples_per_us == 2000
    assert stored.time.size == 23

    ui.enter_text("Samples/µs", "1000.0", commit=False)
    preview_clock.drain()
    restored = ui.screenshot(tmp_path / "10-default-density-preview.png")
    ui.click_at(*_plot_point(ui, restored, 0.5))
    assert _readouts(ui)[0] == 1.0
    ui.click("Save")
    ui.screenshot(tmp_path / "11-default-density-saved.png")
    stored = assets.load_data("legacy")
    assert stored.recipe is not None
    assert "render_samples_per_us" not in stored.recipe.to_dict()
    assert stored.time.size == 12


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0", "finite positive number"),
        ("oops", "must be a number"),
        ("100000100", "exceeds 1,000,001 samples"),
    ],
)
def test_invalid_density_warns_and_blocks_save(
    density_editor, tmp_path: Path, value: str, message: str
) -> None:
    ui, assets = density_editor
    ui.select_table_row("dense", object_name="waveform_assets")
    ui.enter_text("Samples/µs", value, commit=False)
    ui.screenshot(tmp_path / f"09-invalid-density-{value}.png")
    warnings = [
        widget
        for widget in ui.visible().widgets
        if widget.kind == "QLabel" and message in widget.text
    ]
    assert len(warnings) == 1 and "Samples/µs" in warnings[0].text
    assert not ui.observe("Save").enabled
    assert _readouts(ui) == (0.5, 0.0, 0.5)
    ui.click("Save")
    stored = assets.load_data("dense")
    assert stored.recipe is not None
    assert stored.recipe.render_samples_per_us == 2500
    assert stored.time.size == 26


def test_empty_assets_hint_tracks_refresh(entry_waveform_dialog) -> None:
    from qtpy.QtWidgets import QLabel

    dialog, assets = entry_waveform_dialog
    hint = next(
        (
            label
            for label in dialog.findChildren(QLabel)
            if label.text() == "No waveforms saved yet"
        ),
        None,
    )
    assert hint is not None
    assert hint.isVisible()
    recipe = FormulaRecipe.from_raw(
        {"segments": [{"duration": 0.1, "formula": "1"}], "normalize": "peak"}
    )
    assets.set_formula("wave", recipe, overwrite=False)
    dialog.refresh()
    assert not hint.isVisible()
    assets.delete("wave")
    dialog.refresh()
    assert hint.isVisible()


def test_close_is_in_bottom_right_footer(entry_waveform_dialog, qapp) -> None:
    from qtpy.QtCore import QPoint
    from qtpy.QtWidgets import QPushButton, QSplitter

    dialog, _ = entry_waveform_dialog
    close = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Close")
    splitter = dialog.findChild(QSplitter)
    assert splitter is not None
    close_top = close.mapTo(dialog, QPoint(0, 0))
    splitter_bottom = splitter.mapTo(dialog, QPoint(0, splitter.height()))
    assert close_top.y() >= splitter_bottom.y()
    assert close_top.x() > dialog.width() / 2
    dialog.resize(dialog.width() + 100, dialog.height() + 100)
    qapp.processEvents()
    assert (
        close.mapTo(dialog, QPoint(0, 0)).y()
        >= splitter.mapTo(dialog, QPoint(0, splitter.height())).y()
    )
    close.click()
    assert not dialog.isVisible()


def test_arb_error_uses_theme_foreground(qapp, window_palette):
    from qtpy.QtWidgets import QLabel, QTableWidget

    state = SessionState(SessionEnv(parameters=None, soc=None, soccfg=None))
    dialog = ArbWaveformDialog(arb_waveform.ArbWaveformService(state))
    try:
        dialog.setPalette(window_palette)
        segments = next(
            table
            for table in dialog.findChildren(QTableWidget)
            if table.columnCount() == 2
        )
        duration = segments.item(0, 0)
        assert duration is not None
        duration.setText("not a duration")
        label = next(
            label
            for label in dialog.findChildren(QLabel)
            if not label.isHidden() and "duration" in label.text().lower()
        )
        label.ensurePolished()
        assert label.palette().color(label.foregroundRole()) == error_colour(label)
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_arb_feedback_switches_between_error_and_info(entry_waveform_dialog, qapp):
    from qtpy.QtGui import QColor, QPalette
    from qtpy.QtWidgets import QLabel, QTableWidget
    from zcu_tools.gui.widgets import warning_colour
    from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

    dialog, assets = entry_waveform_dialog
    palette = dialog.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#353535"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#353535"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#eeeeee"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#eeeeee"))
    dialog.setPalette(palette)
    ArbWaveformDatabase(assets.root_path()).save("raw", [0.0, 1.0], [0.0, 1.0])
    dialog.refresh()
    segments = next(
        table for table in dialog.findChildren(QTableWidget) if table.columnCount() == 2
    )
    duration = segments.item(0, 0)
    assert duration is not None
    duration.setText("not a duration")
    label = next(
        label
        for label in dialog.findChildren(QLabel)
        if not label.isHidden() and "duration" in label.text().lower()
    )
    label.ensurePolished()
    assert label.palette().color(label.foregroundRole()) == error_colour(dialog)

    listing = next(
        table for table in dialog.findChildren(QTableWidget) if table.columnCount() == 3
    )
    listing.selectRow(0)
    assert "no formula recipe" in label.text()
    assert label.palette().color(label.foregroundRole()) == warning_colour(dialog)

    duration = segments.item(0, 0)
    assert duration is not None
    duration.setText("not a duration")
    assert label.palette().color(label.foregroundRole()) == error_colour(dialog)
