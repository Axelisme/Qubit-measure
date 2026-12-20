"""Expression preview and direct/eval transitions through the public Qt widget seam."""

from __future__ import annotations

import pytest
from qtpy.QtCore import QPoint, QTimer
from qtpy.QtGui import QContextMenuEvent, QPalette
from qtpy.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QMenu,
    QWidget,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.expression import EvalRef
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.gui.session.ui.eval_field import EvalNumericField
from zcu_tools.gui.widgets import error_colour, mixed_colour

from tests.gui.session.ui._parameter_fakes import make_parameters


def _field(
    parameters: DocumentSetCapture | None = None,
    *,
    decimals: int = 6,
    minimum: float = -1e9,
    maximum: float = 1e9,
) -> EvalNumericField:
    return EvalNumericField(
        minimum=minimum,
        maximum=maximum,
        decimals=decimals,
        parameter_provider=lambda: parameters,
        type_=float,
    )


def _spin(field: EvalNumericField) -> QDoubleSpinBox:
    spin = field.findChild(QDoubleSpinBox)
    assert spin is not None
    return spin


def _edit(field: EvalNumericField) -> QLineEdit:
    return next(
        edit for edit in field.findChildren(QLineEdit) if edit.parent() is field
    )


def _ghost(field: EvalNumericField) -> QLabel:
    ghost = field.findChild(QLabel)
    assert ghost is not None
    ghost.ensurePolished()
    return ghost


def _choose_mode(widget: QWidget, text: str) -> None:
    """Choose a real context-menu action; callbacks collect facts instead of raising."""
    chosen: list[str] = []

    def choose() -> None:
        menu = QApplication.activePopupWidget()
        if isinstance(menu, QMenu):
            for action in menu.actions():
                if action.text() == text:
                    chosen.append(action.text())
                    action.trigger()
                    break
            menu.close()

    def close_popup() -> None:
        popup = QApplication.activePopupWidget()
        if popup is not None:
            popup.close()

    timeout = QTimer(widget)
    timeout.setSingleShot(True)
    timeout.timeout.connect(close_popup)
    # The queued chooser closes the real modal menu; this only guards a broken handoff.
    timeout.start(30_000)
    QTimer.singleShot(0, choose)
    try:
        widget.customContextMenuRequested.emit(QPoint(0, 0))
        assert chosen == [text]
    finally:
        timeout.stop()


def test_direct_default_read_raw_returns_float(qapp):
    field = _field()
    field.load_direct(1.5)
    result = field.read_raw()
    assert isinstance(result, float)
    assert result == pytest.approx(1.5)


def test_direct_default_mode_is_direct(qapp):
    field = _field()
    assert field.read_raw() == 0.0
    assert not _spin(field).isHidden()
    assert _edit(field).isHidden()
    assert _ghost(field).isHidden()


def test_eval_mode_read_raw_returns_eval_ref(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_expression("general.ext.flx_int")
    result = field.read_raw()
    assert isinstance(result, EvalRef)
    assert result.expr == "general.ext.flx_int"
    assert result.type_ is float


def test_eval_mode_ghost_shows_resolved_value(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_expression("0")
    _edit(field).setText("general.ext.flx_int")
    assert _ghost(field).text() == "= 0.5"
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == mixed_colour(
        field.palette().color(QPalette.ColorRole.Text),
        field.palette().color(QPalette.ColorRole.Window),
        0.42,
    )
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) != error_colour(_ghost(field))


def test_undefined_name_shows_red_ghost(qapp):
    field = _field(make_parameters({}))
    field.load_expression("general.ext.missing_var")
    assert _ghost(field).text() == "= ?"
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == error_colour(_ghost(field))
    assert _ghost(field).toolTip()


def test_syntax_error_shows_red_ghost(qapp):
    field = _field(make_parameters({}))
    field.load_expression("general.ext.r_f[")
    assert _ghost(field).text() == "= ?"
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == error_colour(_ghost(field))


def test_eval_to_direct_carries_resolved_value(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_expression("general.ext.flx_int")
    _choose_mode(_edit(field), "Use direct value")
    result = field.read_raw()
    assert isinstance(result, float)
    assert result == pytest.approx(0.5)


def test_disabling_field_dismisses_open_expression_mode_menu(qapp) -> None:
    field = _field()
    field.load_expression("1.5")
    field.show()
    expression = _edit(field)
    popups_still_open = []

    def disable_field() -> None:
        menu = QApplication.activePopupWidget()
        field.setEnabled(False)
        if isinstance(menu, QMenu):
            popups_still_open.append(menu.isVisible())
            menu.close()  # Unwind the nested loop even on the pre-fix path.

    point = expression.rect().center()
    QTimer.singleShot(0, disable_field)
    try:
        QApplication.sendEvent(
            expression,
            QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse, point, expression.mapToGlobal(point)
            ),
        )
        assert popups_still_open == [False]
        assert isinstance(field.read_raw(), EvalRef)
    finally:
        field.close()
        field.deleteLater()
        qapp.processEvents()


def test_eval_to_direct_falls_back_to_stored_value_on_unresolved(qapp):
    field = _field(make_parameters({}))
    field.load_direct(7.0)
    field.load_expression("general.ext.missing_var")
    _choose_mode(_edit(field), "Use direct value")
    assert field.read_raw() == pytest.approx(7.0)


@pytest.mark.parametrize("limit", [-120.0, 30.0])
def test_eval_to_direct_accepts_inclusive_bounds(qapp, limit: float) -> None:
    field = _field(minimum=-120.0, maximum=30.0)
    field.load_expression(str(limit), direct_fallback=-20.0)
    _choose_mode(_edit(field), "Use direct value")
    assert field.read_raw() == limit


def test_out_of_range_expression_returns_to_latest_readback(qapp) -> None:
    field = _field(minimum=-120.0, maximum=30.0)
    field.load_direct(-20.0)
    field.load_expression("35")
    field.load_direct(-10.0)  # Device readback while the expression is being edited.
    _choose_mode(_edit(field), "Use direct value")
    assert field.read_raw() == -10.0


@pytest.mark.parametrize(
    ("failure", "logged"),
    [
        (RuntimeError("source fault"), ["parameter source failed"]),
        (FailedPreconditionError("no active context"), []),
    ],
)
def test_leaving_expression_logs_only_unexpected_source_failures(
    qapp, caplog, failure: Exception, logged: list[str]
) -> None:
    def provider() -> DocumentSetCapture:
        raise failure

    field = EvalNumericField(
        minimum=-1e9, maximum=1e9, decimals=6, parameter_provider=provider
    )
    field.load_expression("general.ext.flx_int", direct_fallback=7.0)
    with caplog.at_level("ERROR"):
        _choose_mode(_edit(field), "Use direct value")
    assert field.read_raw() == 7.0
    assert [record.message for record in caplog.records] == logged
    assert all(record.exc_info is not None for record in caplog.records)


def test_load_direct_in_eval_mode_preserves_expression(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_expression("general.ext.flx_int")
    field.load_direct(9.0)
    result = field.read_raw()
    assert isinstance(result, EvalRef)
    assert result.expr == "general.ext.flx_int"
    assert _edit(field).text() == "general.ext.flx_int"
    field.reset_to_direct()
    assert field.read_raw() == pytest.approx(9.0)


def test_reset_to_direct_from_eval_mode(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_direct(3.0)
    field.load_expression("general.ext.flx_int")
    field.reset_to_direct()
    assert field.read_raw() == pytest.approx(3.0)
    assert not _spin(field).isHidden()
    assert _edit(field).isHidden()
    assert _ghost(field).isHidden()


def test_load_expression_switches_to_eval_mode(qapp):
    field = _field(make_parameters({"frequency_mhz": 4567.0}))
    field.load_expression("general.ext.frequency_mhz", direct_fallback=1.25)
    assert not _edit(field).isHidden()
    assert _spin(field).isHidden()
    result = field.read_raw()
    assert isinstance(result, EvalRef)
    assert result.expr == "general.ext.frequency_mhz"


def test_no_context_parameter_provider_shows_red_ghost(qapp):
    def provider() -> DocumentSetCapture:
        raise RuntimeError("no active context")

    field = EvalNumericField(
        minimum=-1e9, maximum=1e9, decimals=6, parameter_provider=provider
    )
    field.load_expression("general.ext.flx_int")
    assert _ghost(field).text() == "= ?"
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == error_colour(_ghost(field))
    assert "no active context" in _ghost(field).toolTip()


def test_ghost_strips_trailing_zeros(qapp):
    field = _field(make_parameters({"r_f": 6000.0}), decimals=3)
    field.load_expression("general.ext.r_f")
    assert _ghost(field).text() == "= 6000.0"


def test_context_menu_action_direct_to_eval(qapp):
    field = _field()
    field.load_direct(2.5)
    _choose_mode(_spin(field), "Use expression")
    result = field.read_raw()
    assert isinstance(result, EvalRef)
    assert result.expr == "2.5"
    assert not _edit(field).isHidden()
    assert _spin(field).isHidden()


def test_read_raw_eval_carries_min_max(qapp):
    field = _field(minimum=1e-9, maximum=1e9, decimals=9)
    field.load_expression("1.0")
    result = field.read_raw()
    assert isinstance(result, EvalRef)
    assert result.minimum == 1e-9
    assert result.maximum == 1e9


def test_ghost_above_max_shows_red(qapp):
    field = _field(make_parameters({"x": 200.0}), minimum=0.0, maximum=100.0)
    field.load_expression("general.ext.x")
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == error_colour(_ghost(field))
    assert "out of range" in _ghost(field).toolTip()


def test_ghost_below_min_shows_red(qapp):
    field = _field(make_parameters({"x": 0.0}), minimum=1e-9)
    field.load_expression("general.ext.x")
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == error_colour(_ghost(field))
    assert "out of range" in _ghost(field).toolTip()


def test_ghost_in_range_shows_gray(qapp):
    field = _field(make_parameters({"x": 50.0}), minimum=0.0, maximum=100.0)
    field.load_expression("general.ext.x")
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) == mixed_colour(
        field.palette().color(QPalette.ColorRole.Text),
        field.palette().color(QPalette.ColorRole.Window),
        0.42,
    )
    assert _ghost(field).palette().color(
        _ghost(field).foregroundRole()
    ) != error_colour(_ghost(field))
    assert _ghost(field).toolTip() == ""


def test_context_menu_action_eval_to_direct(qapp):
    field = _field(make_parameters({"flx_int": 0.5}))
    field.load_expression("general.ext.flx_int")
    _choose_mode(_edit(field), "Use direct value")
    assert field.read_raw() == pytest.approx(0.5)
    assert not _spin(field).isHidden()
    assert _edit(field).isHidden()


def test_context_free_calculation_resolves_but_parameter_path_is_unresolved(qapp):
    field = _field()
    field.load_expression("sqrt(4) + 1")
    assert _ghost(field).text() == "= 3.0"
    field.load_expression("qubit.freq")
    assert _ghost(field).text() == "= ?"
    assert _ghost(field).toolTip()


@pytest.mark.parametrize("expression", ["unknown_name", "20", "-20"])
def test_eval_error_uses_theme_foreground(qapp, window_palette, expression):
    field = _field(minimum=-10, maximum=10)
    field.setPalette(window_palette)
    field.load_expression(expression)
    ghost = _ghost(field)
    assert ghost.palette().color(ghost.foregroundRole()) == error_colour(ghost)
    assert ghost.font().italic()


def test_eval_success_replaces_error_with_secondary(qapp, window_palette):
    field = _field(minimum=-10, maximum=10)
    field.setPalette(window_palette)
    field.load_expression("unknown_name")
    field.load_expression("5")
    ghost = _ghost(field)
    ghost.ensurePolished()
    assert ghost.palette().color(ghost.foregroundRole()) == mixed_colour(
        field.palette().color(QPalette.ColorRole.Text),
        field.palette().color(QPalette.ColorRole.Window),
        0.42,
    )
    assert ghost.font().italic()
