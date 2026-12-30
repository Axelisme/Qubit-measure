from collections.abc import Iterator
from typing import Literal

import pytest
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
)
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import FitChangedPayload
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.state import FitState, FluxDepState
from zcu_tools.gui.app.fluxdep.ui._search_form import SearchSettingsForm
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.gui.app.fluxdep.ui.transitions_form import (
    TransitionsForm,
    format_pairs,
    parse_pairs,
)
from zcu_tools.gui.plotting.explicit import QtPlotHost
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.gui.widgets.spinbox import FiniteFloatSpinBox

from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import perfect_fit_for_capture
from tests.gui.app.fluxdep._search_runtime import ControlledBackground
from tests.gui.app.fluxdep._window import named

_DB = "fluxdep.fit.search_db"
_PRESET = "fluxdep.fit.bounds_preset"
_SEARCH = "fluxdep.fit.search"


@pytest.fixture
def settings(qapp) -> Iterator[tuple[SearchSettingsForm, Controller]]:
    ctrl = Controller(FluxDepState())
    form = SearchSettingsForm(ctrl)
    try:
        yield form, ctrl
    finally:
        form.dispose()
        form.deleteLater()
        ctrl.interactive.dispose()


def test_each_preset_fills_its_own_bounds_and_a_custom_edit_changes_the_caption(
    settings: tuple[SearchSettingsForm, Controller],
) -> None:
    form, ctrl = settings
    form.load_fit(FitState(search_db="old.h5", EJb=(3.125, 15.0)))
    preset = named(form, QComboBox, _PRESET)
    assert preset.currentText() == "custom"
    names = [preset.itemText(i) for i in range(preset.count())]
    names.remove("custom")
    boxes = form.findChildren(FiniteFloatSpinBox)[:6]
    filled: list[ParamBounds] = []
    for name in names:
        preset.activated.emit(preset.findText(name))
        assert preset.currentText() == name
        saved = ctrl.state.search_settings
        assert saved is not None and saved.bounds not in filled
        bounds = saved.bounds
        filled.append(bounds)
        shown = [box.value() for box in boxes]
        assert shown == [*bounds.EJ, *bounds.EC, *bounds.EL]
        boxes[0].setValue(bounds.EJ[0] + 0.25)
        assert preset.currentText() == "custom"
        boxes[0].setValue(bounds.EJ[0])
        assert preset.currentText() == name
    assert len(filled) > 1


@pytest.mark.parametrize(
    ("transitions_value", "frequency"),
    [
        (TransitionDict({"mirror": [(0, 1)]}), "sample_f"),
        (TransitionDict({"red side": [(0, 1)]}), "r_f"),
        (TransitionDict({"blue side": [(0, 1)]}), "r_f"),
    ],
)
def test_required_frequency_changes_readiness_without_clearing_fit(
    settings: tuple[SearchSettingsForm, Controller],
    transitions_value: TransitionDict,
    frequency: str,
) -> None:
    form, ctrl = settings
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    form.load_fit(FitState(transitions=TransitionDict({"transitions": [(0, 1)]})))
    transitions = form.findChild(TransitionsForm)
    assert transitions is not None
    field = f"fluxdep.fit.{frequency}"
    mark = named(form, QLabel, f"{field}.required")
    observed: list[bool] = []
    form.readiness_changed.connect(lambda: observed.append(form.frequencies_ready))
    assert form.frequencies_ready and mark.isHidden()
    transitions.set_transitions(transitions_value)
    assert observed[-1] is False and not mark.isHidden()
    named(form, QLineEdit, field).setText("6.0")
    assert observed[-1] is True and mark.isHidden()
    assert ctrl.state.fit.params == (5.0, 1.0, 0.5)


@pytest.mark.parametrize("entry", ["typed", "browsed"])
def test_changing_database_preserves_all_exact_bounds(
    settings: tuple[SearchSettingsForm, Controller],
    search_database_hdf5: str,
    entry: Literal["typed", "browsed"],
) -> None:
    form, ctrl = settings
    bounds = ParamBounds(
        EJ=(3.1234567890123, 10.1234567890123),
        EC=(0.2134567890123, 1.234567890123),
        EL=(0.1276543210987, 1.76543210987),
    )
    form.load_fit(
        FitState(
            search_db="old.h5",
            EJb=bounds.EJ,
            ECb=bounds.EC,
            ELb=bounds.EL,
            transitions=TransitionDict({"transitions": [(0, 1)]}),
        )
    )
    if entry == "typed":
        named(form, QLineEdit, _DB).setText(f" {search_database_hdf5} ")
    else:
        named(form, QPushButton, f"{_DB}_browse").click()
        chooser = form.findChild(QFileDialog)
        assert chooser is not None
        chooser.fileSelected.emit(search_database_hdf5)
        chooser.reject()
    assert form.database == search_database_hdf5
    draft = ctrl.state.search_settings
    assert draft is not None and draft.bounds == bounds
    form.submit_inputs()
    assert (ctrl.state.fit.EJb, ctrl.state.fit.ECb, ctrl.state.fit.ELb) == (
        bounds.EJ,
        bounds.EC,
        bounds.EL,
    )


def test_submit_valid_input_clears_fit_but_rejected_input_does_not(
    settings: tuple[SearchSettingsForm, Controller], search_database_hdf5: str
) -> None:
    form, ctrl = settings
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    form.load_fit(FitState(search_db=search_database_hdf5))
    direct = named(form, QLineEdit, "fluxdep.fit.transitions.transitions")
    direct.setText("(0,1,2)")
    with pytest.raises(ValueError, match="transition pair"):
        form.submit_inputs()
    assert ctrl.state.fit.params == (5.0, 1.0, 0.5)
    direct.setText("(0,1)")
    form.submit_inputs()
    assert ctrl.state.fit.params is None and ctrl.search.current is None


@pytest.mark.parametrize(
    ("text", "pairs"),
    [
        (" (0, 1) , (1, 3) ", [(0, 1), (1, 3)]),
        ("0,2", [(0, 2)]),
        ("  ", []),
    ],
)
def test_transition_text_accepts_ordered_pairs_or_blank(
    text: str, pairs: list[tuple[int, int]]
) -> None:
    assert parse_pairs(text) == pairs


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("(0,1,2)", "transition pair must be 'i,j'"),
        ("(a,b)", "transition pair must be integers"),
    ],
)
def test_malformed_transition_text_reports_reason(text: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_pairs(text)


def test_transition_form_replaces_categories_and_leaves_empty_rows_out(qapp) -> None:
    form = TransitionsForm()
    try:
        pairs = [(0, 1), (1, 3)]
        transitions = TransitionDict(
            {"transitions": pairs, "transitions2": [(0, 2)], "mirror": [(1, 2)]}
        )
        form.set_transitions(transitions)
        assert format_pairs(pairs) == "(0,1),(1,3)"
        assert form.get_transitions() == transitions
        form.set_transitions(TransitionDict({"transitions": pairs}))
        assert form.get_transitions() == {"transitions": pairs}
    finally:
        form.deleteLater()


def test_missing_database_explains_why_search_did_not_start(
    qapp, cross_controller: Controller
) -> None:
    ctrl = cross_controller
    ctrl.set_selection(full_regions(ctrl.state))
    panel = AnalyzePanelWidget(ctrl)
    try:
        panel.show_tab("search")
        named(panel, QLineEdit, _DB).clear()
        named(panel, QPushButton, _SEARCH).click()
        assert (
            named(panel, QLabel, "fluxdep.fit.status").text()
            == "Select a search DB first."
        )
        assert ctrl.search.current is None
    finally:
        panel.quiesce()
        panel.dispose()
        panel.deleteLater()


@pytest.mark.parametrize("fail_plot", [False, True], ids=["drawn", "plot-failure"])
def test_analyze_panel_publishes_fit_before_diagnostics(
    qapp,
    cross_controller: Controller,
    search_database_hdf5: str,
    monkeypatch: pytest.MonkeyPatch,
    fail_plot: bool,
) -> None:
    worker = ControlledBackground()
    ctrl = Controller(
        cross_controller.state,
        search_runtime=FluxDepSearchRuntime(
            worker, ProgressService(QtProgressTransport())
        ),
    )
    ctrl.set_selection(full_regions(ctrl.state))
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(2, 15), EC=(0.2, 2), EL=(0.1, 2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    result = perfect_fit_for_capture(ctrl.capture_search())
    trace: list[str] = []
    messages: list[tuple[str, str]] = []
    subscription = ctrl.bus.subscribe(
        FitChangedPayload,
        lambda payload: trace.append("fit") if payload.has_result else None,
    )
    present = QtPlotHost.present

    def inspect_presentation(host, figure):
        trace.append("plot")
        assert ctrl.exportable_fit_params() == result.params
        if fail_plot:
            raise RuntimeError("canvas unavailable")
        return present(host, figure)

    # Present is the external renderer seam; the numeric and GUI publish path stays real.
    monkeypatch.setattr(QtPlotHost, "present", inspect_presentation)
    # The static warning box would block on a nested event loop.
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda parent, title, message: messages.append((title, message)),
    )
    panel = AnalyzePanelWidget(ctrl)
    try:
        panel.show_tab("search")
        named(panel, QPushButton, _SEARCH).click()
        worker.deliver(result)
        assert trace == ["fit", "plot"]
        assert panel.current_tab == "search"
        assert ctrl.exportable_fit_params() == result.params
        if fail_plot:
            assert messages == [
                (
                    "Diagnostic plot failed",
                    "Search result retained; export is available.\ncanvas unavailable",
                )
            ]
        else:
            assert set(panel.figures) == {"diagnostic"}
            assert messages == []
    finally:
        subscription.unsubscribe()
        panel.quiesce()
        panel.dispose()
        panel.deleteLater()
        ctrl.interactive.dispose()
