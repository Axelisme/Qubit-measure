"""UI tests for the post-analysis experiment subtab.

The Post-Analysis page and controls exist only for adapters declaring the
capability. Its operation gate depends on the primary analysis result, and its
figure, writeback draft, and whole-artifact Save controls remain independent
from the primary Analysis pane.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QLabel, QPushButton, QTabWidget, QWidget
from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.gui.app.measure.adapter import (
    AdapterCapabilities,
    AdapterGuide,
    AnalysisMode,
)
from zcu_tools.gui.app.measure.services import AdmissionDecision, TabAction, TabSnapshot
from zcu_tools.gui.app.measure.state import TabInteractionState
from zcu_tools.gui.app.measure.ui.exp_tab_widget import ExpTabWidget
from zcu_tools.gui.control_identity import ControlIdentity
from zcu_tools.gui.event_bus import BaseEventBus as EventBus

from tests.gui._png import png_size, reading_png_size
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._form_fakes import configure_form_lookup
from tests.gui.app.measure.artifacts._snapshots import ready_figures, with_artifacts

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass
class _PostParams:
    """A minimal post-analysis params dataclass for form population."""

    backend: str = "pca"


@dataclass
class _AnalyzeParams:
    """A minimal primary-analyze params dataclass (the primary form refresh needs
    a real dataclass, not a MagicMock)."""

    backend: str = "pca"


@dataclass
class _EmptyPostParams:
    """A post-analysis params type with no operator-editable fields."""


@pytest.fixture
def make_ctrl() -> Iterator[Callable[[], MagicMock]]:
    """Retain every Local authority until this case retires its owned views."""
    owned_authorities: list[ControlIdentity] = []

    def create_ctrl() -> MagicMock:
        ctrl = MagicMock()
        ctrl.get_adapter_guide.return_value = AdapterGuide(
            markdown="# Synthetic guide\n", resource_dir=None
        )
        ctrl.control_identity = ControlIdentity()
        owned_authorities.append(ctrl.control_identity)
        configure_form_lookup(ctrl)
        ctrl.get_left_panel_width.return_value = 500
        return ctrl

    try:
        yield create_ctrl
    finally:
        owned_authorities.clear()


@pytest.fixture
def exp_tab_widget(make_ctrl):
    """Retire only this factory's tabs before releasing their authorities."""
    owned_tabs: list[ExpTabWidget] = []

    def create_tab(
        tab_id: str, ctrl: MagicMock, capabilities: AdapterCapabilities
    ) -> ExpTabWidget:
        tab = ExpTabWidget(tab_id, ctrl, capabilities)
        owned_tabs.append(tab)
        return tab

    try:
        yield create_tab
    finally:
        for tab in owned_tabs:
            tab.close()
            tab.deleteLater()
        owned_tabs.clear()


def _snapshot(
    tab_id: str,
    *,
    is_running: bool = False,
    is_analyzing: bool = False,
    has_active_context: bool = True,
    has_run_result: bool = True,
    has_analyze_result: bool = True,
    has_post_analyze_result: bool = False,
    post_analysis: bool = True,
    post_params: object | None = None,
    post_analysis_figure: Figure | None = None,
    analysis_figure: Figure | None = None,
) -> TabSnapshot:
    from zcu_tools.gui.app.measure.services.ports import (
        AnalysisPaneSnapshot,
        PostAnalysisPaneSnapshot,
        RunPaneSnapshot,
        SavePaneSnapshot,
    )

    analysis_pane = AnalysisPaneSnapshot(
        params=_AnalyzeParams() if has_analyze_result else None,
        result=object() if has_analyze_result else None,
        has_result=has_analyze_result or analysis_figure is not None,
        figures=ready_figures(analysis_figure),
        writeback_items=(),
    )
    post_analysis_pane = PostAnalysisPaneSnapshot(
        params=post_params,
        result=object() if has_post_analyze_result else None,
        has_result=has_post_analyze_result or post_analysis_figure is not None,
        figures=ready_figures(post_analysis_figure),
        writeback_items=(),
    )
    snapshot = TabSnapshot(
        adapter_name="ge",
        tab_id=tab_id,
        interaction=TabInteractionState(
            global_run_active=False,
            is_running=is_running,
            is_analyzing=is_analyzing,
            has_context=True,
            has_active_context=has_active_context,
            has_run_result=has_run_result,
        ),
        cfg_input={},
        capabilities=AdapterCapabilities(
            analysis=AnalysisMode.FIT, post_analysis=post_analysis
        ),
        run=RunPaneSnapshot(
            result=object() if has_run_result else None,
            source_path=None,
        ),
        analysis=analysis_pane,
        post_analysis=post_analysis_pane,
        save=SavePaneSnapshot(),
    )
    return with_artifacts(snapshot)


def test_post_tab_visible_only_for_post_analysis_adapter(
    qapp, make_ctrl, exp_tab_widget
):

    tab_with = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    snap_with = _snapshot("tab-1", post_analysis=True)
    assert snap_with.capabilities is not None
    # Post tab is constructed when post_analysis True
    assert tab_with._left_tabs.count() == 5
    assert tab_with._left_tabs.tabText(2) == "Post-Analysis"
    # Post tab not constructed when capability absent
    tab_without = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=False),
    )
    assert tab_without._left_tabs.count() == 4
    with pytest.raises(RuntimeError, match="does not support post-analysis"):
        tab_without.get_post_container()


def test_post_form_disabled_without_primary_analyze_result(
    qapp, make_ctrl, exp_tab_widget
):
    """No primary analyze result → the post form + Run are disabled and the gate
    hint is shown."""

    ctrl = make_ctrl()
    ctrl.admit.side_effect = lambda _tab_id, action: (
        AdmissionDecision(False, "no_analyze_result", "No primary result")
        if action in (TabAction.POST_ANALYZE, TabAction.WRITEBACK)
        else AdmissionDecision(True, None, "")
    )
    tab = exp_tab_widget(
        "tab-1",
        ctrl,
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.update_interaction_state(_snapshot("tab-1", has_analyze_result=False))

    assert tab.post_analyze_form.isEnabled() is False
    assert tab.post_analyze_btn.isEnabled() is False
    # isHidden reflects the widget's own setVisible state independent of whether
    # an ancestor is shown (the tab is not .show()n here). Gate closed → shown.
    assert tab._post_gate_label.isHidden() is False


@pytest.mark.parametrize(
    ("primary", "post", "enabled"),
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_post_writeback_needs_admission_and_its_own_result(
    qapp, make_ctrl, exp_tab_widget, primary: bool, post: bool, enabled: bool
):
    ctrl = make_ctrl()
    ctrl.admit.side_effect = lambda _tab_id, action: (
        AdmissionDecision(
            False, "no_analyze_result", "No analyze result available for writeback."
        )
        if action is TabAction.WRITEBACK and not primary
        else AdmissionDecision(True, None, "")
    )
    tab = exp_tab_widget(
        "tab-1",
        ctrl,
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.update_interaction_state(
        _snapshot("tab-1", has_analyze_result=primary, has_post_analyze_result=post)
    )
    assert tab.post_writeback_widget.isEnabled() is enabled
    if not primary:
        assert (
            tab.post_writeback_widget.toolTip()
            == "No analyze result available for writeback."
        )


@pytest.mark.parametrize("collection", ["figures_only", "empty"])
@pytest.mark.parametrize(
    ("primary", "post"), [(True, True), (False, True), (True, False)]
)
def test_post_presence_controls_without_numeric_results(
    qapp,
    make_ctrl,
    exp_tab_widget,
    tmp_path: Path,
    collection: str,
    primary: bool,
    post: bool,
):
    """The hint reads Primary presence; writeback also needs Post and admission."""
    from zcu_tools.gui.app.measure.writeback import ParameterWriteback, WritebackValues
    from zcu_tools.plotting.plots import NonPresentingHost, Plots

    ctrl = make_ctrl()
    ctrl.admit.side_effect = lambda _tab_id, action: (
        AdmissionDecision(False, "no_analyze_result", "No primary result")
        if not primary and action in (TabAction.POST_ANALYZE, TabAction.WRITEBACK)
        else AdmissionDecision(True, None, "")
    )
    snapshot = _snapshot(
        "tab-1", has_analyze_result=primary, has_post_analyze_result=post
    )
    assert snapshot.analysis is not None
    assert snapshot.post_analysis is not None

    def published_figures(present: bool) -> Plots | None:
        if not present:
            return None
        figures = Plots(NonPresentingHost())
        if collection == "figures_only":
            figures.subplots(num="fit")
        figures.finish()
        return figures

    snapshot = replace(
        snapshot,
        analysis=replace(
            snapshot.analysis,
            result=None,
            figures=published_figures(primary),
            has_result=primary,
        ),
        post_analysis=replace(
            snapshot.post_analysis,
            result=None,
            figures=published_figures(post),
            has_result=post,
        ),
    )
    tab = exp_tab_widget(
        "tab-1",
        ctrl,
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    item = ParameterWriteback(
        target_name="radius", description="post", proposed_value=1
    )
    item.session_id = "param-1"
    ctrl.tab_control.get_tab_snapshot.return_value = snapshot
    ctrl.writeback_control.get_writeback_values_for_pane.return_value = {
        "param-1": WritebackValues("radius", None, 1, None)
    }
    tab.attach(snapshot, MagicMock())
    tab.update_post_writeback_items([item])
    tab.resize(1200, 950)
    tab.show()
    qapp.processEvents()
    driver = ComponentDriver(tab)
    driver.select_tab("Post-Analysis")
    driver.screenshot(tmp_path / "post-presence.png")

    visible = driver.visible().widgets
    assert any(
        w.text == "Run analyze first to enable post-analysis." for w in visible
    ) is (not primary)
    assert driver.observe("Run Post-Analysis").enabled is primary
    assert driver.observe("Apply Selected").enabled is (primary and post)
    if not primary:
        writeback = next(w for w in visible if w.kind == "WritebackWidget")
        assert writeback.tooltip == "No primary result"


def test_post_form_enabled_with_primary_analyze_result(qapp, make_ctrl, exp_tab_widget):

    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.show()
    qapp.processEvents()
    tab.update_interaction_state(_snapshot("tab-1", has_analyze_result=True))

    assert tab.post_analyze_form.isEnabled() is True
    assert tab.post_analyze_btn.isEnabled() is True
    # Gate open (primary result present) → hint hidden.
    assert tab._post_gate_label.isHidden() is True


def _no_parameters_hint(tab) -> QLabel:
    hint = tab.post_analyze_form.findChild(QLabel, "analysisNoParameters")
    assert hint is not None
    return hint


def test_initial_attach_shows_no_parameters_hint_for_zero_field_post(
    qapp, monkeypatch, make_ctrl, exp_tab_widget
):

    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    monkeypatch.setattr(tab, "_bind_to_controller", MagicMock())

    tab.attach(
        _snapshot(
            "tab-1",
            has_analyze_result=True,
            post_params=_EmptyPostParams(),
        ),
        MagicMock(),
    )

    assert tab._post_analyze_section.isHidden() is False
    assert _no_parameters_hint(tab).isHidden() is False
    assert tab.post_analyze_btn.isEnabled() is True


def test_empty_post_params_show_hint_across_gate_states(
    qapp, make_ctrl, exp_tab_widget
):

    ctrl = make_ctrl()
    ctrl.admit.side_effect = lambda _tab_id, action: (
        AdmissionDecision(False, "no_analyze_result", "No primary result")
        if action in (TabAction.POST_ANALYZE, TabAction.WRITEBACK)
        else AdmissionDecision(True, None, "")
    )
    tab = exp_tab_widget(
        "tab-1",
        ctrl,
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    actions = MagicMock()
    tab.attach(
        _snapshot(
            "tab-1",
            has_analyze_result=False,
            has_post_analyze_result=False,
            post_params=_EmptyPostParams(),
        ),
        actions,
    )
    assert tab._post_analyze_section.isHidden() is False
    assert _no_parameters_hint(tab).isHidden() is False
    assert tab.post_analyze_btn.isHidden() is False
    assert tab.post_analyze_btn.isEnabled() is False
    assert tab._post_gate_label.isHidden() is False
    buttons = [
        button for button in tab.findChildren(QPushButton) if button.text() == "Save"
    ]
    assert len(buttons) == 1
    buttons[0].click()
    actions.save_artifact.assert_called_once_with(
        "tab-1", ArtifactRef("run", "measurement_data")
    )
    actions.save_artifact.reset_mock()

    ctrl.admit.side_effect = None
    ctrl.admit.return_value = AdmissionDecision(True, None, "")
    tab.update_interaction_state(
        _snapshot(
            "tab-1",
            has_analyze_result=True,
            has_post_analyze_result=True,
            post_params=_EmptyPostParams(),
            post_analysis_figure=Figure(),
        )
    )
    assert tab._post_analyze_section.isHidden() is False
    assert _no_parameters_hint(tab).isHidden() is False
    assert tab.post_analyze_btn.isEnabled() is True
    assert tab._post_gate_label.isHidden() is True
    buttons = [
        button for button in tab.findChildren(QPushButton) if button.text() == "Save"
    ]
    assert len(buttons) == 3
    assert all(button.isEnabled() for button in buttons)
    for button in buttons:
        button.click()
    assert [call.args for call in actions.save_artifact.call_args_list] == [
        ("tab-1", ArtifactRef("run", "measurement_data")),
        ("tab-1", ArtifactRef("analysis", "results")),
        ("tab-1", ArtifactRef("post_analysis", "results")),
    ]


def test_post_run_disabled_while_tab_busy(qapp, make_ctrl, exp_tab_widget):
    """A busy tab (analyzing) disables the post Run even with a primary result."""

    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.update_interaction_state(
        _snapshot("tab-1", has_analyze_result=True, is_analyzing=True)
    )

    assert tab.post_analyze_btn.isEnabled() is False


def test_post_run_click_starts_post_analyze(qapp, make_ctrl):
    """Clicking Run Post-Analysis reads the post params and dispatches through the
    controller's start_post_analyze."""
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    ctrl = make_ctrl()
    ctrl.get_bus.return_value = EventBus()
    ctrl.tab_control.get_tab_snapshot.return_value = _snapshot(
        "tab-1", post_params=_PostParams(backend="center")
    )
    window = MainWindow(ctrl, templates=lambda: {})
    try:
        window.add_tab_widget("tab-1", "ge")

        window.post_analyze_tab("tab-1")

        ctrl.run_analyze_control.start_post_analyze.assert_called_once()
        args = ctrl.run_analyze_control.start_post_analyze.call_args.args
        assert args[0] == "tab-1"
        assert args[1] == _PostParams(backend="center")
    finally:
        try:
            window.remove_tab_widget("tab-1")
        finally:
            try:
                window.deleteLater()
            finally:
                qapp.processEvents()


def test_post_content_refresh_populates_form_and_figure(qapp, monkeypatch, make_ctrl):
    """A content event with a post result populates the post form and renders the
    post figure into its independent post pane container."""
    from matplotlib.figure import Figure
    from zcu_tools.gui.app.measure.events.tab import (
        TabContentChangedPayload,
        TabContentFact,
    )
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    ctrl = make_ctrl()
    bus = EventBus()
    ctrl.get_bus.return_value = bus
    post_fig = Figure()
    ctrl.tab_control.get_tab_snapshot.return_value = _snapshot(
        "tab-1",
        has_post_analyze_result=True,
        post_params=_PostParams(backend="pca"),
        post_analysis_figure=post_fig,
    )

    window = MainWindow(ctrl, templates=lambda: {})
    try:
        window.add_tab_widget("tab-1", "ge")
        tab_w = next(
            tab for tab in window.findChildren(ExpTabWidget) if tab.tab_id == "tab-1"
        )

        captured: dict[str, object] = {}
        container = tab_w.get_post_container()
        attach = container.attach_canvas

        def record_attach(canvas: QWidget) -> None:
            captured["container"] = container
            attach(canvas)

        monkeypatch.setattr(container, "attach_canvas", record_attach)

        bus.emit(
            TabContentChangedPayload("tab-1", TabContentFact.POST_ANALYSIS_COMMITTED)
        )

        assert tab_w.has_post_analyze_params() is True
        # The post figure was attached to its independent post container.
        assert captured.get("container") is tab_w.get_post_container()
    finally:
        try:
            window.remove_tab_widget("tab-1")
        finally:
            try:
                window.deleteLater()
            finally:
                qapp.processEvents()


def test_post_figure_refresh_clears_invalidated_presentation(qapp, make_ctrl):
    """A primary commit invalidates the canonical and displayed Post figure."""
    from matplotlib.figure import Figure
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    ctrl = make_ctrl()
    bus = EventBus()
    ctrl.get_bus.return_value = bus
    ctrl.tab_control.get_tab_snapshot.return_value = _snapshot(
        "tab-1",
        has_post_analyze_result=False,
        post_analysis_figure=None,
        analysis_figure=None,
    )

    window = MainWindow(ctrl, templates=lambda: {})
    try:
        window.add_tab_widget("tab-1", "ge")
        tab_w = next(
            tab for tab in window.findChildren(ExpTabWidget) if tab.tab_id == "tab-1"
        )
        stale_figure = Figure()
        tab_w.show_post_analysis_figures(ready_figures(stale_figure))
        assert tab_w.get_current_figure_for_pane("post_analysis") is stale_figure

        window.refresh_tab_post_figure("tab-1")

        assert tab_w.get_current_figure_for_pane("post_analysis") is None
    finally:
        try:
            window.remove_tab_widget("tab-1")
        finally:
            try:
                window.deleteLater()
            finally:
                qapp.processEvents()


def test_pane_containers_are_independent_for_post(qapp, make_ctrl):
    """Each pane has an independent FigureContainer with stable identity."""
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    ctrl = make_ctrl()
    ctrl.get_bus.return_value = EventBus()
    ctrl.tab_control.get_tab_snapshot.return_value = _snapshot("tab-1")
    window = MainWindow(ctrl, templates=lambda: {})
    try:
        window.add_tab_widget("tab-1", "ge")
        tab_w = next(
            tab for tab in window.findChildren(ExpTabWidget) if tab.tab_id == "tab-1"
        )

        run_c = window.make_run_container("tab-1")
        ana_c = window.make_analysis_container("tab-1")
        post_c = window.make_post_analysis_container("tab-1")

        assert run_c is tab_w.get_run_container()
        assert ana_c is tab_w.get_analysis_container()
        assert post_c is tab_w.get_post_container()
        # Containers are distinct and stable.
        assert run_c is not ana_c
        assert ana_c is not post_c
        assert run_c is not post_c
    finally:
        try:
            window.remove_tab_widget("tab-1")
        finally:
            try:
                window.deleteLater()
            finally:
                qapp.processEvents()


def test_take_figure_screenshot_captures_post_figure(qapp, make_ctrl):
    """The tab's pane-qualified screenshot boundary exposes a post figure."""
    from matplotlib.figure import Figure
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    ctrl = make_ctrl()
    ctrl.get_bus.return_value = EventBus()
    post_fig = Figure()
    post_fig.add_subplot(111).plot([0, 1], [0, 1])
    # Present the same canonical collection used by the pane snapshot.
    snapshot = _snapshot(
        "tab-1",
        has_post_analyze_result=True,
        post_analysis_figure=post_fig,
        analysis_figure=Figure(),
    )
    ctrl.tab_control.get_tab_snapshot.return_value = snapshot
    window = MainWindow(ctrl, templates=lambda: {})
    try:
        window.add_tab_widget("tab-1", "ge")
        tab_w = next(
            tab for tab in window.findChildren(ExpTabWidget) if tab.tab_id == "tab-1"
        )
        assert snapshot.post_analysis is not None
        tab_w.show_post_analysis_figures(snapshot.post_analysis.figures)

        png = window.take_figure_screenshot_for_subtab("tab-1", "post_analysis")

        assert png_size(png) == reading_png_size()
    finally:
        try:
            window.remove_tab_widget("tab-1")
        finally:
            try:
                window.deleteLater()
            finally:
                qapp.processEvents()


def test_post_artifact_save_requires_post_result(qapp, make_ctrl, exp_tab_widget):
    """Post Save appears only for a result and submits the whole Figure/JSON artifact."""

    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.show()
    qapp.processEvents()

    actions = MagicMock()
    tab.attach(
        _snapshot("tab-1", has_analyze_result=True, has_post_analyze_result=False),
        actions,
    )
    buttons = [
        button for button in tab.findChildren(QPushButton) if button.text() == "Save"
    ]
    assert len(buttons) == 2
    for button in buttons:
        button.click()
    assert [call.args for call in actions.save_artifact.call_args_list] == [
        ("tab-1", ArtifactRef("run", "measurement_data")),
        ("tab-1", ArtifactRef("analysis", "results")),
    ]
    actions.save_artifact.reset_mock()

    tab.update_interaction_state(
        _snapshot(
            "tab-1",
            has_analyze_result=True,
            has_post_analyze_result=True,
            post_analysis_figure=Figure(),
        )
    )
    buttons = [
        button for button in tab.findChildren(QPushButton) if button.text() == "Save"
    ]
    assert len(buttons) == 3
    assert all(button.isEnabled() for button in buttons)
    labels = [label.text() for label in tab.findChildren(QLabel)]
    assert "Post-analysis results" in labels
    assert sum(text.endswith(".png") for text in labels) == 2
    for button in buttons:
        button.click()
    assert [call.args for call in actions.save_artifact.call_args_list] == [
        ("tab-1", ArtifactRef("run", "measurement_data")),
        ("tab-1", ArtifactRef("analysis", "results")),
        ("tab-1", ArtifactRef("post_analysis", "results")),
    ]


def test_post_artifact_save_disabled_without_active_context(
    qapp, make_ctrl, exp_tab_widget
):

    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    actions = MagicMock()
    tab.attach(
        _snapshot(
            "tab-1",
            has_analyze_result=True,
            has_post_analyze_result=True,
            has_active_context=False,
        ),
        actions,
    )
    buttons = [
        button for button in tab.findChildren(QPushButton) if button.text() == "Save"
    ]
    assert len(buttons) == 3
    assert all(not button.isEnabled() for button in buttons)
    labels = [label.text() for label in tab.findChildren(QLabel)]
    assert "Post-analysis results" in labels
    for button in buttons:
        button.click()
    actions.save_artifact.assert_not_called()


def test_post_and_primary_tabs_show_distinct_content(
    qapp, make_ctrl, exp_tab_widget, tmp_path
):
    tab = exp_tab_widget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.attach(_snapshot("tab-1", post_params=_PostParams()), MagicMock())
    tab.resize(1000, 750)
    tab.show()
    driver = ComponentDriver(tab)
    driver.select_tab("Analysis")
    assert driver.tabs("Analysis").current == "Analysis"
    assert driver.observe("Analyze").visible is True
    driver.screenshot(tmp_path / "primary-tab.png")
    driver.select_tab("Post-Analysis")
    assert driver.tabs("Post-Analysis").current == "Post-Analysis"
    assert driver.observe("Run Post-Analysis").visible is True
    driver.screenshot(tmp_path / "post-tab.png")
    driver.select_tab("Analysis")
    assert driver.observe("Analyze").visible is True
    driver.screenshot(tmp_path / "primary-tab-return.png")


def test_post_analyze_button_matches_analyze_button(qapp, make_ctrl):
    from zcu_tools.gui.app.measure.ui.main_window import ExpTabWidget

    tab = ExpTabWidget(
        "tab-1",
        make_ctrl(),
        AdapterCapabilities(analysis=AnalysisMode.FIT, post_analysis=True),
    )
    tab.attach(
        _snapshot("tab-1", has_analyze_result=True, post_params=_PostParams()),
        MagicMock(),
    )
    tab.resize(1000, 700)
    tab.show()
    try:
        tabs = next(
            t
            for t in tab.findChildren(QTabWidget)
            if any(t.tabText(i) == "Post-Analysis" for i in range(t.count()))
        )
        sizes = {}
        for title, button in (
            ("Analysis", tab.analyze_btn),
            ("Post-Analysis", tab.post_analyze_btn),
        ):
            tabs.setCurrentIndex(
                next(i for i in range(tabs.count()) if tabs.tabText(i) == title)
            )
            qapp.processEvents()
            parent = button.parentWidget()
            assert parent is not None
            sizes[title] = (button.height(), parent.width() - button.width())
        # Same height, and both span their column with the same side margins.
        assert sizes["Post-Analysis"] == sizes["Analysis"]
    finally:
        tab.close()
        tab.deleteLater()
        qapp.processEvents()
