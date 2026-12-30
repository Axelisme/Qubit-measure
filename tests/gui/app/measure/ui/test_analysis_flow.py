"""Analyze and Post-Analysis as the user runs them in the launched window."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from threading import Event
from typing import Annotated, Any

import pytest
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.gui.app.measure.adapter import (
    Analysis,
    ParameterWriteback,
    PostAnalysis,
)
from zcu_tools.plotting.plots import Plots

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._app_launch import LaunchedMeasureApp
from tests.gui.app.measure._native_save_support import PaneSummary
from tests.gui.app.measure._offline_app import (
    EXPERIMENT,
    draw,
    experiment,
    offline_app,
    press,
    wait_enabled,
)

NO_OPTIONS = "This analysis has no parameters."
ACTIONS = {"Analysis": "Analyze", "Post-Analysis": "Run Post-Analysis"}


@dataclass
class _Options:
    gain: Annotated[float | None, FieldMeta(label="Gain")] = None


@dataclass
class _Lab:
    """An experiment whose callbacks log each start, and fail or wait on request.

    failing names a stage, or its options; held names a stage or the Run, which
    then waits for the gate.
    """

    failing: set[str] = field(default_factory=set)
    figures_only: bool = False
    started: list[tuple[str, float | None]] = field(default_factory=list)
    held: set[str] = field(default_factory=set)
    gate: Event = field(default_factory=Event)

    def wait(self, stage: str) -> None:
        if stage in self.held and not self.gate.wait(timeout=10):
            raise RuntimeError("The test did not open the gate")

    def options(self, stage: str) -> _Options:
        if f"{stage} options" in self.failing:
            raise ValueError(f"{stage} trace is empty")
        return _Options(float(len(self.started)))

    def analyze(
        self, stage: str, gain: float | None, plots: Plots
    ) -> PaneSummary | None:
        self.started.append((stage, gain))
        self.wait(stage)
        draw(plots, f"{stage} {len(self.started)}")
        if stage in self.failing:
            raise ValueError(f"{stage} did not converge")
        return None if self.figures_only else PaneSummary()

    def propose(self, stage: str) -> list[ParameterWriteback]:
        value = float(len(self.started))
        return [ParameterWriteback(f"calibration.{stage}", stage, value)]

    def adapter(self) -> Any:
        return experiment(
            run_figures=lambda plots: self.wait("run"),
            analysis=Analysis(
                fn=lambda req, *, plots: self.analyze(
                    "fit", req.analyze_params.gain, plots
                ),
                options=lambda source, env: self.options("fit"),
                writeback=lambda req: self.propose("fit"),
            ),
            post_analysis=PostAnalysis(
                fn=lambda req, *, plots: self.analyze(
                    "post", req.post_analyze_params.gain, plots
                ),
                options=lambda source, result, env: self.options("post"),
                writeback=lambda req: self.propose("post"),
            ),
        )


Opened = tuple[LaunchedMeasureApp, ComponentDriver, str]


@pytest.fixture
def lab() -> Iterator[_Lab]:
    value = _Lab()
    yield value
    value.gate.set()


@pytest.fixture
def launch(qapp, tmp_path, lab: _Lab) -> Callable[[], AbstractContextManager[Opened]]:
    return lambda: offline_app(qapp, tmp_path, lab.adapter())


def _enabled(flow: ComponentDriver, button: str) -> bool:
    return flow.observe(button).enabled


def _shows(flow: ComponentDriver, text: str) -> bool:
    return any(text in widget.text for widget in flow.visible().widgets)


def _proposals(flow: ComponentDriver) -> list[str]:
    widgets = flow.visible().widgets
    return [w.text for w in widgets if w.object_name == "writebackProposed"]


def _empty_previews(flow: ComponentDriver) -> list[str]:
    """Return the stages whose Data card has no figure; this Run never draws one."""
    prefix = "previewEmpty_"
    names = [widget.object_name for widget in flow.visible().widgets]
    return [name.removeprefix(prefix) for name in names if name.startswith(prefix)]


def _analyze(flow: ComponentDriver, page: str) -> None:
    flow.select_tab(page)
    press(flow, ACTIONS[page])


def test_each_stage_publishes_its_figure_and_proposals_without_moving_the_user(
    launch, lab: _Lab
) -> None:
    lab.figures_only = True
    with launch() as (_, flow, _):
        press(flow, "Run")
        flow.select_tab("Post-Analysis")
        assert _shows(flow, "Run analyze first to enable post-analysis.")
        assert not _shows(flow, NO_OPTIONS)
        assert not _enabled(flow, "Run Post-Analysis")

        # A figure without numbers is still a Primary result.
        _analyze(flow, "Analysis")
        assert flow.legends().texts == ("fit 1",)
        assert _proposals(flow) == []
        lab.figures_only = False
        _analyze(flow, "Post-Analysis")
        assert flow.legends().texts == ("post 2",)
        assert _proposals(flow) == ["2.0"]

        lab.held = {"fit", "post"}
        for page, legend, value in (
            ("Analysis", "fit 3", "3.0"),
            ("Post-Analysis", "post 4", "4.0"),
        ):
            flow.select_tab(page)
            lab.gate.clear()
            flow.click(ACTIONS[page])
            flow.select_tab("Data")
            assert not _enabled(flow, "Load Data")
            lab.gate.set()
            # The button is on Data, so this also needs the user to still be there.
            wait_enabled(flow, "Load Data")
            flow.select_tab(page)
            assert flow.legends().texts == (legend,)
            assert _proposals(flow) == [value]


def test_a_figure_leaves_the_window_when_its_source_is_replaced(
    launch, tmp_path
) -> None:
    with launch() as (app, flow, tab_id):
        press(flow, "Run")
        _analyze(flow, "Analysis")
        _analyze(flow, "Post-Analysis")
        _analyze(flow, "Analysis")
        flow.select_tab("Post-Analysis")
        assert flow.legends().texts == ()
        flow.select_tab("Data")
        assert _empty_previews(flow) == ["run", "post"]
        _analyze(flow, "Post-Analysis")

        flow.select_tab("Data")
        assert _empty_previews(flow) == ["run"]
        flow.click("Save All")
        [saved] = tmp_path.rglob("*.h5")
        params = {"tab_id": tab_id, "data_path": str(saved)}
        app.invoke("connect", {"port": app.remote.port, "mode": "owner"})
        app.invoke("rpc_call", {"method": "tab.load_data", "params": params})
        assert _empty_previews(flow) == ["run", "analysis", "post"]
        for page in ACTIONS:
            flow.select_tab(page)
            assert flow.legends().texts == ()


def test_a_failure_says_why_and_puts_the_earlier_figure_back(launch, lab: _Lab) -> None:
    with launch() as (_, flow, _):
        press(flow, "Run")
        for page, stage, title in (
            ("Analysis", "fit", "Analyze failed"),
            ("Post-Analysis", "post", "Post-analysis failed"),
        ):
            _analyze(flow, page)
            shown = flow.legends().texts, _proposals(flow)
            lab.failing = {stage}
            press(flow, ACTIONS[page])
            message = flow.dialog(title)
            assert _shows(message, f"{stage} did not converge")
            message.click("OK")
            assert (flow.legends().texts, _proposals(flow)) == shown
            lab.failing.clear()


def test_another_tabs_run_does_not_block_analysis(launch, lab: _Lab) -> None:
    with launch() as (app, flow, first):
        press(flow, "Run")
        other = app.controller.tab_control.new_tab(EXPERIMENT)
        app.window.select_tab_pane(other, "run")
        lab.held = {"run"}
        flow.click("Run")
        qt_until(lambda: flow.observe("Stop").visible, label="second Run active")
        app.window.select_tab_pane(first, "analysis")
        press(flow, "Analyze")
        assert flow.legends().texts == ("fit 1",)
        app.window.select_tab_pane(other, "run")
        assert flow.observe("Stop").enabled
        lab.gate.set()
        wait_enabled(flow, "Run")


def test_an_agent_brings_the_window_to_the_page_it_works_on(launch) -> None:
    with launch() as (app, flow, tab_id):
        press(flow, "Run")
        app.invoke("connect", {"port": app.remote.port, "mode": "owner"})
        for method, page in (
            ("tab.analyze", "Analysis"),
            ("tab.post_analyze", "Post-Analysis"),
        ):
            flow.select_tab("Run")
            app.invoke("rpc_call", {"method": method, "params": {"tab_id": tab_id}})
            assert flow.observe(ACTIONS[page]).visible
            # The buttons stay locked while an agent owns the window.
            qt_until(lambda: app.controller.active_operation_count() == 0, label=page)


def test_a_bad_option_blocks_only_the_button_of_its_own_stage(
    launch, lab: _Lab
) -> None:
    with launch() as (_, flow, _):
        press(flow, "Run")
        for page in ACTIONS:
            _analyze(flow, page)
        for page, other in (
            ("Analysis", "Post-Analysis"),
            ("Post-Analysis", "Analysis"),
        ):
            flow.select_tab(page)
            flow.enter_text("Gain:", "-")
            assert not _enabled(flow, ACTIONS[page])
            assert _shows(flow, "Gain: Enter a valid float number.")
            flow.select_tab(other)
            assert _enabled(flow, ACTIONS[other])
            flow.select_tab(page)
            flow.enter_text("Gain:", "7.5")
            press(flow, ACTIONS[page])
            assert lab.started[-1][1] == 7.5
            _analyze(flow, "Post-Analysis")


def test_unchecking_a_post_proposal_leaves_the_primary_one(launch, lab: _Lab) -> None:
    with launch() as (app, flow, tab_id):
        press(flow, "Run")
        for page in ACTIONS:
            _analyze(flow, page)
        flow.click("calibration.post*")
        tab = app.controller.tab_control.get_tab_snapshot(tab_id)
        assert [item.selected for item in tab.analysis.writeback_items] == [True]
        assert [item.selected for item in tab.post_analysis.writeback_items] == [False]


def test_failed_options_block_analyze_with_their_reason_until_the_next_run(
    launch, lab: _Lab
) -> None:
    lab.failing = {"fit options"}
    with launch() as (_, flow, _):
        # The reason must still fit when the blank form was already laid out.
        flow.select_tab("Analysis")
        flow.select_tab("Run")
        press(flow, "Run")
        flow.dialog("Analysis preparation failed").click("OK")
        flow.select_tab("Analysis")
        assert not _enabled(flow, "Analyze")
        assert flow.observe("fit trace is empty").caption_fits
        assert not _shows(flow, NO_OPTIONS)

        lab.failing.clear()
        flow.select_tab("Run")
        press(flow, "Run")
        _analyze(flow, "Analysis")
        assert lab.started == [("fit", 0.0)]


def test_failed_post_options_keep_the_new_primary_and_drop_the_old_options(
    launch, lab: _Lab
) -> None:
    with launch() as (_, flow, _):
        press(flow, "Run")
        _analyze(flow, "Analysis")
        lab.failing = {"post options"}
        press(flow, "Analyze")
        flow.dialog("Analysis preparation failed").click("OK")
        assert flow.legends().texts == ("fit 2",)
        assert _proposals(flow) == ["2.0"]
        flow.select_tab("Post-Analysis")
        assert _shows(flow, "post trace is empty")
        assert not _shows(flow, "Gain:")
        assert not _enabled(flow, "Run Post-Analysis")

        lab.failing.clear()
        _analyze(flow, "Analysis")
        flow.select_tab("Post-Analysis")
        assert _shows(flow, "Gain:")
        press(flow, "Run Post-Analysis")
        assert lab.started[-1] == ("post", 3.0)
