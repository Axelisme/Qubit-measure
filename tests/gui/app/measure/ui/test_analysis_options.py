"""What the user sees when an experiment cannot prepare its analysis options."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from zcu_tools.gui.app.measure.adapter import Analysis, PostAnalysis
from zcu_tools.gui.app.measure.services.guard import GuardError
from zcu_tools.plotting.plots import Plots

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import PaneParams, PaneSummary
from tests.gui.app.measure._offline_app import draw, experiment, offline_app, press

NO_OPTIONS = "This analysis has no parameters."


@dataclass
class _Lab:
    """An experiment whose option callbacks fail on request and log each start."""

    failing: set[str] = field(default_factory=set)
    started: list[tuple[str, float]] = field(default_factory=list)

    def options(self, stage: str) -> PaneParams:
        if stage in self.failing:
            raise ValueError(f"{stage} trace is empty")
        return PaneParams(gain=float(len(self.started)))

    def analyze(self, stage: str, params: PaneParams, plots: Plots) -> PaneSummary:
        self.started.append((stage, params.gain))
        draw(plots, f"{stage} {len(self.started)}")
        return PaneSummary()

    def adapter(self) -> Any:
        return experiment(
            analysis=Analysis(
                fn=lambda req, *, plots: self.analyze("fit", req.analyze_params, plots),
                options=lambda source, env: self.options("fit"),
                writeback=None,
            ),
            post_analysis=PostAnalysis(
                fn=lambda req, *, plots: self.analyze(
                    "post", req.post_analyze_params, plots
                ),
                options=lambda source, result, env: self.options("post"),
                writeback=None,
            ),
        )


def _enabled(flow: ComponentDriver, button: str) -> bool:
    return flow.observe(button).enabled


def _shows(flow: ComponentDriver, text: str) -> bool:
    return any(text in widget.text for widget in flow.visible().widgets)


def test_failed_options_block_analyze_with_their_reason_until_the_next_run(
    qapp, tmp_path
) -> None:
    lab = _Lab(failing={"fit"})
    with offline_app(qapp, tmp_path, lab.adapter()) as (app, flow, tab_id):
        # The reason must still fit when the blank form was already laid out.
        flow.select_tab("Analysis")
        flow.select_tab("Run")
        press(flow, "Run")
        flow.dialog("Analysis preparation failed").click("OK")
        flow.select_tab("Analysis")
        assert not _enabled(flow, "Analyze")
        assert flow.observe("fit trace is empty").caption_fits
        assert not _shows(flow, NO_OPTIONS)
        with pytest.raises(GuardError, match="fit trace is empty") as refused:
            app.controller.run_analyze_control.analyze(tab_id, PaneParams())
        assert refused.value.reason_code == "analysis_options_failed"
        assert lab.started == []

        lab.failing.clear()
        flow.select_tab("Run")
        press(flow, "Run")
        flow.select_tab("Analysis")
        press(flow, "Analyze")
        assert lab.started == [("fit", 0.0)]


def test_failed_post_options_keep_the_new_primary_and_drop_the_old_options(
    qapp, tmp_path
) -> None:
    lab = _Lab()
    with offline_app(qapp, tmp_path, lab.adapter()) as (_, flow, _):
        press(flow, "Run")
        flow.select_tab("Post-Analysis")
        assert _shows(flow, "Run analyze first to enable post-analysis.")
        assert not _shows(flow, NO_OPTIONS)
        flow.select_tab("Analysis")
        press(flow, "Analyze")

        lab.failing.add("post")
        press(flow, "Analyze")
        flow.dialog("Analysis preparation failed").click("OK")
        assert flow.legends().texts == ("fit 2",)
        flow.select_tab("Post-Analysis")
        assert _shows(flow, "post trace is empty")
        assert not _shows(flow, "gain:")
        assert not _enabled(flow, "Run Post-Analysis")

        lab.failing.clear()
        flow.select_tab("Analysis")
        press(flow, "Analyze")
        flow.select_tab("Post-Analysis")
        press(flow, "Run Post-Analysis")
        assert lab.started[-1] == ("post", 3.0)
