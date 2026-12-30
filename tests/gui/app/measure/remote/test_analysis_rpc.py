"""Starting Primary and Post analysis by RPC, and reading what each start produced.

Runs, analyses and drafts are real; only the board and the window are not.
"""

from __future__ import annotations

import json
from base64 import b64decode
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image
from pydantic import Field
from pydantic.dataclasses import dataclass as validated_dataclass
from qtpy.QtWidgets import QApplication, QWidget
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.gui.app.measure.adapter import (
    Analysis,
    ParameterWriteback,
    PostAnalysis,
)
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.services.results_comparison import build_comparison
from zcu_tools.gui.app.measure.services.results_index import scan_results
from zcu_tools.gui.app.measure.ui.results_details import ResultsDetailsTree
from zcu_tools.gui.session.context_types import EntryRequest
from zcu_tools.plotting.plots import Plots

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import (
    NativeSaveSession,
    native_save_session,
)
from tests.gui.app.measure._offline_app import experiment
from tests.program._profiles import load_soccfg

from ._form_rpc import FormRpc, ImmediateScheduler
from ._helpers import make_view

STAGES = ("analysis", "post_analysis")
START = {"analysis": "tab.analyze", "post_analysis": "tab.post_analyze"}
READ = {
    "analysis": "tab.get_analyze_result",
    "post_analysis": "tab.get_post_analyze_result",
}
COLOURS = {"red": (255, 0, 0), "blue": (0, 0, 255)}


@validated_dataclass(frozen=True)
class _Options:
    threshold: Annotated[float, FieldMeta(label="Threshold"), Field(ge=0)] = 0.5
    window: float | None = 2.0


@dataclass(frozen=True)
class _Fit:
    threshold: float
    errors: Any
    center: complex


@dataclass
class _Gui:
    """A tab reached only by RPC. drawn and numbers say what an analysis returns."""

    with_options: bool = True
    drawn: tuple[str, ...] = ("fit", "residual")
    numbers: bool = True
    option_error: str | None = None
    view: MagicMock = field(default_factory=make_view)
    session: NativeSaveSession = field(init=False)
    controller: Controller = field(init=False)
    client: FormRpc = field(init=False)

    def adapter(self) -> Any:
        options: Any = (lambda *source: self._options()) if self.with_options else None

        def propose(req: Any) -> list[ParameterWriteback]:
            return [ParameterWriteback("calibration.fit", "Fit", 1.0)]

        return experiment(
            analysis=Analysis(
                fn=lambda req, *, plots: self._analyze(
                    plots, req.analyze_params, "red", "blue"
                ),
                options=options,
                writeback=propose,
            ),
            post_analysis=PostAnalysis(
                fn=lambda req, *, plots: self._analyze(
                    plots, req.post_analyze_params, "blue", "red"
                ),
                options=options,
                writeback=propose,
            ),
        )

    def _options(self) -> _Options:
        if self.option_error is not None:
            raise ValueError(self.option_error)
        return _Options()

    def _analyze(self, plots: Plots, params: Any, *colours: str) -> _Fit | None:
        for name, colour in zip(self.drawn, colours, strict=False):
            plots.adopt(name, Figure(facecolor=colour))
        if not self.numbers:
            return None
        return _Fit(params.threshold, np.array([0.0, np.inf]), 1 + 2j)

    def error(self, method: str, **params: object) -> dict[str, Any]:
        reply = self.client.call(method, {"tab_id": "tab", **params})
        assert not reply["ok"], reply
        return reply["error"]

    def call(self, method: str, **params: object) -> dict[str, Any]:
        reply = self.client.call(method, {"tab_id": "tab", **params})
        assert reply["ok"], reply
        return reply["result"]

    def finish(self, method: str, **params: object) -> int:
        """Start the operation, wait until it succeeds and return its number."""
        token = self.call(method, **params)["operation_id"]
        control = self.controller.operation_control
        qt_until(lambda: control.operation_outcome(token) is not None, label=method)
        outcome = control.operation_outcome(token)
        assert outcome is not None and outcome.status == "finished", outcome
        return token

    def ready(self, stage: str) -> None:
        """Take a Run, and a Primary when the stage needs one."""
        self.finish("tab.run_start")
        if stage == "post_analysis":
            self.finish("tab.analyze")


@pytest.fixture
def open_gui(qapp: QApplication, tmp_path: Path) -> Iterator[Callable[..., _Gui]]:
    with ExitStack() as stack:

        def create(**settings: Any) -> _Gui:
            gui = _Gui(**settings)
            adapter = gui.adapter()
            gui.session = stack.enter_context(
                native_save_session(tmp_path, qapp, adapter=adapter)
            )
            registry = Registry()
            registry.register("saving", adapter)
            gui.controller = Controller(
                gui.session.state,
                registry,
                None,
                gui.session.bus,
                project_root=str(tmp_path),
            )
            stack.callback(gui.controller.close)
            gui.controller.entry_control.open_entry(EntryRequest("original"))
            gui.controller.entry_control.use_point("p")
            gui.controller.session_services.soc_connection.install_soc(
                MagicMock(), load_soccfg()
            )
            remote = RemoteControlAdapter(
                gui.controller,
                ControlOptions(port=0),
                ImmediateScheduler(),
                render_view=gui.view,
            )
            gui.client = FormRpc(remote)
            stack.callback(
                remote.on_client_close, gui.client.link, on_owner_thread=True
            )
            return gui

        yield create


def _saved_document(gui: _Gui, stage: str) -> dict[str, Any]:
    report = gui.session.save_artifacts("data", stage)
    assert all(item.status == "saved" for item in report.outputs), report.outputs
    [path] = [item.path for item in report.outputs if item.path.suffix == ".json"]
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("stage", STAGES)
def test_a_result_is_read_by_the_operation_that_made_it(open_gui, stage: str) -> None:
    gui = open_gui()
    assert gui.call(READ[stage]) == {"summary": None, "invalid": []}
    gui.ready(stage)
    first = gui.finish(START[stage], updates={"threshold": 0.3})
    # The operator edits the form for the next analysis.
    state = gui.session.state
    state.update_tab_analyze_param_instance("tab", _Options(0.9))
    state.update_tab_post_analyze_param_instance("tab", _Options(0.9))

    fit = {
        "summary": {
            "threshold": 0.3,
            "errors": [0.0, None],
            "center": {"real": 1.0, "imag": 2.0},
        },
        "invalid": [{"path": "summary.errors[1]", "reason": "non_finite"}],
    }
    assert gui.call(READ[stage]) == fit
    bound = gui.call(READ[stage], operation_id=first)
    assert {key: bound[key] for key in fit} == fit
    assert bound["params"] == {"threshold": 0.3, "window": 2.0}
    run = state.get_tab("tab").run
    assert bound["presentation"] == {
        "run_id": run.result.metadata["run_id"],
        "stage": "primary" if stage == "analysis" else "post",
        "figure_names": ["fit", "residual"],
        "figures_replaced": False,
    }
    held = bound["operation_state"][f"{stage}_state"]
    assert held["available"] and held["has_figure"]
    preview = {"subtab_id": stage, "operation_id": first}
    assert gui.call("tab.writeback_preview", **preview)["has_draft"]

    second = gui.finish(START[stage])
    again = gui.call(READ[stage], operation_id=second)
    assert again["presentation"]["figures_replaced"]
    for method, params in (
        (READ[stage], {"operation_id": first}),
        ("tab.get_figure", {**preview, "name": "fit"}),
        ("tab.writeback_preview", preview),
    ):
        assert gui.error(method, **params)["reason"] == "result_superseded"

    gui.ready(stage)
    fresh = gui.call(READ[stage], operation_id=gui.finish(START[stage]))
    assert not fresh["presentation"]["figures_replaced"]


@pytest.mark.parametrize("stage", STAGES)
def test_a_named_figure_is_read_without_touching_the_window(
    open_gui, stage: str, tmp_path: Path
) -> None:
    gui = open_gui()
    gui.ready(stage)
    wanted = {"subtab_id": stage, "operation_id": gui.finish(START[stage])}
    gui.view.reset_mock()
    order = ("red", "blue") if stage == "analysis" else ("blue", "red")
    for name, colour in zip(("fit", "residual"), order, strict=True):
        reply = gui.call("tab.get_figure", **wanted, name=name)
        png = b64decode(reply["png_b64"])
        assert reply["bytes"] == len(png)
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            assert image.convert("RGB").getpixel((0, 0)) == COLOURS[colour]
    missing = gui.error("tab.get_figure", **wanted, name="missing")
    assert "has no figure named 'missing'" in missing["message"]
    out = tmp_path / "figure.png"
    for change in (
        {"name": "fit", "out_path": str(out)},
        {"name": "fit", "operation_id": None},
        {"subtab_id": "run"},
    ):
        refused = gui.error("tab.get_figure", **{**wanted, **change})
        assert refused["code"] == "invalid_params"
    assert not out.exists()
    assert gui.view.mock_calls == []


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("drawn", [("fit",), ()], ids=["figure", "nothing"])
def test_a_result_without_numbers_has_an_empty_summary(
    open_gui, stage: str, drawn: tuple[str, ...]
) -> None:
    gui = open_gui(with_options=False, numbers=False, drawn=drawn)
    gui.ready(stage)
    started = gui.call(START[stage])
    assert started["params"] is None
    qt_until(lambda: not gui.session.state.is_tab_busy("tab"), label="finished")
    reply = gui.call(READ[stage], operation_id=started["operation_id"])
    assert (reply["summary"], reply["params"]) == ({}, None)
    held = reply["operation_state"][f"{stage}_state"]
    assert held["available"]
    assert held["has_figure"] is bool(drawn)
    assert held["figure_names"] == list(drawn)
    saved = _saved_document(gui, stage)
    assert (saved["parameters"], saved["summary"]) == ({}, {})


@pytest.mark.parametrize("stage", STAGES)
def test_a_start_reports_its_inputs_and_what_it_will_replace(
    open_gui, stage: str
) -> None:
    gui = open_gui()
    gui.ready(stage)
    first = gui.call(START[stage], updates={"threshold": 0.3, "window": None})
    assert first["params"] == {"threshold": 0.3, "window": None}
    qt_until(lambda: not gui.session.state.is_tab_busy("tab"), label="finished")
    assert first["invalidated_on_success"] == []
    if stage == "analysis":
        gui.finish("tab.post_analyze")
        replaced = ["analysis.writeback", "post.result", "post.writeback"]
    else:
        assert first["result_read_timeout_seconds"] == 60
        assert first["recovery"]["stage"] == "post"
        again = gui.call(first["recovery"]["rpc"], **first["recovery"]["params"])
        assert again["summary"]["threshold"] == 0.3
        replaced = ["post.writeback"]
    assert gui.call(START[stage])["invalidated_on_success"] == replaced


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"unknown": 1}, "Unknown analyze params: unknown"),
        ({"threshold": "0.5"}, "expects float"),
        ({"threshold": -1.0}, "greater than or equal to 0"),
    ],
)
def test_bad_inputs_are_explained_and_start_nothing(
    open_gui, stage: str, updates: dict[str, object], reason: str
) -> None:
    gui = open_gui()
    gui.ready(stage)
    before = gui.call("tab.snapshot")
    gui.view.reset_mock()
    refused = gui.error(START[stage], updates=updates)
    assert refused["code"] == "invalid_params"
    assert reason in refused["message"]
    names = [item["name"] for item in refused["data"]["definitions"]]
    assert names == ["threshold", "window"]
    # MCP forwards only the message.
    assert all(name in refused["message"] for name in names)
    assert gui.call("tab.snapshot") == before
    gui.view.select_tab_pane.assert_not_called()


@pytest.mark.parametrize("stage", STAGES)
def test_a_start_for_a_replaced_source_changes_nothing(open_gui, stage: str) -> None:
    gui = open_gui()
    sources = {"run_operation_id": gui.finish("tab.run_start")}
    if stage == "post_analysis":
        assert gui.error(START[stage])["reason"] == "no_analyze_result"
        sources["operation_id"] = gui.finish("tab.analyze")
    before = gui.call("tab.snapshot")
    gui.view.reset_mock()
    for name, token in sources.items():
        refused = gui.error(START[stage], **{**sources, name: token + 1000})
        assert refused["reason"] == "result_superseded"
    assert gui.call("tab.snapshot") == before
    gui.view.select_tab_pane.assert_not_called()
    gui.finish(START[stage], **sources)
    gui.view.select_tab_pane.assert_called_once_with("tab", stage)


def test_failed_options_refuse_the_start_with_their_reason(open_gui) -> None:
    gui = open_gui(option_error="trace is empty")
    gui.finish("tab.run_start")
    refused = gui.error("tab.analyze")
    assert refused["reason"] == "analysis_options_failed"
    assert "trace is empty" in refused["message"]


@pytest.mark.parametrize("stage", STAGES)
def test_a_saved_summary_reads_the_same_everywhere(
    open_gui, stage: str, tmp_path: Path
) -> None:
    gui = open_gui()
    gui.ready(stage)
    token = gui.finish(START[stage])
    summary = gui.call(READ[stage], operation_id=token)["summary"]
    document = _saved_document(gui, stage)
    assert document["pane"] == stage
    assert document["summary"] == summary
    assert document["parameters"] == {"threshold": 0.5, "window": 2.0}

    index = scan_results(tmp_path)
    [run] = [run for run in index.runs if run.analysis_paths]
    table = build_comparison(index, (run.key,))
    cells = dict(zip(table.columns, table.rows[0].cells, strict=True))
    shown = {key: cells[key] for key in ("threshold", "errors", "center.imag")}
    assert shown == {"threshold": "0.5", "errors": "[0.0, null]", "center.imag": "2.0"}

    window = QWidget()
    details = ResultsDetailsTree(window)
    details.present_analysis(index, run)
    details.resize(500, 600)
    window.show()
    rows = {row.columns for row in ComponentDriver(window).visible().tree_rows}
    window.close()
    assert {("[0]", "0.0"), ("[1]", "—"), ("imag", "2.0")} <= rows
