"""Real MCP/socket analysis uses GUI parameters and pane-owned writeback."""

import json
from base64 import b64decode
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO

import pytest
from matplotlib.figure import Figure
from PIL import Image
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, PostAnalysis
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui.app.measure._load_support import historical_metadata
from tests.gui.app.measure._synthetic import SampleAdapter

from ._helpers import (
    Fixture,
    await_operation,
    call,
    mcp_client,
    observe_run_inputs,
    open_client,
)


@dataclass
class ScalarParams:
    threshold: float


@dataclass
class ScalarResult:
    value: float


def _install_result(
    fx,
    tab: str,
    stage: str,
    value: float,
    operation: int,
    *,
    summary: dict[str, object] | None = None,
) -> None:
    result = ScalarResult(value) if summary is None else summary
    plots = Plots(NonPresentingHost())
    plots.adopt("fit", Figure())
    plots.finish()
    if stage == "analysis":
        commit_analysis(
            fx.state,
            tab,
            AnalysisPaneState(
                result=result,
                plots=plots,
                params=fx.state.get_tab(tab).analysis.params,
                source_operation_id=operation,
            ),
        )
    else:
        adapter = fx.state.get_tab(tab).adapter
        fx.state.get_tab(tab).adapter = Adapter(
            spec=adapter.spec,
            make_form=adapter.make_form,
            run=adapter.run,
            guide=None,
            analysis=adapter.analysis,
            post_analysis=PostAnalysis(fn=lambda req, *, plots: req.analyze_result),
        )
        if fx.state.get_tab(tab).analysis.result is None:
            _install_result(fx, tab, "analysis", 1.0, 100)
        commit_post_analysis(
            fx.state,
            tab,
            PostAnalysisPaneState(
                result=result,
                plots=plots,
                params=fx.state.get_tab(tab).post_analysis.params,
                source_operation_id=operation,
            ),
        )


def _result_method(stage: str) -> str:
    return (
        "tab.get_analyze_result"
        if stage == "analysis"
        else "tab.get_post_analyze_result"
    )


@pytest.fixture()
def fx(tmp_path, qapp):
    fixture = Fixture(active_label="ctx001", project_root=str(tmp_path / "project"))
    fixture.start()
    yield fixture
    fixture.stop()


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_writeback_preview_accepts_matching_analysis_operation(fx, stage):
    tab = fx.ctrl.tab_control.new_tab("fake")
    commit_run(fx.state, tab, RunPaneState(result=RunRecord(None, object())))
    _install_result(fx, tab, stage, 3.0, 101)
    with open_client(fx.service.port) as sock:
        result = call(
            sock,
            "tab.writeback_preview",
            {
                "tab_id": tab,
                "subtab_id": stage,
                "operation_id": 101,
            },
        )
        assert result["ok"] is True, result
        assert result["result"]["has_draft"] is False


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


@pytest.fixture
def connected_mcp(fx, tmp_path, request):
    _, invoke = mcp_client(fx.service.port, tmp_path, request=request)
    invoke("connect", {"port": fx.service.port})
    return invoke


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_unestimable_error_is_null_with_reason_through_public_rpc(
    fx, connected_mcp, stage
):
    tab = fx.ctrl.tab_control.new_tab("fake")
    _install_result(
        fx,
        tab,
        stage,
        10.0,
        101,
        summary={
            "lifetime": 10.0,
            "lifetime_error": float("inf"),
            "warnings": ["error could not be estimated"],
        },
    )
    reply = connected_mcp(
        "rpc_call",
        {
            "method": _result_method(stage),
            "params": {"tab_id": tab, "operation_id": 101},
        },
    )
    parsed = json.loads(json.dumps(reply), parse_constant=_reject_json_constant)
    assert parsed["summary"] == {
        "lifetime": 10.0,
        "lifetime_error": None,
        "warnings": ["error could not be estimated"],
    }
    assert parsed["invalid"] == [
        {"path": "summary.lifetime_error", "reason": "non_finite"}
    ]
    assert parsed["operation_state"][f"{stage}_state"]["available"] is True


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
@pytest.mark.parametrize("operation_id", [None, 101])
def test_nested_nonfinite_analysis_values_have_precise_paths(
    fx, connected_mcp, stage, operation_id
):
    tab = fx.ctrl.tab_control.new_tab("fake")
    _install_result(
        fx,
        tab,
        stage,
        10.0,
        101,
        summary={
            "fit": {
                "value": float("nan"),
                "errors": [float("inf"), -float("inf"), None, 0.0, 2.0],
            },
            "warnings": ["fit is nonfinite"],
            "error": "fit unavailable",
        },
    )
    params = {"tab_id": tab}
    if operation_id is not None:
        params["operation_id"] = operation_id
    reply = connected_mcp(
        "rpc_call", {"method": _result_method(stage), "params": params}
    )
    parsed = json.loads(json.dumps(reply), parse_constant=_reject_json_constant)
    assert parsed["summary"] == {
        "fit": {"value": None, "errors": [None, None, None, 0.0, 2.0]},
        "warnings": ["fit is nonfinite"],
        "error": "fit unavailable",
    }
    assert parsed["invalid"] == [
        {"path": "summary.fit.value", "reason": "non_finite"},
        {"path": "summary.fit.errors[0]", "reason": "non_finite"},
        {"path": "summary.fit.errors[1]", "reason": "non_finite"},
    ]


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_empty_analysis_result_has_no_invalid_values(fx, connected_mcp, stage):
    tab = fx.ctrl.tab_control.new_tab("fake")
    reply = connected_mcp(
        "rpc_call", {"method": _result_method(stage), "params": {"tab_id": tab}}
    )
    parsed = json.loads(json.dumps(reply), parse_constant=_reject_json_constant)
    assert parsed == {"summary": None, "invalid": []}


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_finite_analysis_preserves_zero_and_existing_null(fx, connected_mcp, stage):
    tab = fx.ctrl.tab_control.new_tab("fake")
    _install_result(
        fx,
        tab,
        stage,
        0.0,
        101,
        summary={"value": 0.0, "error": None, "other": [2.0, None, False]},
    )
    reply = connected_mcp(
        "rpc_call",
        {
            "method": _result_method(stage),
            "params": {"tab_id": tab, "operation_id": 101},
        },
    )
    parsed = json.loads(json.dumps(reply), parse_constant=_reject_json_constant)
    assert parsed["summary"] == {
        "value": 0.0,
        "error": None,
        "other": [2.0, None, False],
    }
    assert parsed["invalid"] == []


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_operation_result_retains_inputs_after_parameter_edits_and_replacement(
    fx, stage
):
    tab = fx.ctrl.tab_control.new_tab("fake")
    commit_run(fx.state, tab, RunPaneState(result=RunRecord(None, object())))
    if stage == "post_analysis":
        _install_result(fx, tab, "analysis", 1.0, 100)
    original = ScalarParams(0.3)
    update_params = (
        fx.state.update_tab_analyze_param_instance
        if stage == "analysis"
        else fx.state.update_tab_post_analyze_param_instance
    )
    update_params(tab, original)
    _install_result(fx, tab, stage, 3.0, 101)
    # The installed result owns a detached input, not the next-edit draft.
    original.threshold = 0.5
    update_params(tab, ScalarParams(0.7))
    with open_client(fx.service.port) as sock:
        observed = call(
            sock, _result_method(stage), {"tab_id": tab, "operation_id": 101}
        )["result"]
        assert observed["params"] == {"threshold": 0.3}
        assert observed["summary"] == {"value": 3.0}
        assert call(sock, _result_method(stage), {"tab_id": tab})["result"] == {
            "summary": {"value": 3.0},
            "invalid": [],
        }
        _install_result(fx, tab, stage, 7.0, 102)
        replaced = call(
            sock, _result_method(stage), {"tab_id": tab, "operation_id": 101}
        )
        assert replaced["error"]["reason"] == "result_superseded"
        current = call(
            sock, _result_method(stage), {"tab_id": tab, "operation_id": 102}
        )["result"]
        assert current["params"] == {"threshold": 0.7}
        assert current["summary"] == {"value": 7.0}


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_analysis_presentation_tracks_run_stage_and_pane_replacement(fx, stage):
    tab = fx.ctrl.tab_control.new_tab("fake")
    metadata = historical_metadata()
    source = RunRecord(None, object(), metadata=metadata.model_dump(mode="json"))
    commit_run(fx.state, tab, RunPaneState(result=source))
    summary: dict[str, object] = {
        "tones": [
            {"position": 2, "name": "Q3"},
            {"position": 4, "name": "Q5"},
        ]
    }
    with open_client(fx.service.port) as sock:
        for operation, replaced in [(101, False), (102, True)]:
            _install_result(fx, tab, stage, 3.0, operation, summary=summary)
            reply = call(
                sock,
                _result_method(stage),
                {"tab_id": tab, "operation_id": operation},
            )["result"]
            assert reply.get("presentation") == {
                "run_id": metadata.run_id,
                "stage": "primary" if stage == "analysis" else "post",
                "figure_names": ["fit"],
                "figures_replaced": replaced,
            }
            assert reply["summary"] == summary
        superseded = call(
            sock, _result_method(stage), {"tab_id": tab, "operation_id": 101}
        )
        assert superseded["error"]["reason"] == "result_superseded"
        commit_run(
            fx.state,
            tab,
            RunPaneState(
                result=replace(
                    source,
                    metadata=metadata.model_copy(
                        update={"run_id": "20261008T000000Z-d4e5f6"}
                    ).model_dump(mode="json"),
                )
            ),
        )
        _install_result(fx, tab, stage, 5.0, 103, summary=summary)
        fresh = call(sock, _result_method(stage), {"tab_id": tab, "operation_id": 103})[
            "result"
        ]
        assert fresh["presentation"] == {
            "run_id": "20261008T000000Z-d4e5f6",
            "stage": "primary" if stage == "analysis" else "post",
            "figure_names": ["fit"],
            "figures_replaced": False,
        }


def test_operation_bound_run_figure_is_rejected(fx):
    tab = fx.ctrl.tab_control.new_tab("fake")
    with open_client(fx.service.port) as sock:
        rejected = call(
            sock,
            "tab.get_figure",
            {"tab_id": tab, "subtab_id": "run", "operation_id": 101},
        )
        assert rejected["error"]["code"] == "invalid_params"


def _draw_named_figures(
    _request: object, *, plots: Plots, fit: str, residual: str
) -> None:
    plots.adopt("fit", Figure(facecolor=fit))
    plots.adopt("residual", Figure(facecolor=residual))


@pytest.fixture()
def named_figure_gui(tmp_path, qapp):
    fixture = Fixture(headless=True, project_root=str(tmp_path / "project"))
    fixture.registry.register(
        "named_figures",
        Adapter(
            spec=SampleAdapter.spec,
            make_form=SampleAdapter.make_form,
            run=SampleAdapter.run,
            guide=None,
            analysis=Analysis(
                fn=partial(_draw_named_figures, fit="red", residual="blue")
            ),
            post_analysis=PostAnalysis(
                fn=partial(_draw_named_figures, fit="blue", residual="red")
            ),
        ),
    )
    fixture.start()
    try:
        yield fixture
    finally:
        fixture.stop()


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_named_figure_reads_committed_analysis_without_a_view(
    named_figure_gui, stage, tmp_path
):
    with open_client(named_figure_gui.service.port) as sock:

        def invoke(method, arguments):
            reply = call(sock, method, arguments)
            assert reply["ok"], reply
            return reply["result"]

        tab = invoke("tab.new", {"adapter_name": "named_figures"})["tab_id"]
        observe_run_inputs(named_figure_gui, tab, invoke)

        def run_operation(method: str, **sources: int) -> int:
            operation = invoke(method, {"tab_id": tab, **sources})["operation_id"]
            terminal = await_operation(sock, operation)
            assert terminal["result"]["status"] == "finished", terminal
            return operation

        run = run_operation("tab.run_start")
        method, sources = "tab.analyze", {"run_operation_id": run}
        fit_rgb, residual_rgb = (255, 0, 0), (0, 0, 255)
        if stage == "post_analysis":
            primary = run_operation(method, **sources)
            method, sources = "tab.post_analyze", {**sources, "operation_id": primary}
            fit_rgb, residual_rgb = residual_rgb, fit_rgb
        operation = run_operation(method, **sources)
        params = {
            "tab_id": tab,
            "subtab_id": stage,
            "name": "fit",
            "operation_id": operation,
        }
        for name, rgb in {"fit": fit_rgb, "residual": residual_rgb}.items():
            result = invoke("tab.get_figure", {**params, "name": name})
            png = b64decode(result["png_b64"])
            assert result["bytes"] == len(png)
            with Image.open(BytesIO(png), formats=["PNG"]) as image:
                assert image.convert("RGB").getpixel((0, 0)) == rgb
        destination = tmp_path / "named-figure.png"
        rejected = call(
            sock, "tab.get_figure", {**params, "out_path": str(destination)}
        )
        assert rejected["error"]["code"] == "invalid_params"
        assert not destination.exists()
        missing = call(sock, "tab.get_figure", {**params, "name": "missing"})
        assert not missing["ok"]
        assert missing["error"]["code"] == "precondition_failed"
        assert "has no figure named 'missing'" in missing["error"]["message"]
        unbound = call(sock, "tab.get_figure", {**params, "operation_id": None})
        assert unbound["error"]["code"] == "invalid_params"
        run_operation(method, **sources)
        replaced = call(sock, "tab.get_figure", params)
        assert replaced["error"]["code"] == "precondition_failed"
        assert replaced["error"]["reason"] == "result_superseded"


def test_result_without_figure_does_not_report_a_saved_image(fx, tmp_path):
    tab = fx.ctrl.tab_control.new_tab("fake")
    commit_run(fx.state, tab, RunPaneState(result=RunRecord(None, object())))
    commit_analysis(
        fx.state,
        tab,
        AnalysisPaneState(
            result=ScalarResult(3.0),
            plots=None,
            params=fx.state.get_tab(tab).analysis.params,
            source_operation_id=101,
        ),
    )
    fx.view.take_figure_screenshot_for_subtab.side_effect = FailedPreconditionError(
        "no figure yet"
    )
    destination = tmp_path / "no-figure.png"
    with open_client(fx.service.port) as sock:
        observed = call(
            sock, "tab.get_analyze_result", {"tab_id": tab, "operation_id": 101}
        )["result"]
        assert observed["operation_state"]["analysis_state"]["has_figure"] is False
        assert observed["summary"] == {"value": 3.0}
        params = {
            "tab_id": tab,
            "subtab_id": "analysis",
            "figure_name": "fit",
            "operation_id": 101,
        }
        assert call(sock, "tab.get_figure", params)["ok"] is False
        rejected = call(
            sock, "tab.save_image", {**params, "image_path": str(destination)}
        )
        assert rejected["ok"] is False
        assert "result" not in rejected
        assert not destination.exists()
