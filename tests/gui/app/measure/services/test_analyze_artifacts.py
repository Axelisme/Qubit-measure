"""Typed analysis results retained as saveable artifacts."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
)
from zcu_tools.gui.app.measure.artifacts import SaveStatus
from zcu_tools.gui.app.measure.services.pane_commit import commit_analysis, commit_run
from zcu_tools.gui.app.measure.state import AnalysisPaneState, RunPaneState
from zcu_tools.gui.event_bus import BaseEventBus as EventBus
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.plotting.plots import Plots
from zcu_tools.resources.entry import ArtifactKey

from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingResult
from tests.gui.app.measure._cfg_fakes import parameter_capture
from tests.gui.app.measure._components import QubitSchema
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    NativeSaveSession,
    PaneParams,
    PaneSummary,
    native_save_session,
)
from tests.gui.app.measure.services._analyze_support import (
    make_plots,
    make_service,
    make_state,
)


@pytest.fixture
def native_session(tmp_path: Path, qapp: QApplication) -> Generator[NativeSaveSession]:
    with native_save_session(tmp_path, qapp) as session:
        yield session


def _flux_parameters(original: DocumentSetCapture | None = None) -> DocumentSetCapture:
    qubit = QubitSchema(kind="qubit/fluxonium", flux_half=-0.2, flux_int=0.3)
    if original is None:
        parameters = parameter_capture({"Q1": qubit})
    else:
        parameters = DocumentSetCapture(
            point=original.whole_document().model_copy(
                update={"components": {"Q1": qubit}}
            ),
            library=original.library,
            target=original.target,
            storage=original.storage,
        )
    return parameters.bind_aliases({"qubit": "Q1"})


def test_typed_gui_analysis_publishes_typed_result_and_saveable_named_fit(
    native_session: NativeSaveSession,
) -> None:
    state = native_session.state
    tab = state.get_tab("tab")

    def NamedAdapter_analyze(req, *, plots):
        _, ax = plots.subplots(num="fit")
        ax.plot(req.run_result.result.frequency, req.run_result.result.signal.real)
        return PaneSummary(mean=req.analyze_params.gain)

    NamedAdapter = Adapter(
        spec=AnalysisSavingAdapter.spec,
        make_form=AnalysisSavingAdapter.make_form,
        run=AnalysisSavingAdapter.run,
        guide=None,
        analysis=Analysis(
            fn=NamedAdapter_analyze,
            options=lambda source, env: PaneParams(),
            writeback=AnalysisSavingAdapter.get_writeback_items,
        ),
        post_analysis=AnalysisSavingAdapter.post_analysis,
    )

    tab.adapter = NamedAdapter
    times = np.linspace(0, 100, 101)
    signals = (0.2 + 0.8 * np.exp(-times / 20)).astype(np.complex128)
    source = RunRecord[SavingCfg, SavingResult](
        cfg=None, result=SavingResult(times, signals)
    )
    commit_run(
        state,
        "tab",
        RunPaneState(
            result=replace(
                source,
                metadata=native_session.metadata.model_copy(
                    update={"experiment": NamedSavingCore.RUN_SPEC.tag}
                ).model_dump(mode="json"),
            ),
            storage=_flux_parameters(tab.run.parameters).storage,
            parameters=_flux_parameters(tab.run.parameters),
        ),
        plan_layout=native_session.save_service.plan_layout,
    )
    handles = OperationHandles()
    service, bg = make_service(
        state,
        EventBus(),
        handles=handles,
        plan_layout=native_session.save_service.plan_layout,
    )
    plots = make_plots()
    token = service.start_analyze("tab", PaneParams(gain=3), plots=plots)
    assert bg.last_work is not None and bg.last_on_done is not None
    bg.last_on_done(bg.last_work())

    outcome = handles.outcome(token)
    assert outcome is not None and outcome.status == "finished"
    pane = state.get_tab("tab").analysis
    assert isinstance(pane.result, PaneSummary)
    assert pane.result.mean == 3.0
    assert pane.plots is plots
    assert tuple(plots) == ("fit",)
    artifacts = [
        artifact
        for section in state.get_artifact_snapshots("tab")
        for artifact in section.artifacts
        if artifact.ref == ArtifactRef("analysis", "results")
    ]
    assert len(artifacts) == 1 and artifacts[0].status is SaveStatus.NOT_SAVED
    assert [member.key for member in artifacts[0].members] == [
        ArtifactKey("analysis", "results", "figure", "fit"),
        ArtifactKey("analysis", "results", "analysis", "analysis"),
    ]
    assert [output.format for output in artifacts[0].members[0].outputs] == [
        "png",
        "png",
    ]
    assert [output.format for output in artifacts[0].members[1].outputs] == ["json"]
    assert all(
        output.status == "reserved"
        for member in artifacts[0].members
        for output in member.outputs
    )
    output = BytesIO()
    plots["fit"].savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")
    plots.release()


def test_failed_analysis_keeps_the_previous_result_and_saveable_figure(qapp) -> None:
    state = make_state()
    previous = object()
    previous_plots = make_plots()
    old_figure, _ = previous_plots.subplots(num="old")
    previous_plots.finish()
    commit_analysis(
        state, "tab1", AnalysisPaneState(result=previous, plots=previous_plots)
    )

    def analyze(
        req: AnalyzeRequest[RunRecord[SavingCfg, SavingResult], None], *, plots: Plots
    ) -> None:
        plots.subplots(num="new")
        raise RuntimeError("analysis failed after drawing")

    state.get_tab("tab1").adapter = Adapter(
        spec=AnalysisSavingAdapter.spec,
        make_form=AnalysisSavingAdapter.make_form,
        run=AnalysisSavingAdapter.run,
        guide=None,
        analysis=Analysis(fn=analyze),
    )
    handles = OperationHandles()
    service, bg = make_service(state, EventBus(), handles=handles)
    token = service.start_analyze("tab1", None, plots=make_plots())
    assert bg.last_work is not None and bg.last_on_error is not None
    with pytest.raises(RuntimeError, match="after drawing") as failure:
        bg.last_work()
    bg.last_on_error(failure.value)

    outcome = handles.outcome(token)
    assert outcome is not None and outcome.status == "failed"
    pane = state.get_tab("tab1").analysis
    assert pane.result is previous
    assert pane.plots is previous_plots
    image = BytesIO()
    old_figure.savefig(image, format="png")
    assert image.getvalue().startswith(b"\x89PNG")
    previous_plots.release()
