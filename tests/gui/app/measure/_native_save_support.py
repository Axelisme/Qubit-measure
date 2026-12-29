"""Synchronous native Save through real state, writers and ledger."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.artifacts import ArtifactRef, SaveReport
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadata, RunSnapshot, SoftwareProvenance
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    PostAnalysis,
    PostAnalyzeRequest,
    SessionEnv,
)
from zcu_tools.gui.app.measure.artifacts import SaveControlFacet, SaveService
from zcu_tools.gui.app.measure.events.completion import (
    SaveArtifactsFinishedPayload,
    SaveDataFinishedPayload,
)
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
    Session,
    State,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.context_types import CommandOrigin
from zcu_tools.gui.session.operation_handles import OperationHandles
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingResult
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._form_fakes import make_form

GUI_ORIGIN = CommandOrigin("gui")


@dataclass
class PaneParams:
    gain: float = 2.0


@dataclass
class PaneSummary:
    mean: float = 3.0


@dataclass
class PostSummary:
    correction: float = 0.5


def SavingAdapter_make_form(ctx: FormContext) -> Form[SavingCfg]:
    del ctx
    return Form(SavingCfg, {})


def SavingAdapter_run(
    cfg: SavingCfg, *, context: RunContext
) -> RunRecord[SavingCfg, SavingResult]:
    """Acquire a typed record using only the offline fake backend."""
    return RunRecord(cfg=cfg, result=NamedSavingCore().run(cfg, context=context))


SavingAdapter = Adapter(
    spec=NamedSavingCore.RUN_SPEC,
    make_form=SavingAdapter_make_form,
    run=SavingAdapter_run,
    guide=None,
    analysis=None,
    post_analysis=None,
)


def AnalysisSavingAdapter_analyze(
    req: AnalyzeRequest[RunRecord[SavingCfg, SavingResult], PaneParams], *, plots: Plots
) -> PaneSummary:
    return PaneSummary()


def AnalysisSavingAdapter_get_post_analyze_params(
    source, analyze_result: PaneSummary, ctx: SessionEnv
) -> PaneParams:
    return PaneParams()


def AnalysisSavingAdapter_post_analyze(
    req: PostAnalyzeRequest[
        RunRecord[SavingCfg, SavingResult], PaneSummary, PaneParams
    ],
    *,
    plots: Plots,
) -> PostSummary:
    return PostSummary()


AnalysisSavingAdapter = Adapter(
    spec=SavingAdapter.spec,
    make_form=SavingAdapter.make_form,
    run=SavingAdapter.run,
    guide=None,
    analysis=Analysis(
        fn=AnalysisSavingAdapter_analyze,
        options=lambda source, env: PaneParams(),
        writeback=None,
    ),
    post_analysis=PostAnalysis(
        fn=AnalysisSavingAdapter_post_analyze,
        options=AnalysisSavingAdapter_get_post_analyze_params,
        writeback=None,
    ),
)


@dataclass
class NativeSaveSession:
    entry: ResultEntry
    context: ContextService
    state: State
    control: SaveControlFacet
    save_service: SaveService
    handles: OperationHandles
    bus: BaseEventBus
    metadata: RunMetadata
    completions: list[SaveDataFinishedPayload]
    artifact_completions: list[SaveArtifactsFinishedPayload]
    background: BackgroundRunner

    @property
    def native_data_path(self) -> Path:
        """Return this fixture's canonical native destination, even before Save."""
        sections = self.state.get_artifact_snapshots("tab")
        return sections[0].artifacts[0].members[0].outputs[0].path

    def capture_parameters(
        self, aliases: Mapping[str, str] | None
    ) -> DocumentSetCapture | None:
        """Use current aliases, retaining EMPTY deferred reads without overrides."""
        if self.state.session_env.parameters is None and not aliases:
            return None
        return self.context.read_context(
            aliases=aliases, point=self.context.current_point_label()
        )

    def save(self, *, origin: CommandOrigin = GUI_ORIGIN) -> SaveReport:
        """Observe native writes and State publication before the public call returns."""
        report = self.control.save_data("tab", comment="first note", origin=origin)
        assert isinstance(report, SaveReport)
        assert not self.state.is_tab_busy("tab")
        return report

    def save_artifacts(self, refs: tuple[ArtifactRef, ...] | None = None) -> SaveReport:
        """Observe the complete whole-artifact report from the synchronous command."""
        report = self.control.save_artifacts("tab", artifacts=refs, origin=GUI_ORIGIN)
        assert isinstance(report, SaveReport)
        assert not self.state.is_tab_busy("tab")
        return report


@contextmanager
def native_save_session(
    tmp_path: Path,
    qapp: QApplication,
    *,
    adapter: Adapter[
        SavingCfg,
        SavingResult,
        PaneParams,
        PaneSummary,
        PaneParams,
        PostSummary,
        SavingCfg,
    ] = AnalysisSavingAdapter,
) -> Generator[NativeSaveSession]:
    entry = ResultEntry.create(
        "original", result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )
    entry.new_point("p")
    state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
    bus = BaseEventBus()
    context = ContextService(state, bus, bind_assets=ArbWaveformDatabase.info_at)
    context.install_entry(entry)
    context_control = context
    context_control.use_point("p")
    captured = capture_focus(context_control)
    storage = captured.capture_storage()
    cfg = SavingCfg()
    record = RunRecord(cfg, NamedSavingCore().run(cfg, context=None))
    metadata = RunMetadata(
        run_id="20261008T000000Z-a1b2c3",
        experiment=adapter.experiment_tag,
        started_at="2026-10-08T00:00:00+00:00",
        finished_at="2026-10-08T00:01:00+00:00",
        completion="complete",
        snapshot=RunSnapshot(
            entry_name=storage.entry_name,
            point=storage.point,
            roles=captured.alias_names(),
        ),
        provenance=SoftwareProvenance(
            software_versions={},
            git_commit=None,
            git_dirty=None,
            qick_version=None,
            soc_fingerprint=None,
            hostname=None,
        ),
    )
    state.add_tab(
        "tab",
        Session(
            adapter_name="saving",
            adapter=adapter,
            cfg=make_form(adapter.make_form(FormContext(None)), state=state),
        ),
    )
    service = SaveService(
        state, bus, result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )
    commit_run(
        state,
        "tab",
        RunPaneState(
            result=replace(record, metadata=metadata.model_dump(mode="json")),
            storage=captured.storage,
            parameters=captured,
        ),
        plan_layout=service.plan_layout,
    )
    handles = OperationHandles()
    background = BackgroundRunner()
    control = SaveControlFacet(
        state=state,
        save=service,
        context=context,
    )
    completions: list[SaveDataFinishedPayload] = []
    subscription = bus.subscribe(SaveDataFinishedPayload, completions.append)
    artifact_completions: list[SaveArtifactsFinishedPayload] = []
    batch_subscription = bus.subscribe(
        SaveArtifactsFinishedPayload, artifact_completions.append
    )
    try:
        yield NativeSaveSession(
            entry,
            context,
            state,
            control,
            service,
            handles,
            bus,
            metadata,
            completions,
            artifact_completions,
            background,
        )
    finally:
        subscription.unsubscribe()
        batch_subscription.unsubscribe()
        background.quiesce()
        background.deleteLater()
        qapp.processEvents()


def declare_panes(
    session: NativeSaveSession, names: tuple[str, ...] = ("fit", "residual")
) -> Plots:
    """Publish finished pane resources through the same State terminal commands."""
    plots = Plots(NonPresentingHost())
    for name in names:
        _, axes = plots.subplots(num=name)
        axes.plot([0, 1], [1, 2])
    plots.finish(present=False)
    commit_analysis(
        session.state,
        "tab",
        AnalysisPaneState(result=PaneSummary(), plots=plots, params=PaneParams(2.0)),
        plan_layout=session.save_service.plan_layout,
    )
    commit_post_analysis(
        session.state,
        "tab",
        PostAnalysisPaneState(result=PostSummary(), plots=None, params=PaneParams(4.0)),
        plan_layout=session.save_service.plan_layout,
    )
    return plots
