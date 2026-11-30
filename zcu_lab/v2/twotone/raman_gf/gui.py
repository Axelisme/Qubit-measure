"""GUI wiring for Raman count scans and saved-readout population analysis."""

from pathlib import Path

from zcu_tools.analysis.singleshot import Centroid3Summary
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest, Guide
from zcu_tools.plotting.plots import Plots

from .core import RamanGFCfg, RamanGFExp, RamanGFResult
from .form import make_form


def _run(
    cfg: RamanGFCfg, *, context: RunContext
) -> RunRecord[RamanGFCfg, RamanGFResult]:
    return RunRecord(cfg=cfg, result=RamanGFExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[RunRecord[RamanGFCfg, RamanGFResult], None],
    *,
    plots: Plots,
) -> Centroid3Summary:
    return RamanGFExp().analyze(req.run_result, None, plots=plots)


def _summary_lines(source: RunRecord[RamanGFCfg, RamanGFResult]) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    lines = [f"Reps × Rounds: {cfg.shots} × 1"]
    if cfg.scan_mode == "frequency":
        lines.append(f"Applied drive gain: {source.result.gains[0]:.6g} a.u.")
    elif cfg.scan_mode == "gain":
        lines.append(
            f"Applied two-photon detuning: {source.result.detunings[0]:.6g} MHz"
        )
    return tuple(lines)


DEFINITION = Adapter(
    spec=RamanGFExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(fn=_analyze, summary_lines=_summary_lines),
)
