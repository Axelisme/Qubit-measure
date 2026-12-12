"""Wire the T1 readout chain to Measure."""

import logging
from copy import deepcopy
from pathlib import Path

from zcu_tools.analysis.readout_chain_t1 import IntervalBound
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParameterWriteback,
    RecordWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.resources.entry import RoleResolutionError

from zcu_lab.v2.support.flux import record_flux_frame
from zcu_lab.v2.support.measure.record_frame import captured_qubit_flux

from ._report import EF_WARNING, IntervalReport
from .core import (
    ReadoutChainT1Analysis,
    ReadoutChainT1Cfg,
    ReadoutChainT1Exp,
    ReadoutChainT1Result,
)
from .form import make_form

type _Run = RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result]


def _run(cfg: ReadoutChainT1Cfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutChainT1Exp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainT1Analysis:
    return ReadoutChainT1Exp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _interval_proposal(
    target: str,
    label: str,
    unit: str,
    interval: IntervalReport,
    status: str,
) -> ParameterWriteback | None:
    match interval.bound, interval.low, interval.high:
        case IntervalBound.TWO_SIDED_68, float(low), float(high):
            stderr = (high - low) / 2
        case IntervalBound.UPPER_95, None, float(high):
            stderr = None
            upper_limit = f"{high:#.3g}".removesuffix(".")
            unit += f"; point estimate; one-sided 95% upper limit {upper_limit}"
        case IntervalBound.LOWER_95 | IntervalBound.NOT_DETERMINED, _, _:
            return None
        case _:
            raise ValueError(
                f"{target}: interval endpoints do not match {interval.bound}"
            )
    description = f"{label} ({unit}) — {status}"
    return ParameterWriteback(
        target_name=target,
        description=description,
        note=description,
        proposed_value=interval.estimate,
        stderr=stderr,
        selected=interval.bound == IntervalBound.TWO_SIDED_68,
    )


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis],
) -> list[WritebackItem]:
    result = req.analyze_result
    status = result.status_text
    t1 = _interval_proposal("$qubit.t1", "T1", "µs", result.t1_us, status)
    items: list[WritebackItem] = [] if t1 is None else [t1]
    population_status = f"{status}; {EF_WARNING}" if result.ef_not_separable else status
    p = result.thermal_populations
    # Persistent targets: $qubit.ext.thermal_e_population, $qubit.ext.thermal_f_population.
    for label, interval in (("e", p.e), ("f", p.f)):
        if interval is not None:
            proposal = _interval_proposal(
                f"$qubit.ext.thermal_{label}_population",
                f"Thermal {label} population",
                "fraction",
                interval,
                population_status,
            )
            if proposal is not None:
                items.append(proposal)
    if t1 is not None:
        sample = _t1_sample(req, t1.stderr)
        if sample is not None:
            items.append(sample)
    return items


def _t1_sample(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis], stderr: float | None
) -> RecordWriteback | None:
    """Propose the point estimate and its uncertainty using fixed Run sources."""
    metadata = RunMetadataContent(req.run_result.metadata)
    if metadata.device_snapshot is None:
        logging.warning("no device snapshot")
        return None
    parameters = req.ctx.parameters
    if parameters is None:
        return None
    try:
        qubit = parameters.resolve_path("$qubit")
    except RoleResolutionError as exc:
        if exc.reason in ("Unknown alias", "Alias is not bound", "Role is not bound"):
            return None
        raise

    devices = deepcopy(dict(metadata.device_snapshot))
    result = req.analyze_result
    description = f"T1 record at the captured bias — {result.status_text}"
    return RecordWriteback(
        target_name=qubit,
        description=description,
        note=description,
        record={
            "devices": {name: info for name, info in devices.items()},
            "flux_frame": record_flux_frame(captured_qubit_flux(parameters), devices),
            "experiment": metadata.experiment,
            "t1_us": result.t1_us.estimate,
            "t1_err_us": stderr,
            "t1_upper95_us": (
                result.t1_us.high
                if result.t1_us.bound == IntervalBound.UPPER_95
                else None
            ),
        },
    )


DEFINITION = Adapter(
    spec=ReadoutChainT1Exp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
