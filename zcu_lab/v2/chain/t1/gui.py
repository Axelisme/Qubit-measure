"""Wire the T1 readout chain to Measure."""

import logging
from copy import deepcopy
from pathlib import Path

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
from zcu_lab.v2.support.readout_chain_report import FittedValueReport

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


def _parameter_proposal(
    target: str,
    description: str,
    value: FittedValueReport,
    *,
    selected: bool = True,
) -> ParameterWriteback:
    return ParameterWriteback(
        target_name=target,
        description=description,
        note=description,
        proposed_value=value.estimate,
        stderr=value.stderr,
        selected=selected,
    )


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis],
) -> list[WritebackItem]:
    result = req.analyze_result
    status = result.status_text
    select_t1 = result.t1_us.stderr <= result.t1_us.estimate
    items: list[WritebackItem] = [
        _parameter_proposal(
            "$qubit.t1", f"T1 (µs) — {status}", result.t1_us, selected=select_t1
        ),
    ]
    p = result.thermal_populations
    items.append(
        _parameter_proposal(
            "$qubit.ext.thermal_e_population",
            f"Thermal e population (fraction) — {status}",
            p.e,
        )
    )
    if p.f is not None:
        items.append(
            _parameter_proposal(
                "$qubit.ext.thermal_f_population",
                f"Thermal f population (fraction) — {status}",
                p.f,
            )
        )
    sample = _t1_sample(req, selected=select_t1)
    if sample is not None:
        items.append(sample)
    return items


def _t1_sample(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis], *, selected: bool
) -> RecordWriteback | None:
    """Propose the lifetime and standard error at the bias captured by Run."""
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
    description = f"T1 record at the captured bias (µs) — {result.status_text}"
    return RecordWriteback(
        target_name=qubit,
        description=description,
        note=description,
        selected=selected,
        record={
            "devices": {name: info for name, info in devices.items()},
            "flux_frame": record_flux_frame(captured_qubit_flux(parameters), devices),
            "experiment": metadata.experiment,
            "t1_us": result.t1_us.estimate,
            "t1_err_us": result.t1_us.stderr,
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
