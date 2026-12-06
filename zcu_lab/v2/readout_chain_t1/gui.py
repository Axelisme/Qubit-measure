"""Wire the T1 readout chain and its captured-point writeback to Measure."""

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

from zcu_lab.v2.support.flux import record_flux_frame
from zcu_lab.v2.support.measure.record_frame import captured_qubit_flux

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


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis],
) -> list[WritebackItem]:
    result = req.analyze_result
    upper95 = result.thermal_e_upper95
    population = result.thermal_e_population if upper95 is None else upper95
    population_label = (
        "Thermal e population (fraction)"
        if upper95 is None
        else "Thermal e population (fraction; one-sided 95% upper limit)"
    )
    t1_label = (
        "T1: f decay time, the larger population-correlation decay (µs)"
        if result.t1_is_f_decay
        else "T1 relaxation time (µs)"
    )
    estimates = (
        ("$qubit.t1", t1_label, result.t1_us, result.t1_err_us),
        (
            "$qubit.ext.thermal_e_population",
            population_label,
            population,
            result.thermal_e_population_err,
        ),
        (
            "$qubit.ext.gamma_up",
            "Thermal up-transition rate (1/µs)",
            result.gamma_up,
            result.gamma_up_err,
        ),
        (
            "$qubit.ext.gamma_down",
            "Thermal down-transition rate (1/µs)",
            result.gamma_down,
            result.gamma_down_err,
        ),
    )
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name=target,
            description=f"{label} — {result.status_text}",
            proposed_value=value,
            stderr=stderr,
        )
        for target, label, value, stderr in estimates
        if value is not None
    ]
    sample = _t1_sample(req)
    if sample is not None:
        items.append(sample)
    return items


def _t1_sample(
    req: WritebackRequest[_Run, ReadoutChainT1Analysis],
) -> RecordWriteback | None:
    """Propose the ordinary T1 sample format using the fixed Run/Load sources."""
    result = req.analyze_result
    metadata = RunMetadataContent(req.run_result.metadata)
    if metadata.device_snapshot is None:
        logging.warning("no device snapshot")
        return None
    parameters = req.ctx.parameters
    if parameters is None or result.t1_us is None:
        return None

    devices = deepcopy(dict(metadata.device_snapshot))
    return RecordWriteback(
        target_name=parameters.resolve_path("$qubit"),
        description=f"T1 record at the captured bias — {result.status_text}",
        record={
            "devices": {name: info for name, info in devices.items()},
            "flux_frame": record_flux_frame(captured_qubit_flux(parameters), devices),
            "experiment": metadata.experiment,
            "t1_us": result.t1_us,
            "t1_err_us": result.t1_err_us,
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
