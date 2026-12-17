"""Wire readout-chain X180 T1 and its lifetime proposals to Measure."""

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
    ReadoutChainX180T1Analysis,
    ReadoutChainX180T1Cfg,
    ReadoutChainX180T1Exp,
    ReadoutChainX180T1Result,
)
from .form import make_form

type _Run = RunRecord[ReadoutChainX180T1Cfg, ReadoutChainX180T1Result]


def _run(cfg: ReadoutChainX180T1Cfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutChainX180T1Exp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainX180T1Analysis:
    return ReadoutChainX180T1Exp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainX180T1Analysis],
) -> list[WritebackItem]:
    """Propose T1 and a sample at the captured bias, without writing or accessing devices."""
    report = req.analyze_result
    t1 = report.t1_us
    selected = t1.stderr <= t1.estimate
    note = report.status_text
    if not selected:
        note += "; standard error exceeds T1"
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.t1",
            description="T1 relaxation time (µs)",
            proposed_value=t1.estimate,
            stderr=t1.stderr,
            selected=selected,
            note=note,
        )
    ]
    metadata = RunMetadataContent(req.run_result.metadata)
    parameters = req.ctx.parameters
    if metadata.device_snapshot is None:
        logging.warning("no device snapshot")
    elif parameters is not None:
        devices = deepcopy(dict(metadata.device_snapshot))
        items.append(
            RecordWriteback(
                target_name=parameters.resolve_path("$qubit"),
                description="T1 record at the captured bias",
                selected=selected,
                note=note,
                record={
                    "devices": {name: info for name, info in devices.items()},
                    "flux_frame": record_flux_frame(
                        captured_qubit_flux(parameters), devices
                    ),
                    "experiment": metadata.experiment,
                    "t1_us": t1.estimate,
                    "t1_err_us": t1.stderr,
                },
            )
        )
    return items


DEFINITION = Adapter(
    spec=ReadoutChainX180T1Exp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
