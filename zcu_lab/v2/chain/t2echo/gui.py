"""Wire readout-chain echo and its calibration proposals to Measure."""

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
    ReadoutChainT2EchoAnalysis,
    ReadoutChainT2EchoCfg,
    ReadoutChainT2EchoExp,
    ReadoutChainT2EchoResult,
)
from .form import ReadoutChainT2EchoInput, make_form

type _Run = RunRecord[ReadoutChainT2EchoCfg, ReadoutChainT2EchoResult]


def _run(inp: ReadoutChainT2EchoInput, *, context: RunContext) -> _Run:
    """Convert fringes/step to MHz; reject a nonzero ratio on a zero-step sweep."""
    if inp.detune_ratio == 0.0:
        detune = 0.0
    elif inp.delay.step == 0.0:
        raise ValueError(
            "cannot apply a nonzero detune_ratio on a degenerate delay sweep (expts < 2, step == 0)"
        )
    else:
        detune = inp.detune_ratio / inp.delay.step
    cfg = ReadoutChainT2EchoCfg(
        pi2_pulse=inp.pi2_pulse,
        pi_pulse=inp.pi_pulse,
        readout=inp.readout,
        delay=inp.delay,
        detune=detune,
        reps=inp.reps,
        rounds=inp.rounds,
    )
    return RunRecord(cfg=cfg, result=ReadoutChainT2EchoExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainT2EchoAnalysis:
    return ReadoutChainT2EchoExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    lines: list[str] = []
    times = source.result.times
    if times.size:
        lines.append(
            f"Sampled delay: {times[0]:g}–{times[-1]:g} µs ({times.size} points)"
        )
    if source.cfg is not None:
        lines.append(f"Reps × Rounds: {source.cfg.reps} × {source.cfg.rounds}")
    if source.result.true_activate_detune is not None:
        lines.append(f"Applied detune: {source.result.true_activate_detune:g} MHz")
    return tuple(lines)


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainT2EchoAnalysis],
) -> list[WritebackItem]:
    """Propose T2 echo and its standard error, plus a record at the captured bias."""
    result = req.analyze_result
    t2e = result.t2e_us
    select_t2e = t2e.stderr <= t2e.estimate
    note = result.status_text
    if not select_t2e:
        note += "; Standard error exceeds T2 echo"
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.t2e",
            description="T2 Echo time (µs)",
            proposed_value=t2e.estimate,
            stderr=t2e.stderr,
            selected=select_t2e,
            note=note,
        ),
    ]

    parameters = req.ctx.parameters
    metadata = RunMetadataContent(req.run_result.metadata)
    if metadata.device_snapshot is None:
        logging.warning("no device snapshot")
    elif parameters is not None:
        devices = deepcopy(dict(metadata.device_snapshot))
        items.append(
            RecordWriteback(
                target_name=parameters.resolve_path("$qubit"),
                description="T2 Echo record at the captured bias",
                stderr=t2e.stderr,
                selected=select_t2e,
                note=note,
                record={
                    "devices": {name: info for name, info in devices.items()},
                    "flux_frame": record_flux_frame(
                        captured_qubit_flux(parameters), devices
                    ),
                    "experiment": metadata.experiment,
                    "t2e_us": t2e.estimate,
                    "t2e_err_us": t2e.stderr,
                },
            )
        )
    return items


DEFINITION = Adapter(
    spec=ReadoutChainT2EchoExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
