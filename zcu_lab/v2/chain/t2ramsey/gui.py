"""Wire readout-chain Ramsey and its calibration proposals to Measure."""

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
from zcu_lab.v2.support.measure.ramsey_writeback import ramsey_frequency_review_note
from zcu_lab.v2.support.measure.record_frame import captured_qubit_flux

from .core import (
    ReadoutChainT2RamseyAnalysis,
    ReadoutChainT2RamseyCfg,
    ReadoutChainT2RamseyExp,
    ReadoutChainT2RamseyResult,
)
from .form import ReadoutChainT2RamseyInput, make_form

type _Run = RunRecord[ReadoutChainT2RamseyCfg, ReadoutChainT2RamseyResult]


def _run(inp: ReadoutChainT2RamseyInput, *, context: RunContext) -> _Run:
    """Convert fringes/step to MHz; reject a nonzero ratio on a zero-step sweep."""
    if inp.detune_ratio == 0.0:
        detune = 0.0
    elif inp.delay.step == 0.0:
        raise ValueError(
            "cannot apply a nonzero detune_ratio on a degenerate length sweep (expts < 2, step == 0)"
        )
    else:
        detune = inp.detune_ratio / inp.delay.step
    cfg = ReadoutChainT2RamseyCfg(
        pi2_pulse=inp.pi2_pulse,
        readout=inp.readout,
        delay=inp.delay,
        detune=detune,
        reps=inp.reps,
        rounds=inp.rounds,
    )
    return RunRecord(
        cfg=cfg, result=ReadoutChainT2RamseyExp().run(cfg, context=context)
    )


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainT2RamseyAnalysis:
    return ReadoutChainT2RamseyExp().analyze(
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
    req: WritebackRequest[_Run, ReadoutChainT2RamseyAnalysis],
) -> list[WritebackItem]:
    """Propose lifetime, captured-bias record and a frequency from the saved source."""
    result = req.analyze_result
    t2r = result.t2r_us
    select_t2r = t2r.stderr <= t2r.estimate
    status = None if result.converged else result.status_text
    t2r_note = status
    if not select_t2r:
        reason = "Standard error exceeds T2*"
        t2r_note = reason if status is None else f"{status}; {reason}"
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.t2r",
            description="T2 Ramsey time (µs)",
            proposed_value=t2r.estimate,
            stderr=t2r.stderr,
            selected=select_t2r,
            note=t2r_note,
        ),
    ]

    cfg = req.run_result.cfg
    ramp = req.run_result.result.true_activate_detune
    if cfg is not None and ramp is not None:
        source_freq = cfg.pi2_pulse.freq
        if not isinstance(source_freq, float):
            raise ValueError(
                "qubit.freq writeback requires a scalar source pi/2 frequency"
            )
        fringe = result.fringe_mhz
        review = ramsey_frequency_review_note(
            applied_detune=ramp,
            fringe_frequency=fringe.estimate,
            fringe_error=fringe.stderr,
        )
        note = "; ".join(text for text in (review, status) if text is not None) or None
        items.append(
            ParameterWriteback(
                target_name="$qubit.freq",
                description="Qubit frequency (MHz)",
                proposed_value=source_freq + ramp - fringe.estimate,
                stderr=fringe.stderr,
                selected=review is None,
                note=note,
            )
        )

    parameters = req.ctx.parameters
    metadata = RunMetadataContent(req.run_result.metadata)
    if metadata.device_snapshot is None:
        logging.warning("no device snapshot")
    elif parameters is not None:
        devices = deepcopy(dict(metadata.device_snapshot))
        items.append(
            RecordWriteback(
                target_name=parameters.resolve_path("$qubit"),
                description="T2 Ramsey record at the captured bias",
                stderr=t2r.stderr,
                selected=select_t2r,
                note=t2r_note,
                record={
                    "devices": {name: info for name, info in devices.items()},
                    "flux_frame": record_flux_frame(
                        captured_qubit_flux(parameters), devices
                    ),
                    "experiment": metadata.experiment,
                    "t2r_us": t2r.estimate,
                    "t2r_err_us": t2r.stderr,
                },
            )
        )
    return items


DEFINITION = Adapter(
    spec=ReadoutChainT2RamseyExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
