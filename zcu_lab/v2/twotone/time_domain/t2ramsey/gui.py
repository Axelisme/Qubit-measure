from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from pydantic import BaseModel, Field
from zcu_tools.analysis.fitting import FitQuality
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
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.flux import record_flux_frame
from zcu_lab.v2.support.measure.coherence_writeback import coherence_review_note
from zcu_lab.v2.support.measure.ramsey_writeback import ramsey_frequency_review_note
from zcu_lab.v2.support.measure.record_frame import captured_qubit_flux
from zcu_lab.v2.twotone.time_domain.t2ramsey.core import (
    T2RamseyAnalyzeOptions,
    T2RamseyCfg,
    T2RamseyExp,
    T2RamseyResult,
)

from .form import T2RamseyInput, make_form

logger = logging.getLogger(__name__)


T2RamseyRunResult: TypeAlias = RunRecord[T2RamseyCfg, T2RamseyResult]


class T2RamseySummary(BaseModel):
    """Recipe JSON inputs in native units; null means an unavailable estimate."""

    fit_quality: Mapping[str, FitQuality] | None = Field(
        description='Owner fit diagnostics under "fit"; null when unavailable.'
    )

    t2r: float | None = Field(
        description="Owner t2r in us; null retains an unavailable estimate."
    )

    t2r_err: float | None = Field(
        description="Owner t2r_err in us; null retains an unavailable estimate."
    )

    detune: float | None = Field(
        description="Owner detune in MHz; null retains an unavailable estimate."
    )

    fit_fringe: bool = Field(description="Owner fit_fringe.")


@dataclass
class T2RamseyAnalyzeResult:
    t2r: float
    t2r_err: float
    # ``detune`` is the fitted fringe frequency (MHz); meaningful only when the
    # fringe fit ran (``fit_fringe`` True). Decay-only fits report 0.0.
    detune: float
    detune_err: float  # Fringe frequency standard error in MHz.
    fit_fringe: bool
    fit_quality: Mapping[str, FitQuality] | None = None


def _T2Ramsey_analyze(
    req: AnalyzeRequest[T2RamseyRunResult, T2RamseyAnalyzeOptions], *, plots: Plots
) -> T2RamseyAnalyzeResult:
    params = req.analyze_params
    analysis = T2RamseyExp().analyze(
        req.run_result,
        req.analyze_params,
        plots=plots,
    )
    return T2RamseyAnalyzeResult(
        t2r=analysis.t2r,
        t2r_err=analysis.t2r_err,
        fit_quality=analysis.fit_quality,
        detune=analysis.detune,
        detune_err=analysis.detune_err,
        fit_fringe=params.fit_fringe,
    )


def _summary_lines(source: T2RamseyRunResult) -> tuple[str, ...]:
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


def _T2Ramsey_get_writeback_items(
    req: WritebackRequest[T2RamseyRunResult, T2RamseyAnalyzeResult],
) -> Sequence[WritebackItem]:
    """Propose captured qubit.t2r, plus qubit.freq for a sourced fringe fit.

    req supplies the committed fit, source record and captured context.
    qubit.t2r and the record need review together; see coherence_review_note.
    Frequency is source pi/2 frequency + realized detune - fitted detune;
    it is omitted for decay fits, cfg=None or unknown realized detune. The
    candidate needs review if its fringe exceeds the ramp or its fringe error
    exceeds the fringe.
    Non-scalar source frequency raises ValueError. WritebackService resolves
    destinations on req.ctx.parameters and rejects missing captures/unbound
    roles. With a capture, also propose t2r_us/t2r_err_us for the Run's
    resolved $qubit; an unbound alias raises RoleResolutionError. Without
    a capture, retain parameter proposals only so loaded data can still be
    analyzed. The adapter copies all Run devices into its record. Missing
    metadata or snapshot logs "no device snapshot" and omits only the record.
    No live calibration lookup, device access or write occurs here.
    """
    metadata = RunMetadataContent(req.run_result.metadata)
    devices = (
        None
        if metadata.device_snapshot is None
        else deepcopy(dict(metadata.device_snapshot))
    )
    if devices is None:
        logging.warning("no device snapshot")
    result = req.analyze_result
    quality = None if result.fit_quality is None else result.fit_quality.get("fit")
    t2_note = coherence_review_note(result.t2r, result.t2r_err, quality)
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.t2r",
            description="T2 Ramsey time (µs)",
            proposed_value=result.t2r,
            selected=t2_note is None,
            note=t2_note,
        ),
    ]

    # Frequency correction uses only the source run, never current calibration.
    snapshot = req.run_result.cfg
    applied_detune = req.run_result.result.true_activate_detune
    if result.fit_fringe and snapshot is not None and applied_detune is not None:
        source_freq = snapshot.pi2_pulse.freq
        if not isinstance(source_freq, float):
            raise ValueError(
                "qubit.freq writeback requires a scalar source pi/2 frequency"
            )
        q_f = source_freq + applied_detune - result.detune
        frequency_note = ramsey_frequency_review_note(
            applied_detune=applied_detune,
            fringe_frequency=result.detune,
            fringe_error=result.detune_err,
        )
        items.append(
            ParameterWriteback(
                target_name="$qubit.freq",
                description="Qubit frequency (MHz)",
                proposed_value=q_f,
                selected=frequency_note is None,
                note=frequency_note,
            )
        )

    parameters = req.ctx.parameters
    if parameters is not None and devices is not None:
        frame = record_flux_frame(captured_qubit_flux(parameters), devices)
        items.append(
            RecordWriteback(
                target_name=parameters.resolve_path("$qubit"),
                description="T2 Ramsey record at the captured bias",
                record={
                    "devices": {name: deepcopy(info) for name, info in devices.items()},
                    "flux_frame": frame,
                    "experiment": metadata.experiment,
                    "t2r_us": result.t2r,
                    "t2r_err_us": result.t2r_err,
                },
                selected=t2_note is None,
                note=t2_note,
            )
        )
    return items


def _T2Ramsey_make_form(ctx: FormContext) -> Form[T2RamseyInput]:
    """Build this adapter's definition using captured Open/Reset sources."""
    return make_form(ctx)


def _run(
    inp: T2RamseyInput, *, context: RunContext
) -> RunRecord[T2RamseyCfg, T2RamseyResult]:
    """Convert fringes/step to MHz, acquire and record the actual detune cfg.

    Zero ratio disables detune. Nonzero ratio on a zero-step delay sweep fails
    before acquisition. The measured, hardware-rounded detune is logged in MHz.
    """
    if inp.detune_ratio == 0.0:
        detune = 0.0
    elif inp.delay.step == 0.0:
        raise ValueError(
            "cannot apply a nonzero detune_ratio on a degenerate "
            "length sweep (expts < 2, step == 0)"
        )
    else:
        detune = inp.detune_ratio / inp.delay.step
    cfg = T2RamseyCfg(
        reps=inp.reps,
        rounds=inp.rounds,
        earlystop_snr=inp.earlystop_snr,
        relax_delay=inp.relax_delay,
        reset=inp.reset,
        pi2_pulse=inp.pi2_pulse,
        readout=inp.readout,
        delay=inp.delay,
        detune=detune,
    )
    result = T2RamseyExp().run(cfg, context=context)
    logger.info("T2Ramsey true detune: %s MHz", result.true_activate_detune)
    return RunRecord(cfg=cfg, result=result)


DEFINITION = Adapter(
    spec=T2RamseyExp.AXES_SPEC,
    make_form=_T2Ramsey_make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(
        fn=_T2Ramsey_analyze,
        options=lambda source, env: T2RamseyAnalyzeOptions(),
        summary_lines=_summary_lines,
        writeback=_T2Ramsey_get_writeback_items,
    ),
)
