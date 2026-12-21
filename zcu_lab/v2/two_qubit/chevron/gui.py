"""Measure adapter for chevron."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    SessionEnv,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2.modules import FlatTopWaveformCfg

from zcu_lab.v2.support.measure.cz_gate import cz_gate_writeback_items

from .core import (
    ChevronAnalysis,
    ChevronCfg,
    ChevronExp,
    ChevronOptions,
    ChevronResult,
)
from .form import ChevronInput, make_form

ChevronRun: TypeAlias = RunRecord[ChevronCfg, ChevronResult]


def _options(source: ChevronRun, env: SessionEnv) -> ChevronOptions:
    """Free the phase offset for flat-top drives, as Length Rabi does."""
    del env
    cfg = source.cfg
    return ChevronOptions(
        fit_phase=cfg is not None
        and any(
            isinstance(pulse.waveform, FlatTopWaveformCfg)
            for pulse in (cfg.gate.pulse_qubit1, cfg.gate.pulse_qubit2)
        )
    )


def _analyze(
    req: AnalyzeRequest[ChevronRun, ChevronOptions], *, plots: Plots
) -> ChevronAnalysis:
    """Analyze saved source cfg/counts, never the current Form or library."""
    return ChevronExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[ChevronRun, ChevronAnalysis],
) -> Sequence[WritebackItem]:
    """Propose the source gate and slot with a new frequency and length.

    Both pulses get the resonance frequency (MHz) and the length of one full turn
    (µs). Gains, phases and both local Z corrections stay. Missing Run/Load capture
    raises ValueError; a missing cfg, resonance or full turn returns no rows.
    """
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Chevron writeback requires captured parameters")
    cfg, answer = req.run_result.cfg, req.analyze_result
    if cfg is None or answer.resonance_mhz is None or answer.full_turn_us is None:
        return []
    return cz_gate_writeback_items(
        cfg.gate,
        parameters,
        description="CZ gate at the resonance, one full turn long",
        field_updates=(
            ("pulse_qubit1.freq", answer.resonance_mhz),
            ("pulse_qubit2.freq", answer.resonance_mhz),
            ("pulse_qubit1.waveform.length", answer.full_turn_us),
            ("pulse_qubit2.waveform.length", answer.full_turn_us),
        ),
    )


def run(inp: ChevronInput, *, context: RunContext) -> ChevronRun:
    """Run the settings the Form built and retain them with the counts."""
    if inp.cfg is None:
        raise ValueError("Chevron input must come from its Form")
    return RunRecord(cfg=inp.cfg, result=ChevronExp().run(inp.cfg, context=context))


def _summary_lines(source: ChevronRun) -> tuple[str, ...]:
    """Display the retained cfg's target state and shots per point."""
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Target {cfg.target_state}", f"Reps×Rounds {cfg.reps}×{cfg.rounds}")


DEFINITION = Adapter(
    spec=ChevronExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=_options,
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
