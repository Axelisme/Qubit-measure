"""Wire readout-chain amplitude Rabi and its gain proposals to Measure."""

from dataclasses import replace
from pathlib import Path

from zcu_tools.cfg_model import DAC_FULL_SCALE_GAIN
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    ParameterWriteback,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.writeback_helpers import module_writeback

from .core import (
    ReadoutChainAmpRabiAnalysis,
    ReadoutChainAmpRabiCfg,
    ReadoutChainAmpRabiExp,
    ReadoutChainAmpRabiResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutChainAmpRabiCfg, ReadoutChainAmpRabiResult]


def _run(cfg: ReadoutChainAmpRabiCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutChainAmpRabiExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainAmpRabiAnalysis:
    return ReadoutChainAmpRabiExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainAmpRabiAnalysis],
) -> list[WritebackItem]:
    """Propose π and π/2 pulses, their slots, and π gain times source length.

    Omit any pulse with fitted gain above 1 and its slot. The gain-length
    product still uses the fitted π gain and notes if it exceeds full scale.
    """
    cfg = req.run_result.cfg
    if cfg is None:
        return []
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Amplitude Rabi writeback requires captured parameters")
    pulse = cfg.qub_pulse
    length = pulse.waveform.length
    if not isinstance(length, (int, float)):
        raise ValueError("Amplitude Rabi pi_product requires a scalar source length")

    result = req.analyze_result
    items: list[WritebackItem] = []
    for target, slot, value, description in (
        ("$qubit.pulses.pi_amp", "$qubit.module.x180", result.pi_gain, "Pi pulse"),
        ("$qubit.pulses.pi2_amp", "$qubit.module.x90", result.pi2_gain, "Pi/2 pulse"),
    ):
        if value.estimate > DAC_FULL_SCALE_GAIN:
            continue
        key = parameters.library_key(target)
        proposal = module_writeback(
            pulse,
            target=target,
            description=description,
            field_updates=(("gain", value.estimate),),
        )
        selected = value.stderr <= value.estimate
        note = result.status_text
        if not selected:
            note += "; standard error exceeds gain"
        items.append(
            replace(proposal, stderr=value.stderr, selected=selected, note=note)
        )
        items.append(
            ParameterWriteback(
                target_name=slot,
                description=f"{description} slot",
                proposed_value=key,
                stderr=value.stderr,
                selected=selected,
                note=note,
            )
        )

    pi = result.pi_gain
    selected = pi.stderr <= pi.estimate
    note = (
        result.status_text
        if selected
        else f"{result.status_text}; standard error exceeds gain"
    )
    if pi.estimate > DAC_FULL_SCALE_GAIN:
        note += "; Pi gain exceeds full scale"
    items.append(
        ParameterWriteback(
            target_name="$qubit.ext.pi_product",
            description="Pi pulse gain times length (a.u. * µs)",
            proposed_value=pi.estimate * length,
            stderr=pi.stderr * length,
            selected=selected,
            note=note,
        )
    )
    return items


DEFINITION = Adapter(
    spec=ReadoutChainAmpRabiExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
