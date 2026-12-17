"""Wire readout-chain length Rabi and its duration proposals to Measure."""

from dataclasses import replace
from pathlib import Path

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
from zcu_lab.v2.support.readout_chain_report import FittedValueReport

from .core import (
    ReadoutChainLenRabiAnalysis,
    ReadoutChainLenRabiCfg,
    ReadoutChainLenRabiExp,
    ReadoutChainLenRabiResult,
)
from .form import make_form

type _Run = RunRecord[ReadoutChainLenRabiCfg, ReadoutChainLenRabiResult]


def _run(cfg: ReadoutChainLenRabiCfg, *, context: RunContext) -> _Run:
    return RunRecord(cfg=cfg, result=ReadoutChainLenRabiExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[_Run, None], *, plots: Plots
) -> ReadoutChainLenRabiAnalysis:
    return ReadoutChainLenRabiExp().analyze(
        req.run_result, req.analyze_params, plots=plots
    )


def _summary_lines(source: _Run) -> tuple[str, ...]:
    cfg = source.cfg
    return () if cfg is None else (f"Reps × Rounds: {cfg.reps} × {cfg.rounds}",)


def _writeback(
    req: WritebackRequest[_Run, ReadoutChainLenRabiAnalysis],
) -> list[WritebackItem]:
    """Propose Rabi frequency and, with the source cfg, both pulses and their slots."""
    result = req.analyze_result
    frequency = result.rabi_freq_mhz
    selected = frequency.stderr <= frequency.estimate
    items: list[WritebackItem] = [
        ParameterWriteback(
            target_name="$qubit.ext.rabi_freq",
            description="Rabi oscillation frequency (MHz)",
            proposed_value=frequency.estimate,
            stderr=frequency.stderr,
            selected=selected,
            note=(
                result.status_text
                if selected
                else f"{result.status_text}; standard error exceeds frequency"
            ),
        ),
    ]
    cfg = req.run_result.cfg
    if cfg is None:
        return items
    parameters = req.ctx.parameters
    if parameters is None:
        raise ValueError("Length Rabi writeback requires captured parameters")
    pulse = cfg.qub_pulse
    gain = pulse.gain
    if not isinstance(gain, (int, float)):
        raise ValueError("Length Rabi pi_product requires a scalar source gain")

    for target, slot, value, description in (
        ("$qubit.pulses.pi_len", "$qubit.module.x180", result.pi_len_us, "Pi pulse"),
        ("$qubit.pulses.pi2_len", "$qubit.module.x90", result.pi2_len_us, "Pi/2 pulse"),
    ):
        key = parameters.library_key(target)
        proposal = module_writeback(
            pulse,
            target=target,
            description=description,
            field_updates=(("waveform.length", value.estimate),),
        )
        selected, note = _length_review(value, result.status_text)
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

    pi = result.pi_len_us
    selected, note = _length_review(pi, result.status_text)
    items.append(
        ParameterWriteback(
            target_name="$qubit.ext.pi_product",
            description="Pi pulse gain times length (a.u. * µs)",
            proposed_value=gain * pi.estimate,
            stderr=abs(gain) * pi.stderr,
            selected=selected,
            note=note,
        )
    )
    return items


def _length_review(value: FittedValueReport, status: str) -> tuple[bool, str]:
    if value.stderr > value.estimate:
        return False, f"{status}; standard error exceeds length"
    return True, status


DEFINITION = Adapter(
    spec=ReadoutChainLenRabiExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(
        markdown=Path(__file__).with_name("guide.md"),
        schematic=Path(__file__).with_name("schematic.png"),
    ),
    analysis=Analysis(fn=_analyze, writeback=_writeback, summary_lines=_summary_lines),
)
