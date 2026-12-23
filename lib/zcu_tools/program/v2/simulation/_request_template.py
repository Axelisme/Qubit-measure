"""Keep one Program's decoded request while its compiled inputs are unchanged."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from qick.asm_v2 import AveragerProgramV2, QickParam

from zcu_tools.simulate.boundary import AcquireRequest, AcquisitionMode

from ..ir import CompiledStream
from ..table_param import TableParam

_WAVE_WORDS = ("freq", "phase", "env", "gain", "length", "conf")


@dataclass(frozen=True)
class CompiledInputs:
    """Everything the compiled request builder reads, detached from the Program.

    Compare two snapshots with ==. Equal snapshots decode to equal requests,
    apart from the sampling identity, which is not an input here.

    stream: logical instructions and markers of the current compile.
    values: nested tuples of the remaining program, board and acquire values.
    """

    stream: CompiledStream
    values: object


def compiled_inputs(
    prog: AveragerProgramV2,
    stream: CompiledStream,
    mode: AcquisitionMode,
    routes: tuple[tuple[int, int], ...],
) -> CompiledInputs:
    """Snapshot a compiled Program, its board, the SoC routes and acquire mode.

    When build_compiled_request reads another Program value, add it here.
    QICK errors from incomplete pulse parameters propagate.
    """
    scratch = prog.reg_dict.get("scratch")
    values = _detached(
        (
            mode,
            routes,
            prog.loop_dict,
            prog.loop_dims,
            prog.avg_level,
            prog.gen_chs,
            _readout_declarations(prog),
            # QICK also reads generators the Program did not declare.
            prog.soccfg.get_cfg(),
            [[wave[word] for word in _WAVE_WORDS] for wave in prog.waves],
            prog.compile_datamem(),
            prog.envelopes,
            _readout_references(prog),
            prog.final_delay,
            # Framework programs own the relax time; native ones use final_delay.
            vars(prog).get("relax_delay"),
            prog.ABSOLUTE_FREQS,
            prog.FLIP_DOWNCONVERSION,
            None if scratch is None else scratch.full_addr(),
        )
    )
    return CompiledInputs(stream, values)


def _readout_declarations(prog: AveragerProgramV2) -> list[object]:
    """List ADC declarations without the values QICK derives from them.

    Each acquire writes the resolved frequency words of a static ADC back into
    its ro_config. Only the phase there is declared; the builder derives the rest.
    """
    return [
        (
            ch,
            {key: value for key, value in config.items() if key != "ro_config"},
            config.get("ro_config", {}).get("phase_rounded"),
        )
        for ch, config in prog.ro_chs.items()
    ]


def _readout_references(prog: AveragerProgramV2) -> list[object]:
    """List each named ADC pulse's wave addresses and physical frequency."""
    return [
        (
            [prog.wave2idx[wave] for wave in prog.list_pulse_waveforms(name)],
            pulse.params.get("gen_ch"),
            prog.get_pulse_param(name, "freq"),
        )
        for name, pulse in prog.pulses.items()
        if pulse.ro_chs and "freq" in prog.list_pulse_params(name)
    ]


def _detached(value: object) -> object:
    """Copy nested values into immutable ones that compare by content."""
    match value:
        case None | bool() | int() | float() | str() | bytes() | np.generic():
            return value
        case dict():
            # Loop order is meaningful, so keep item order.
            return tuple((key, _detached(item)) for key, item in value.items())
        case list() | tuple():
            return tuple(_detached(item) for item in value)
        case np.ndarray():
            detached: object = (value.dtype.str, value.shape, value.tobytes())
        case TableParam():
            detached = (value.loop, value.values)
        case QickParam():
            detached = (value.start, _detached(value.spans))
        case _:
            # An unknown type cannot be proven unchanged. This never equals another.
            detached = object()
    return detached


@dataclass(frozen=True)
class RequestTemplate:
    """One decoded request shared by later acquires with equal inputs.

    It holds no Program, result, cancellation query or environment state.

    inputs: snapshot taken before request was decoded.
    request: decoded controls. Its sampling identity belongs to the first
        acquire; use bind for the current one.
    """

    inputs: CompiledInputs
    request: AcquireRequest

    def __post_init__(self) -> None:
        """Make the shared control arrays read-only."""
        for template in self.request.templates:
            for record in (template, *template.events, *template.readouts):
                for value in vars(record).values():
                    if isinstance(value, np.ndarray):
                        value.setflags(write=False)

    def bind(self, root_seed: int, sequence: int, rng_version: str) -> AcquireRequest:
        """Return a validated request for one acquire's sampling identity."""
        return replace(
            self.request,
            root_seed=root_seed,
            sequence=sequence,
            rng_version=rng_version,
        )
