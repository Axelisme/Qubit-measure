"""Snapshot the values a decoded request depends on, to tell when to decode again."""

from __future__ import annotations

import numpy as np
from qick.asm_v2 import AveragerProgramV2, QickParam

from zcu_tools.simulate.boundary import AcquisitionMode

from ..ir import CompiledStream
from ..table_param import TableParam
from ._compiled_state import named_readouts

_WAVE_WORDS = ("freq", "phase", "env", "gain", "length", "conf")


def compiled_inputs(
    prog: AveragerProgramV2,
    stream: CompiledStream,
    mode: AcquisitionMode,
    routes: tuple[tuple[int, int], ...],
) -> tuple[object, ...]:
    """Snapshot everything build_compiled_request reads, detached from the Program.

    prog is compiled and stream is its compiled stream; mode and routes belong
    to the coming acquire. Compare two snapshots with ==. Equal snapshots decode
    to equal requests, apart from the sampling identity, which is not included.
    QICK errors from incomplete pulse parameters propagate.
    """
    scratch = prog.reg_dict.get("scratch")
    values = (
        mode,
        routes,
        prog.loop_dict,
        prog.loop_dims,
        prog.avg_level,
        prog.gen_chs,
        _readout_declarations(prog),
        # The whole board: QICK also reads generators the Program did not declare.
        prog.soccfg.get_cfg(),
        prog.tproccfg,
        [[wave[word] for word in _WAVE_WORDS] for wave in prog.waves],
        prog.compile_datamem(),
        prog.envelopes,
        list(named_readouts(prog)),
        # Only framework programs have relax_delay. The builder picks which of
        # the two applies, so compare both.
        prog.final_delay,
        getattr(prog, "relax_delay", None),
        prog.ABSOLUTE_FREQS,
        prog.FLIP_DOWNCONVERSION,
        None if scratch is None else scratch.full_addr(),
    )
    return stream, *map(_detached, values)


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
