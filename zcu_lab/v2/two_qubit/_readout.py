"""Readout and reset declarations shared by two-qubit experiments."""

from __future__ import annotations

from typing import Annotated, TypeAlias

from pydantic import Field
from zcu_tools.program.v2.modules import MuxHeraldResetCfg, MuxReadout, ResetCfg

# ADR-0093: select shot masking through the existing reset field.
MuxResetCfg: TypeAlias = Annotated[
    ResetCfg | MuxHeraldResetCfg, Field(discriminator="type")
]


def select_pair_tones(
    readout: MuxReadout.Cfg,
    reset: MuxResetCfg | None,
    qubit1_tone: int,
    qubit2_tone: int,
) -> tuple[MuxReadout.Cfg, MuxResetCfg | None]:
    """Keep only the two qubits' tones in the readout and in a mux herald reset.

    qubit1_tone and qubit2_tone are zero-based positions in the full readout.
    In both returned cfgs, position 0 is Qubit1 and position 1 is Qubit2; the
    herald conditions follow their own tones. An ordinary or missing reset is
    returned as given. A herald condition on a third tone raises ValueError.
    The inputs are unchanged.
    """
    positions = [qubit1_tone, qubit2_tone]
    if isinstance(reset, MuxHeraldResetCfg):
        reset = reset.select_tones(positions)
    pair = readout.with_updates(tones=[readout.tones[index] for index in positions])
    return pair, reset
