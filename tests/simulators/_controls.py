"""Microwave controls for environment tests with prescribed evolution answers."""

from zcu_tools.program.v2.modules.pulse import Pulse, PulseCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg


def interval_drive(channel: int) -> Pulse:
    """Declare a nonempty drive so routing must continue the controlled span."""
    return PulseCfg(
        ch=channel,
        nqz=1,
        freq=1000,
        gain=0.001,
        waveform=ConstWaveformCfg(length=0.008),
    ).build(f"interval_mw{channel}")
