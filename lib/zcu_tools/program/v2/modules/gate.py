"""Native CZ gate playback; the sequence, not the gate, owns qubit frames."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

from qick.asm_v2 import QickParam

from zcu_tools.cfg_model import CZGatePlaybackFields

from .base import AbsModuleCfg, Module
from .pulse import Pulse, PulseCfg
from .waveform import ArbWaveformCfg

if TYPE_CHECKING:
    from ..timeline import TimelineProgramV2


def _length_when_present(pulse: PulseCfg) -> float | QickParam | None:
    waveform = pulse.waveform
    if isinstance(waveform, ArbWaveformCfg) and not Path(waveform.path).exists():
        # Retain historical cfg for analysis; playback still requires the asset.
        return None
    return waveform.length


class CZGateCfg(CZGatePlaybackFields[PulseCfg], AbsModuleCfg):
    """Named CZ qubit positions, two native PulseCfgs and optional correction degrees.

    For a persisted gate, use ModuleCfgFactory.from_core to translate its
    validated pair and resolve any waveform paths before constructing CZGate.
    Construction requires finite scalar pulse knobs and matching carrier
    frequencies, pre-delays and positive envelope lengths. A missing file-backed
    arb defers its length check so a saved cfg can still be analyzed, but it
    cannot play without the asset. Set sweeps after construction with set_param.
    Post-delays may differ; corrections are metadata for the calling sequence.
    """

    def model_post_init(self, context: object) -> None:
        """Validate both pulses, checking available envelope lengths."""
        del context
        self.validate_pair(_length_when_present)

    def build(self, name: str) -> CZGate:
        """Capture this native cfg as a named module ready for declaration and emission."""
        return CZGate(name, self)


class CZGate(Module):
    """Play two aligned drive lines without applying virtual Z corrections."""

    Cfg: TypeAlias = CZGateCfg

    def __init__(self, name: str, cfg: CZGateCfg) -> None:
        """Capture independent pulses from cfg; name labels the program declaration."""
        self.name = name
        self._first = Pulse(f"{name}_qubit1", cfg.pulse_qubit1)
        self._second = Pulse(f"{name}_qubit2", cfg.pulse_qubit2)

    def declare(self, prog: TimelineProgramV2) -> None:
        """Declare both drive pulses on prog."""
        self._first.declare(prog)
        self._second.declare(prog)

    def lower(
        self, prog: TimelineProgramV2, *, timeline: str | None, tag: str | None
    ) -> None:
        """Play from one origin and join the two actual ends including child post-delays.

        timeline selects the origin and the timeline to advance; None uses
        default. tag identifies the first line's pulse start.
        """
        timeline = timeline if timeline is not None else "default"
        first = prog.emission_name("cz_first")
        second = prog.emission_name("cz_second")
        with prog.reference_guard(timeline):
            prog.fork(timeline, into=[first, second])
            self._first.lower(prog, timeline=first, tag=tag)
            self._second.lower(prog, timeline=second, tag=None)
            prog.join(first, second, into=timeline)
