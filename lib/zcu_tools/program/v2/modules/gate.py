"""Native CZ gate playback; the sequence, not the gate, owns qubit frames."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

from zcu_tools.cfg_model import CZGatePlaybackFields

from .base import AbsModuleCfg, Module
from .pulse import Pulse, PulseCfg

if TYPE_CHECKING:
    from ..timeline import TimelineProgramV2


class CZGateCfg(CZGatePlaybackFields[PulseCfg], AbsModuleCfg):
    """Named CZ qubit positions, two native PulseCfgs and optional correction degrees.

    For a persisted gate, use ModuleCfgFactory.from_core to translate its
    validated pair and resolve any waveform paths before constructing CZGate.
    Corrections remain metadata for the calling sequence.
    """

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
