"""Native mapping for common requested delay and fixed per-tone applied detunes."""

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Axis, Variable
from zcu_tools.experiment import (
    RunSpec,
)

from .mux_coherence import MuxCoherenceResult


def coherence_run_spec[T: ConfigBase](
    cfg_type: type[T], *, tag: str
) -> RunSpec[MuxCoherenceResult, T]:
    """Map Ramsey/Echo shot statistics and fixed applied detunes.

    cfg_type restores the full leaf cfg; tag identifies Ramsey or Echo. Memory
    uses us/MHz, disk uses seconds/Hz. The IQ and moments axes use requested
    delay, never reconstructed from current cfg. Applied detunes align with
    the saved IQ tone order and may be unknown. Labber exports only the mean
    IQ. No I/O occurs. Invalid declarations or loaded arrays raise ValueError.
    """

    def labber_coherence(result: MuxCoherenceResult) -> dict[str, Variable]:
        axes = (
            Axis("Tone", "", result.tone_indices),
            Axis("Requested delay", "s", result.times * 1e-6),
        )
        return {"signals": Variable(result.signals, axes, "a.u.")}

    return RunSpec(
        tag=tag,
        result_type=MuxCoherenceResult,
        cfg_type=cfg_type,
        cfg_schema_version="4.0",
        labber_layout="independent",
        labber_builder=labber_coherence,
    )
