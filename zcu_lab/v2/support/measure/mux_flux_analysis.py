"""Guesses and calibration proposals shared by the four mux flux maps.

Each core draws its own map and finds the lines. This module only connects one
tone to the qubit and flux device that its Run captured.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from zcu_tools.analysis.fluxdep.line_state import fold_initial_lines
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.core.element import ElementIdentity
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    AnalyzeRequest,
    SessionEnv,
    WritebackItem,
    WritebackRequest,
)

from zcu_lab.v2.support.flux_alignment import MuxFluxLines, MuxFluxOptions
from zcu_lab.v2.support.measure.ctx_helpers import (
    flux_pick_initial_points,
    recorded_parameters,
)
from zcu_lab.v2.support.measure.mux_results import captured_qubits
from zcu_lab.v2.support.measure.writeback_helpers import fluxdep_writeback_items
from zcu_lab.v2.support.mux_flux import (
    MuxFluxResult,
    completed_tone_map,
    validate_flux_result,
)


@dataclass(frozen=True)
class ScannedTone:
    """The qubit name of one cfg tone and the flux device its map scanned."""

    qubit: str
    device: str


def mux_flux_options[C: ConfigBase](
    source: RunRecord[C, MuxFluxResult], env: SessionEnv
) -> MuxFluxOptions:
    """Start with the first acquired tone and blank guesses.

    The guesses stay blank because the panel cannot refill them when the operator
    changes Tone. Raise ValueError for a malformed result.
    """
    del env
    validate_flux_result(source.result)
    return MuxFluxOptions(tone=int(source.result.tone_indices[0]))


def fill_mux_flux_guesses[C: ConfigBase](
    req: AnalyzeRequest[RunRecord[C, MuxFluxResult], MuxFluxOptions],
    tones: Sequence[ScannedTone] | None,
) -> MuxFluxOptions:
    """Return the options with each blank guess taken from the Run's calibration.

    tones lists every cfg tone in original order, or None without cfg. The
    calibrated pair moves by whole periods to lie near the center of the tone's
    completed biases; typed guesses stay as they are. Without cfg, recorded
    parameters or calibration a blank guess stays blank. Raise ValueError for a tone that was
    not acquired, or if tones do not match the captured qubits.
    """
    options = req.analyze_params
    biases = completed_tone_map(req.run_result.result, options.tone).biases
    if tones is None:
        return options
    captured_qubits(recorded_parameters(req.parameters), [tone.qubit for tone in tones])
    tone = tones[options.tone]
    points = flux_pick_initial_points(
        req.parameters,
        tone.device,
        RunMetadataContent(req.run_result.metadata).device_snapshot,
        component=tone.qubit,
    )
    if points is None:
        return options
    half, integer = fold_initial_lines(biases, points.half, points.integer)
    return replace(
        options,
        integer_guess=integer
        if options.integer_guess is None
        else options.integer_guess,
        half_guess=half if options.half_guess is None else options.half_guess,
    )


def mux_flux_writeback_items[C: ConfigBase](
    req: WritebackRequest[RunRecord[C, MuxFluxResult], MuxFluxLines],
    tones: Sequence[ScannedTone] | None,
) -> list[WritebackItem]:
    """Propose the analyzed tone's calibration from this Run's capture only.

    tones lists every cfg tone in original order, or None without cfg. The three
    proposals and their errors are those of fluxdep_writeback_items. Without cfg,
    lines or recorded parameters there are none. Raise ValueError if the tone no longer names
    the analyzed qubit.
    """
    if tones is None:
        return []
    found = req.analyze_result
    qubits = captured_qubits(
        recorded_parameters(req.ctx.parameters), [tone.qubit for tone in tones]
    )
    if qubits is None:
        return []
    qubit = qubits[found.tone]
    if qubit != found.qubit:
        raise ValueError(
            f"Tone {found.tone} is {qubit!r} in the Run capture, not {found.qubit!r}"
        )
    return fluxdep_writeback_items(
        req,
        qubit=qubit,
        device_name=tones[found.tone].device,
        element=ElementIdentity(index=found.tone, name=qubit),
    )
