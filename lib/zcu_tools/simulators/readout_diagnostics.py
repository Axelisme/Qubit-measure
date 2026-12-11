"""Assemble acquire-ordered physical readout inputs for ADC diagnostics."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import (
    ReadoutBatch,
    ReadoutEvent,
    ReadoutPulse,
    warn_residual_photons,
)
from zcu_tools.simulators.readout_plan import ProjectiveRead


def warn_acquire_residual_photons(
    observed: ReadoutBatch,
    templates: Iterable[
        tuple[
            NDArray[np.int64],
            tuple[tuple[ProjectiveRead, ...], ...],
            tuple[tuple[ReadoutPulse, ...], ...],
        ]
    ],
    *,
    points: NDArray[np.int64] | None = None,
) -> None:
    """Diagnose the physical readout line once, independent of its receivers.

    observed gives the line model and one receiver's grids in request order.
    Each template supplies its request row indices, then per-row projective
    reads and terminal owner pulses from ReadoutPartition. Their pulse phases
    are local to a zero-GHz reference. The templates partition the request.
    Use the owner pulses even when receiver windows omit events, add earlier
    members, or select only some carriers. Borrow the grids for ReadoutBatch's
    event layout; the diagnostic does not sample them. points maps request rows
    to acquire point IDs, with None using the request's own indices.
    """
    if len(observed.events[0]) == 1:
        return
    events = list(observed.events[i] for i in observed.content_index)
    reference = observed.model.reference_frequency_ghz
    for rows, projective, terminal in templates:
        for row, reads, last in zip(rows, projective, terminal, strict=True):
            owner_blocks = (*(read.pulses for read in reads), last)
            events[row] = tuple(
                ReadoutEvent(
                    tuple(
                        replace(
                            pulse,
                            phase_rad=pulse.phase_rad
                            + 2 * np.pi * reference * pulse.start_ns,
                        )
                        for pulse in block
                    ),
                    event.grids,
                )
                for block, event in zip(owner_blocks, events[row], strict=True)
            )
    diagnostic = ReadoutBatch(
        observed.model, tuple(events), np.arange(len(events), dtype=np.int64)
    )
    warn_residual_photons(diagnostic, points=points)
