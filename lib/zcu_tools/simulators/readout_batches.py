"""Combine planned ADC contents in request point order before sampling."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import ReadoutBatch, ReadoutEvent


def assemble_readout_batch(
    templates: tuple[tuple[NDArray[np.int64], ReadoutBatch], ...],
    point_count: int,
    *,
    include_traces: bool = False,
) -> ReadoutBatch:
    """Combine one ADC's template batches before computing any responses.

    templates is nonempty. Each (points, batch) maps its local points to unique
    flattened request points; together they cover [0, point_count). Batches
    share the ADC receiver, physical model and event layout but may use different
    rotating references. Rephase their pulses to the first batch's reference,
    leaving absolute ADC grids and each content's output-column order unchanged.
    include_traces selects conditional traces on the result. Incompatible event
    or column layouts raise ValueError from ReadoutBatch. No response is solved.
    """
    model = templates[0][1].model
    events = []
    orders = []
    content_index = np.empty(point_count, dtype=np.int64)
    for points, batch in templates:
        content_index[points] = len(events) + batch.content_index
        reference_shift = (
            model.reference_frequency_ghz - batch.model.reference_frequency_ghz
        )
        if reference_shift:
            events.extend(_shift_readout_reference(batch, reference_shift))
        else:
            events.extend(batch.events)
        orders.append(batch.column_order)
    return ReadoutBatch(
        model,
        tuple(events),
        content_index,
        include_traces,
        output_order=np.concatenate(orders),
    )


def _shift_readout_reference(
    batch: ReadoutBatch, shift_ghz: float
) -> tuple[tuple[ReadoutEvent, ...], ...]:
    """Preserve common-origin phases when changing the pulse-local frame."""
    omega = 2 * np.pi * shift_ghz
    return tuple(
        tuple(
            replace(
                event,
                pulses=tuple(
                    replace(pulse, phase_rad=pulse.phase_rad + omega * pulse.start_ns)
                    for pulse in event.pulses
                ),
            )
            for event in content
        )
        for content in batch.events
    )
