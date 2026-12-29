"""Readout and reset declarations shared by two-qubit experiments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Self, TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.analysis.shot_uncertainty import count_ratio_covariance
from zcu_tools.analysis.singleshot import correct_joint_counts, measured_count_weights
from zcu_tools.datafile import DataArray
from zcu_tools.experiment import BaseResult
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)
from zcu_tools.program.v2.modules import MuxHeraldResetCfg, MuxReadout, ResetCfg
from zcu_tools.program.v2.read_axes import Classify, ProductSums

# ADR-0093: select shot masking through the existing reset field.
MuxResetCfg: TypeAlias = Annotated[
    ResetCfg | MuxHeraldResetCfg, Field(discriminator="type")
]


class PairCountsResult(BaseResult):
    """Base for pair experiments storing Class counts with fixed protocol axes."""

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore counts, rejecting missing or extra protocol steps with ValueError."""
        result = super().load(data, **custom_fields)
        counts = data["Class counts"]
        if counts.dims is None:
            raise ValueError("Class counts requires explicit dimensions")
        # These protocol axes have no coordinate array to establish their length.
        protocol_sizes = {
            "Arm": 2,
            "Prepared Qubit1": 2,
            "Prepared Qubit2": 2,
            "Projection": 2,
            "Spectator preparation": 2,
            "Target": 2,
            "X mask": 4,
        }
        for name, length in zip(counts.dims, counts.values.shape, strict=True):
            required = protocol_sizes.get(name)
            if required is not None and length != required:
                raise ValueError(
                    f"Class counts {name} axis must have length {required}, got {length}"
                )
        return result


class PairStats(ProductSums):
    """Terminal counts with Qubit1 then Qubit2 class axes after the scan axes.

    Pass the reducer's sums and classes, or the array and labels from the same
    saved Run. q1 and q2 select named classes from their respective tone.
    """

    q1 = Classify("terminal", 0)
    q2 = Classify("terminal", 1)


class HeraldedPairStats(ProductSums):
    """Joint counts for the herald and final read, each in Qubit1, Qubit2 order.

    Pass the measured sums and their saved classes. The last scan dimension
    before the four class axes is the X mask in II, IX, XI, XX order.
    """

    h1 = Classify("herald", 0)
    h2 = Classify("herald", 1)
    q1 = Classify("terminal", 0)
    q2 = Classify("terminal", 1)


def heralded_fractions(
    stats: HeraldedPairStats, *, correct: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return fractions by start and the Qubit1 and Qubit2 scores for P(e) − P(g).

    Use the saved calibrations when requested and usable. Empty starts give NaN.
    """
    start = [(stats.h1, stats.q1), (stats.h2, stats.q2)]
    # Project the joint fractions together: a rounding residual at zero
    # contrast would turn an undefined Ramsey phase into a measurement.
    fractions, _ = estimate_population(stats.q1, stats.q2, start=start, correct=correct)
    first = np.zeros(stats.shape[-2:])
    second = np.zeros_like(first)
    first[stats.q1.labels.index("g")], first[stats.q1.labels.index("e")] = -1, 1
    second[:, stats.q2.labels.index("g")], second[:, stats.q2.labels.index("e")] = -1, 1
    return fractions, first, second


def merged_start_statistics(
    stats: HeraldedPairStats, weights: NDArray[np.float64], *, correct: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return four start totals and the covariance of K pooled quantities.

    weights[k, start, q1, q2] scores terminal outcomes for each state after
    the X mask. All shots of a state enter the denominator if any score there
    is nonzero. Use the saved tables only if all are usable. A nonpositive
    denominator or a mask with fewer than two shots gives NaN covariance.
    """
    counts = stats.count
    k = len(weights)
    numerators = np.zeros((k, *counts.shape[-5:]))
    denominators = np.zeros_like(numerators)
    used = np.any(weights, axis=(-2, -1))
    tables = [c.confusion for c in stats.classes if c.confusion is not None]
    corrected = correct and can_correct_readout(stats)
    chosen = correct_joint_counts(counts, tables) if corrected else counts
    # Sum matching mask cells before terminal classes, just as for the projections.
    grouped = np.zeros((*counts.shape[:-5], 4, *counts.shape[-2:]))
    herald1 = [stats.h1.labels.index(label) for label in ("g", "e")]
    herald2 = [stats.h2.labels.index(label) for label in ("g", "e")]
    for mask in range(4):
        for state in range(4):
            bit1, bit2 = divmod(state ^ mask, 2)
            h1, h2 = herald1[bit1], herald2[bit2]
            grouped[..., state, :, :] += chosen[..., mask, h1, h2, :, :]
            numerators[:, mask, h1, h2] = weights[:, state]
            denominators[:, mask, h1, h2] = used[:, state, None, None]
    if corrected:
        numerators = measured_count_weights(numerators, tables)
        denominators = measured_count_weights(denominators, tables)
    return grouped.sum(axis=(-2, -1)), count_ratio_covariance(
        counts.reshape(*counts.shape[:-4], -1),
        numerators.reshape(k, 4, -1),
        denominators.reshape(k, 4, -1),
    )


def unplayed_classes(readout: MuxReadout.Cfg) -> tuple[ReadoutClasses, ...]:
    """Snapshot the selected tones if Stop prevented any program compilation."""
    classes = []
    for tone in readout.tones:
        if tone.classifier is None:
            raise ValueError("RB readout requires a classifier")
        classes.append(ReadoutClasses.from_classifier(tone.classifier))
    return tuple(classes)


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
