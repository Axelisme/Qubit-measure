"""Estimate true class populations from the counts of classified readouts.

ProductSums holds what was measured. The functions here infer from it: they undo
the readout's misreads with the table saved next to the counts and propagate the
shot noise, so their results can lie slightly below 0 or above 1.
"""

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.shot_uncertainty import count_ratio_covariance
from zcu_tools.analysis.singleshot import correct_joint_counts, measured_count_weights
from zcu_tools.program.v2.read_axes import (
    ClassifiedReadout,
    Classify,
    ClassSelection,
    ProductSums,
)

logger = logging.getLogger(__name__)

_Start = Sequence[tuple[ClassifiedReadout, ClassifiedReadout]]


def can_correct_readout(stats: ProductSums) -> bool:
    """Tell whether misreads can be undone: every readout has a usable table.

    A missing table, one that cannot be inverted, or one that turns a measured
    point into a nonfinite value makes this False for the whole data set.
    """
    return _corrected_counts(stats) is not None


def estimate_population(
    *where: ClassSelection | ClassifiedReadout,
    start: _Start | None = None,
    correct: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the fraction of shots that satisfy every condition, and its error.

    Give conditions such as s.state.e, or s.q1.e, s.q2.g for both at once. The
    two results have the shape of the scan axes. A whole readout such as s.state
    stands for each of its classes and adds one final axis, ordered like its
    labels; several whole readouts add one axis each, in the order given.

    With start=[(s.h1, s.q1), (s.h2, s.q2)], declare all heralds first,
    then all terminal reads in matching order. The last scan axis is the X
    mask (II, IX, XI, XX). It becomes the state after applying X to the
    herald (gg, ge, eg, ee), before any output classes. For one qubit the
    masks are I, X and states g, e. Only g/e heralds count; all terminal
    classes enter the denominator. A nonpositive group total gives NaN.

    Misreads are undone with the tables stored in the data. If they cannot be
    (see can_correct_readout) or correct is False, the measured fractions are
    returned; a table that exists but is unusable logs one warning. The error is
    the standard error from the shot counts, with the tables taken as exact. A
    point is NaN without shots, and its error also with fewer than two shots.

    Different data, repeated readouts, incomplete or misordered start pairs,
    a wrong mask width or a herald condition with start raise ValueError.
    Numbers instead of conditions raise TypeError.
    """
    stats = _common_source(where)
    if start is not None:
        _validate_start(stats, start, where)
    counts = stats.count
    corrected = _correction(stats, enabled=correct)
    weights, output_shape = _class_weights(stats, where)
    if start is not None:
        fractions, covariance = _by_start(stats, start, weights, corrected)
        shape = (*fractions.shape[:-1], *output_shape)
        errors = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
        return fractions.reshape(shape), errors.reshape(shape)
    class_axes = tuple(range(-len(stats.classes), 0))
    shots = counts.sum(axis=class_axes)
    shots = np.where(shots > 0, shots, np.nan)
    chosen = counts if corrected is None else corrected
    values = np.tensordot(chosen, weights, axes=(class_axes, class_axes))

    shape = (*shots.shape, *output_shape)
    covariance = _population_covariance(stats, weights, corrected=corrected is not None)
    sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    return (values / shots[..., None]).reshape(shape), sem.reshape(shape)


def estimate_covariance(
    a: ClassSelection | ClassifiedReadout,
    b: ClassSelection | ClassifiedReadout,
    *,
    start: _Start | None = None,
    correct: bool = True,
) -> NDArray[np.float64]:
    """Return the shot covariance of two population estimates on the same data.

    Pass conditions such as s.q1.e and s.q1.g, or a whole readout such as s.q1
    for all of its classes. The output has the scan shape, then one axis for
    each whole readout in argument order, with classes in label order.

    Uses the saved readout tables and the same all-or-none correction and
    warnings as estimate_population. With start, the X mask axis becomes a
    start axis as above; covariance is within each state, not between states.
    NaN means a nonpositive group total or fewer than two shots per mask. Different
    data sources or invalid start combinations raise ValueError as in
    estimate_population; non-condition arguments raise TypeError.
    """
    stats = _common_source((a, b))
    if start is not None:
        _validate_start(stats, start, (a, b))
    a_weights, a_shape = _class_weights(stats, (a,))
    b_weights, b_shape = _class_weights(stats, (b,))
    corrected = _correction(stats, enabled=correct)
    weights = np.concatenate((a_weights, b_weights))
    if start is None:
        covariance = _population_covariance(
            stats, weights, corrected=corrected is not None
        )
    else:
        _, covariance = _by_start(stats, start, weights, corrected)
    return covariance[..., : len(a_weights), len(a_weights) :].reshape(
        (*covariance.shape[:-2], *a_shape, *b_shape)
    )


def _validate_start(
    stats: ProductSums,
    start: _Start,
    where: tuple[ClassSelection | ClassifiedReadout, ...],
) -> None:
    axes = [axis for axis in stats.axes if isinstance(axis, Classify)]
    if not start or 2 * len(start) != len(axes):
        raise ValueError("start needs one (herald, terminal) pair for every qubit")
    heralds, terminals = zip(*start, strict=True)
    for read, axis in zip((*heralds, *terminals), axes, strict=True):
        if not isinstance(read, ClassifiedReadout):
            raise TypeError("give whole readouts, not class selections, in start")
        if read.source is not stats or read.axis is not axis:
            raise ValueError(
                "give heralds then terminals in declaration order on the same data"
            )
    if any(item.axis is h.axis for item in where for h in heralds):
        raise ValueError("a herald already groups the shots; select a terminal result")
    scan = stats.shape[: -len(axes)]
    if not scan or scan[-1] != 2 ** len(start):
        raise ValueError(f"expected a final X mask axis of length {2 ** len(start)}")


def _by_start(
    stats: ProductSums,
    start: _Start,
    weights: NDArray[np.float64],
    corrected: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute fractions and their within-state covariance across independent masks."""
    n = len(start)
    masks = 2**n
    scan = stats.shape[: -2 * n - 1]
    measured = stats.count.reshape(*scan, masks, -1)
    chosen = stats.count if corrected is None else corrected
    # The selection is constant across heralds. Sum like terminal cells first,
    # so the same terminal distribution normalizes identically for every start.
    terminal = weights[(slice(None), *(0,) * n)].reshape(len(weights), -1)
    tables = [c.confusion for c in stats.classes if c.confusion is not None]
    fractions, covariances = [], []
    for state in range(masks):
        group = np.zeros((masks, *weights.shape[1:]))
        cells = []
        for mask in range(masks):
            # The first qubit is the high bit in both the state and the X mask.
            bits = np.unravel_index(state ^ mask, (2,) * n)
            columns = tuple(
                herald.labels.index("e" if bit else "g")
                for (herald, _), bit in zip(start, bits, strict=True)
            )
            group[mask, *columns] = 1
            cells.append(chosen[(..., mask, *columns, *(slice(None),) * n)])
        numerators = weights[:, None] * group
        flat = numerators.reshape(len(weights), masks, -1)
        pooled = np.stack(cells, axis=0).sum(axis=0).reshape(*scan, terminal.shape[-1])
        totals = pooled.sum(axis=-1)
        values = np.einsum("...c,kc->...k", pooled, terminal)
        fractions.append(values / np.where(totals > 0, totals, np.nan)[..., None])
        if corrected is not None:
            flat = measured_count_weights(numerators, tables).reshape(flat.shape)
            group = measured_count_weights(group, tables)
        denominators = np.broadcast_to(group.reshape(masks, -1), flat.shape)
        covariances.append(count_ratio_covariance(measured, flat, denominators))
    return np.stack(fractions, axis=-2), np.stack(covariances, axis=-3)


def _population_covariance(
    stats: ProductSums, weights: NDArray[np.float64], *, corrected: bool
) -> NDArray[np.float64]:
    # A corrected fraction is a weighted sum of the counts actually measured.
    if corrected:
        tables = [
            item.confusion for item in stats.classes if item.confusion is not None
        ]
        weights = measured_count_weights(weights, tables)
    flat = weights.reshape(len(weights), 1, -1)
    scan_shape = stats.count.shape[: -len(stats.classes)]
    return count_ratio_covariance(
        stats.count.reshape(*scan_shape, 1, flat.shape[-1]), flat, np.ones_like(flat)
    )


def _correction(stats: ProductSums, *, enabled: bool) -> NDArray[np.float64] | None:
    if not enabled:
        return None
    corrected = _corrected_counts(stats)
    if corrected is None:
        tables = [c.confusion for c in stats.classes if c.confusion is not None]
        # A missing table prevents a joint solve but must not hide a singular one.
        if len(tables) == len(stats.classes) or any(
            np.linalg.slogdet(table)[0] == 0 for table in tables
        ):
            logger.warning(
                "Readout correction: skipping correction; unusable confusion matrix"
            )
    return corrected


def _common_source(where: tuple[object, ...]) -> ProductSums:
    sources: list[ProductSums] = []
    for item in where:
        if not isinstance(item, (ClassSelection, ClassifiedReadout)):
            raise TypeError(
                f"expected conditions such as s.q1.e, got {type(item).__name__}"
            )
        sources.append(item.source)
    if not sources:
        raise TypeError("give at least one condition, such as s.q1.e")
    if any(source is not sources[0] for source in sources):
        raise ValueError("all conditions must come from the same data")
    return sources[0]


def _corrected_counts(stats: ProductSums) -> NDArray[np.float64] | None:
    counts = stats.count
    tables = [item.confusion for item in stats.classes if item.confusion is not None]
    if len(tables) != len(stats.classes):
        return None
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            corrected = correct_joint_counts(counts, tables)
    except np.linalg.LinAlgError:
        return None
    if (np.isfinite(counts) & ~np.isfinite(corrected)).any():
        return None
    return corrected


def _class_weights(
    stats: ProductSums, where: tuple[ClassSelection | ClassifiedReadout, ...]
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Mark the counted cells of each requested fraction.

    Return weights (fraction, *classes) and the shape that the fraction axis
    stands for: one length per whole readout, in the order of where.
    """
    axes = [axis for axis in stats.axes if isinstance(axis, Classify)]
    positions = [
        next(index for index, axis in enumerate(axes) if axis is item.axis)
        for item in where
    ]
    if len(set(positions)) != len(positions):
        raise ValueError("a readout is given more than once")
    # Every readout contributes rows of class weights; the outer product joins them.
    rows = [np.ones((1, len(item.labels))) for item in stats.classes]
    output_shape: list[int] = []
    for position, item in zip(positions, where, strict=True):
        labels = stats.classes[position].labels
        if isinstance(item, ClassSelection):
            rows[position] = np.eye(len(labels))[[labels.index(item.label)]]
        else:
            rows[position] = np.eye(len(labels))
            output_shape.append(len(labels))
    weights = np.ones(())
    for row in rows:
        weights = np.multiply.outer(weights, row)
    # Now (rows, classes) alternate per readout; put the requested rows first.
    count = len(rows)
    others = [index for index in range(count) if index not in positions]
    order = [2 * index for index in (*positions, *others)]
    weights = weights.transpose(*order, *(2 * index + 1 for index in range(count)))
    class_shape = tuple(len(item.labels) for item in stats.classes)
    return weights.reshape(-1, *class_shape), tuple(output_shape)
