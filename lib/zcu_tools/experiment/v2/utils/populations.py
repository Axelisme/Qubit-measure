"""Estimate true class populations from the counts of classified readouts.

ProductSums holds what was measured. The functions here infer from it: they undo
the readout's misreads with the table saved next to the counts and propagate the
shot noise, so their results can lie slightly below 0 or above 1.
"""

import logging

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


def can_correct_readout(stats: ProductSums) -> bool:
    """Tell whether misreads can be undone: every readout has a usable table.

    A missing table, one that cannot be inverted, or one that turns a measured
    point into a nonfinite value makes this False for the whole data set.
    """
    return _corrected_counts(stats) is not None


def estimate_population(
    *where: ClassSelection | ClassifiedReadout, correct: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the fraction of shots that satisfy every condition, and its error.

    Give conditions such as s.state.e, or s.q1.e, s.q2.g for both at once. The
    two results have the shape of the scan axes. A whole readout such as s.state
    stands for each of its classes and adds one final axis, ordered like its
    labels; several whole readouts add one axis each, in the order given.

    Misreads are undone with the tables stored in the data. If they cannot be
    (see can_correct_readout) or correct is False, the measured fractions are
    returned; a table that exists but is unusable logs one warning. The error is
    the standard error from the shot counts, with the tables taken as exact. A
    point is NaN without shots, and its error also with fewer than two shots.

    Conditions from different data, or two on the same readout, raise
    ValueError. Numbers instead of conditions raise TypeError.
    """
    stats = _common_source(where)
    counts = stats.count
    corrected = _correction(stats, enabled=correct)
    weights, output_shape = _class_weights(stats, where)
    class_axes = tuple(range(-len(stats.classes), 0))
    shots = counts.sum(axis=class_axes)
    shots = np.where(shots > 0, shots, np.nan)
    chosen = counts if corrected is None else corrected
    values = np.tensordot(chosen, weights, axes=(class_axes, class_axes))

    scan_shape = shots.shape
    covariance = _population_covariance(stats, weights, corrected=corrected is not None)
    sem = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    return (
        (values / shots[..., None]).reshape(*scan_shape, *output_shape),
        sem.reshape(*scan_shape, *output_shape),
    )


def estimate_covariance(
    a: ClassSelection | ClassifiedReadout,
    b: ClassSelection | ClassifiedReadout,
    *,
    correct: bool = True,
) -> NDArray[np.float64]:
    """Return the shot covariance of two population estimates on the same data.

    Pass conditions such as s.q1.e and s.q1.g, or a whole readout such as s.q1
    for all of its classes. The output has the scan shape, then one axis for
    each whole readout in argument order, with classes in label order.

    Uses the saved readout tables and the same all-or-none correction and
    warnings as estimate_population. NaN means fewer than two shots. Different
    data sources raise ValueError; non-condition arguments raise TypeError.
    """
    stats = _common_source((a, b))
    a_weights, a_shape = _class_weights(stats, (a,))
    b_weights, b_shape = _class_weights(stats, (b,))
    corrected = _correction(stats, enabled=correct)
    covariance = _population_covariance(
        stats, np.concatenate((a_weights, b_weights)), corrected=corrected is not None
    )
    return covariance[..., : len(a_weights), len(a_weights) :].reshape(
        (*covariance.shape[:-2], *a_shape, *b_shape)
    )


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
    if corrected is None and all(item.confusion is not None for item in stats.classes):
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
