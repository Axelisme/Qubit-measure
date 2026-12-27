"""Joint g/e/other count reductions for two-qubit reduced acquisition.

All inputs are float64 arrays with arbitrary leading scan dimensions. Terminal
counts end in Qubit1 then Qubit2 (3, 3). Heralded counts add herald Qubit1
and herald Qubit2 before the terminal axes. Class order is g, e, other.
Unmeasured NaNs propagate. Zero totals return NaNs without divide warnings.

joint_populations and heralded_populations undo readout errors when both qubits
have a 3×3 confusion matrix; the matching covariance functions give their shot
errors. The matrices are taken as exact.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.shot_uncertainty import count_ratio_covariance
from zcu_tools.analysis.singleshot import correct_joint_counts, measured_count_weights
from zcu_tools.cfg_model import CircleClassifier
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.modules.readout import circle_classifier

POINT_ALIAS_DESCRIPTION = (
    "The GUI uses $qubit1 and $qubit2 to choose the readout positions. "
    "In a notebook, supply the tone indices explicitly; no roles are inferred."
)


def validate_qubit_tones(
    readout: MuxReadout.Cfg, qubit1_tone: int, qubit2_tone: int
) -> None:
    """Require distinct zero-based tone indices into readout and circle radii.

    Invalid indices or missing circle calibration raise ValueError. Calibration
    diagnostics name the position and request GE Post. Other tones are unchanged.
    """
    _validate_pair_indices(readout, qubit1_tone, qubit2_tone)
    _require_circle_radius(readout, "Qubit1", qubit1_tone)
    _require_circle_radius(readout, "Qubit2", qubit2_tone)


def validate_classified_tones(
    readout: MuxReadout.Cfg,
    qubit1_tone: int,
    qubit2_tone: int,
    *,
    check_tables: bool = False,
) -> None:
    """Require distinct zero-based tones with usable classification calibrations.

    Linear, circle with a radius, and centroid3 can be mixed. Invalid indices
    and incomplete calibrations raise ValueError. Set check_tables in a Form
    to also reject any present singular confusion matrix. Missing tables are
    allowed; they only disable correction. Other tones are not checked.
    """
    _validate_pair_indices(readout, qubit1_tone, qubit2_tone)
    for label, tone in (("Qubit1", qubit1_tone), ("Qubit2", qubit2_tone)):
        classifier = readout.tones[tone].classifier
        if classifier is None:
            raise ValueError(
                f"{label}: readout classifier required; run single-shot GE"
            )
        if isinstance(classifier, CircleClassifier):
            _require_circle_radius(readout, label, tone)
        if check_tables and classifier.confusion_matrix is not None:
            matrix = np.asarray(classifier.confusion_matrix, dtype=np.float64)
            if np.linalg.matrix_rank(matrix) < len(classifier.labels):
                raise ValueError(
                    f"{label}: the confusion matrix cannot be inverted; rerun single-shot GE"
                )


def _validate_pair_indices(
    readout: MuxReadout.Cfg, qubit1_tone: int, qubit2_tone: int
) -> None:
    if qubit1_tone == qubit2_tone:
        raise ValueError("Qubit1 and Qubit2 must use distinct readout tone indices")
    for label, tone in (("Qubit1", qubit1_tone), ("Qubit2", qubit2_tone)):
        if not 0 <= tone < len(readout.tones):
            raise ValueError(
                f"{label} tone index {tone} is outside the {len(readout.tones)} readout tones"
            )


def _require_circle_radius(readout: MuxReadout.Cfg, label: str, tone: int) -> None:
    try:
        classifier = circle_classifier(readout, ro_ch=readout.tones[tone].ro_ch)
    except ValueError as exc:
        raise ValueError(
            f"{label}: circle classifier required; run GE Post. {exc}"
        ) from exc
    if classifier.radius is None:
        raise ValueError(f"{label}: circle radius required; run GE Post")


type Confusions = tuple[NDArray[np.float64], NDArray[np.float64]]
"""Qubit1 and Qubit2 3×3 matrices: true g/e/other rows, measured columns."""


def qubit_confusions(
    readout: MuxReadout.Cfg, qubit1_tone: int, qubit2_tone: int
) -> Confusions | None:
    """Return both qubits' saved 3×3 matrices, or None if either one is missing.

    The tones are zero-based positions in readout.tones, each with a circle
    classifier (see validate_qubit_tones); another classifier raises ValueError.
    A matrix that cannot be inverted raises ValueError naming the qubit.
    """
    saved1, saved2 = (
        circle_classifier(readout, ro_ch=readout.tones[tone].ro_ch).confusion_matrix
        for tone in (qubit1_tone, qubit2_tone)
    )
    if saved1 is None or saved2 is None:
        return None
    qubit1 = np.array(saved1, dtype=np.float64)
    qubit2 = np.array(saved2, dtype=np.float64)
    for label, matrix in (("Qubit1", qubit1), ("Qubit2", qubit2)):
        if np.linalg.matrix_rank(matrix) < 3:
            raise ValueError(
                f"{label}: the 3×3 confusion matrix cannot be inverted; "
                "rerun single-shot GE or turn off readout correction"
            )
    return qubit1, qubit2


@dataclass(frozen=True)
class JointPopulations:
    """Terminal g/e/Other fractions with the total each group was divided by.

    probabilities ends in Qubit1 then Qubit2 (3, 3), like the counts. totals
    drops those two axes: retained shots for joint_populations, the corrected
    group total for heralded_populations. corrected tells whether the 3×3
    matrices were applied; corrected fractions can fall below 0 or above 1.
    Points without shots or with a nonpositive total are NaN.
    """

    probabilities: NDArray[np.float64]
    totals: NDArray[np.float64]
    corrected: bool


def joint_populations(
    counts: NDArray[np.float64], confusions: Confusions | None
) -> JointPopulations:
    """Divide terminal (..., 3, 3) counts by their retained shots.

    Undo both qubits' readout errors first, or keep the measured fractions when
    confusions is None. Counts are unchanged.
    """
    terminal = (
        counts if confusions is None else correct_joint_counts(counts, confusions)
    )
    return _normalize(terminal, counts.sum(axis=(-2, -1)), confusions)


def heralded_populations(
    counts: NDArray[np.float64], confusions: Confusions | None
) -> JointPopulations:
    """Merge the four X masks into terminal fractions per prepared state.

    counts is (..., 4, 3, 3, 3, 3): X mask II/IX/XI/XX applied after the herald,
    herald Qubit1/Qubit2, then terminal Qubit1/Qubit2. Return probabilities
    (..., 4, 3, 3) and totals (..., 4) whose first class axis is the prepared
    state gg/ge/eg/ee, that is herald XOR mask. Correct the herald and terminal
    reads of each mask, drop herald Other, add the masks, then divide once by
    the group total. confusions=None merges the measured counts. The counts
    are unchanged.
    """
    if confusions is not None:
        counts = correct_joint_counts(counts, (*confusions, *confusions))
    by_herald = counts[..., :2, :2, :, :].reshape(*counts.shape[:-5], 4, 4, 3, 3)
    masks = np.arange(4)
    groups = np.stack(
        [by_herald[..., masks, state ^ masks, :, :].sum(axis=-3) for state in range(4)],
        axis=-3,
    )
    return _normalize(groups, groups.sum(axis=(-2, -1)), confusions)


def _normalize(
    counts: NDArray[np.float64],
    totals: NDArray[np.float64],
    confusions: Confusions | None,
) -> JointPopulations:
    usable = np.where(totals > 0, totals, np.nan)
    return JointPopulations(
        counts / usable[..., None, None], totals, confusions is not None
    )


def joint_covariance(
    counts: NDArray[np.float64],
    confusions: Confusions | None,
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the shot covariance (..., K, K) of K sums over joint_populations.

    counts and confusions are those given to joint_populations. weights is
    (K, 3, 3): quantity k is sum(weights[k] * probabilities), so P(gg) has 1 in
    the first cell and 0 elsewhere. The covariance includes the noise that
    readout correction adds. Fewer than two shots or an unmeasured point gives NaN.
    """
    if confusions is not None:
        weights = measured_count_weights(weights, confusions)
    per_shot = np.ones((len(weights), 1, 9))
    return count_ratio_covariance(
        counts.reshape(*counts.shape[:-2], 1, 9),
        weights.reshape(len(weights), 1, 9),
        per_shot,
    )


def heralded_covariance(
    counts: NDArray[np.float64],
    confusions: Confusions | None,
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the shot covariance (..., K, K) of K sums over heralded groups.

    counts and confusions are those given to heralded_populations. weights is
    (K, 4, 3, 3) over prepared state and terminal classes. Quantity k adds the
    weighted corrected counts, then divides by the summed totals of every group
    in which weights[k] is nonzero. The covariance includes readout correction
    noise and the correlation between groups. Any mask with fewer than two
    shots, an unmeasured point or a nonpositive total gives NaN.
    """
    quantities = len(weights)
    numerators = np.zeros((quantities, 4, 3, 3, 3, 3))
    denominators = np.zeros_like(numerators)
    uses_group = np.any(weights, axis=(-2, -1))
    for mask in range(4):
        for state in range(4):
            herald_qubit1, herald_qubit2 = divmod(state ^ mask, 2)
            cell = (slice(None), mask, herald_qubit1, herald_qubit2)
            numerators[cell] = weights[:, state]
            denominators[cell] = uses_group[:, state, None, None]
    if confusions is not None:
        reads = (*confusions, *confusions)
        numerators = measured_count_weights(numerators, reads)
        denominators = measured_count_weights(denominators, reads)
    return count_ratio_covariance(
        counts.reshape(*counts.shape[:-4], 81),
        numerators.reshape(quantities, 4, 81),
        denominators.reshape(quantities, 4, 81),
    )


def outcome_fit_errors(
    counts: NDArray[np.float64],
    confusions: Confusions | None,
    outcome: tuple[int, int],
) -> NDArray[np.float64]:
    """Return positive standard errors for fitting one terminal outcome.

    outcome is the (Qubit1, Qubit2) class index, with 0 for g and 1 for e; the
    errors (...) belong to probabilities[..., *outcome] of joint_populations.
    Half a count added to the outcome and half spread over the other classes
    keep the error above zero when every shot or no shot gave the outcome. Use
    joint_covariance for plotted error bars. A measured point that kept no shots
    has infinite error; an unmeasured point gives NaN.
    """
    added = np.full((3, 3), 0.5 / 8)
    added[outcome] = 0.5
    selected = np.zeros((1, 3, 3))
    selected[0][outcome] = 1
    shots = counts.sum(axis=(-2, -1))
    variance = joint_covariance(counts + added, confusions, selected)[..., 0, 0]
    # The added count makes the total shots + 1, so the covariance divides by
    # shots. The smoothed binomial variance divides by shots + 1.
    errors = np.sqrt(variance * shots / (shots + 1))
    return np.where(shots == 0, np.inf, errors)
