"""Validate the selected mux tones for two-qubit classified acquisition."""

import numpy as np
from zcu_tools.cfg_model import CircleClassifier
from zcu_tools.program.v2.modules import MuxReadout
from zcu_tools.program.v2.modules.readout import circle_classifier

POINT_ALIAS_DESCRIPTION = (
    "The GUI uses $qubit1 and $qubit2 to choose the readout positions. "
    "In a notebook, supply the tone indices explicitly; no roles are inferred."
)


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
