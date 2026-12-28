"""Cubic g/e shot statistics shared by the pulse-readout SNR scans and search."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.program.v2 import IQ
from zcu_tools.program.v2.read_axes import ProductSums


class ReadoutStats(ProductSums):
    """Offset-corrected, same-shot cubic IQ sums from the terminal readout."""

    readout = IQ("readout", order=3)


def check_score_source(
    stats: ReadoutStats | None,
    saved_scores: NDArray[np.float64] | None,
    skew_penalty: float | None,
    *,
    ge_axis: int,
) -> None:
    """Require either g/e sums with their scoring weight or historical scores.

    Raise ValueError on an invalid preparation axis or if both representations
    are present. Neither scores nor a scoring weight can replace missing sums.
    """
    if stats is None:
        if saved_scores is None or skew_penalty is not None:
            raise ValueError("Score-only data require saved scores and no skew penalty")
    elif (
        saved_scores is not None
        or skew_penalty is None
        or not np.isfinite(skew_penalty)
        or skew_penalty < 0
        or len(stats.shape) <= ge_axis
        or stats.shape[ge_axis] != 2
    ):
        raise ValueError("IQ sums require g/e preparations and a valid skew penalty")


def readout_scores(
    stats: ReadoutStats | None,
    saved_scores: NDArray[np.float64] | None,
    skew_penalty: float | None,
    *,
    ge_axis: int,
) -> NDArray[np.float64]:
    """Project cubic sums to normalized SNR or return the unchanged saved scores.

    The source must satisfy check_score_source. Points with unavailable moments
    remain NaN; ge_axis indexes ground then excited preparation.
    """
    if stats is not None and skew_penalty is not None:
        return snr_as_signal(
            stats.readout.sums, ge_axis=ge_axis, skew_penalty=skew_penalty
        )
    if saved_scores is None:
        raise ValueError("No readout scores or cubic statistics")
    return saved_scores
