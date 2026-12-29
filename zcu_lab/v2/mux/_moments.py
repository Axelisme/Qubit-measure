"""Projection and optional Native persistence of mux per-tone IQ moments."""

from typing import overload

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.shot_uncertainty import iq_shot_sem
from zcu_tools.program.v2.read_axes import IQ, ProductSums
from zcu_tools.utils.process import find_rotate_angle


class MuxIQStats(ProductSums):
    """Second-order IQ sums batched by independent tone and sweep point."""

    iq = IQ("readout")


@overload
def project_iq(
    signals: NDArray[np.complex128],
    moments: NDArray[np.float64],
    *,
    skip_for_axis: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


@overload
def project_iq(
    signals: NDArray[np.complex128],
    moments: None,
    *,
    skip_for_axis: int = 0,
) -> tuple[NDArray[np.float64], None]: ...


def project_iq(
    signals: NDArray[np.complex128],
    moments: NDArray[np.float64] | None,
    *,
    skip_for_axis: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Project a tone's complex mean and optional shot SEM onto the same axis.

    Use the existing principal IQ direction, taking I when there are too few
    values to estimate it. skip_for_axis omits leading positions only when
    estimating the direction, not when returning points. NaN marks missing
    IQ; moments are the corresponding six sums, or None for mean-only data.
    Return projected mean and optional SEM of the same shape. Invalid moments
    raise ValueError from the SEM estimator; no input array is modified.
    """
    try:
        angle = find_rotate_angle(signals[skip_for_axis:])
    except ValueError:
        real = signals.real
        direction = (1.0, 0.0)
    else:
        rotation = np.exp(-1j * angle)
        real = (signals * rotation).real
        direction = (float(rotation.real), -float(rotation.imag))
    return real, None if moments is None else iq_shot_sem(moments, direction=direction)


def validate_iq_moments(
    moments: NDArray[np.float64] | None, signals: NDArray[np.complex128]
) -> None:
    """Raise for wrong float64 shape or invalid counts/covariance on the IQ grid.

    Accept None for mean-only records and NaN for unavailable moments. The SEM
    estimator owns covariance and count validation, including rounding tolerance.
    """
    if moments is None:
        return
    if moments.dtype != np.float64 or moments.shape != (*signals.shape, 6):
        raise ValueError("iq_moments must be float64 (tones, points, 6)")
    iq_shot_sem(moments, direction=(1.0, 0.0))
