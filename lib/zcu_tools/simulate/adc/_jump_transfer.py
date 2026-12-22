"""Closed-form population evolution under the ADC's directional jump rates."""

import numpy as np

from .._expm import stable_expm
from ..baths import population_generator
from .model import RealArray, checked_rates


def jump_transfer(rates_per_ns: RealArray, duration_ns: float | RealArray) -> RealArray:
    """Return the finite-time transition probabilities for constant jump rates.

    rates_per_ns is a nonempty square directional rate table in 1/ns, indexed
    [target, source], with finite nonnegative entries and zero diagonal.
    duration_ns is a finite nonnegative scalar or array of elapsed ns. Return
    an owned float64 (*duration_shape, states, states) array indexed
    [..., source, target]. Zero time yields identity. Invalid inputs or an
    unrepresentable accumulated rate raise ValueError.
    """
    rates = checked_rates(rates_per_ns)
    duration = np.asarray(duration_ns, dtype=np.float64)
    if not np.isfinite(duration).all() or np.any(duration < 0):
        raise ValueError("jump duration must be finite and nonnegative")
    times, inverse = np.unique(duration, return_inverse=True)
    rows = np.broadcast_to(np.eye(len(rates)), (len(times), *rates.shape)).copy()
    active = times > 0
    if np.any(active) and np.any(rates):
        with np.errstate(over="ignore", invalid="ignore"):
            generator = population_generator(rates).T
            arguments = times[active, None, None] * generator
        if not np.isfinite(arguments).all():
            raise ValueError("accumulated directional rates must be finite")
        transfer = np.maximum(stable_expm(arguments), 0)
        rows[active] = transfer / transfer.sum(axis=-1, keepdims=True)
    return rows[inverse].reshape((*duration.shape, *rates.shape))


def then_depart(
    rates: RealArray, remaining_ns: RealArray, departures: RealArray
) -> RealArray:
    if not np.any(remaining_ns):
        # Preserve the exact input rows, including their tolerated residuals.
        return departures
    return jump_transfer(rates, remaining_ns) @ departures
