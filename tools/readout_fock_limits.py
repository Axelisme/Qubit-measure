"""Calibrate dispersive readout limits against conditional Fock branches."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Deviation:
    """One positive photon number and signed fractional Fock changes."""

    photons: float
    pull: float
    dephasing: float
    iq: float


@dataclass(frozen=True)
class Crossing:
    """The first estimated threshold photon number and the metric that crosses."""

    photons: float
    metric: str


def find_crossing(points: list[Deviation]) -> Crossing | None:
    """Estimate the first absolute 10% deviation on an increasing photon grid.

    Interpolate between sampled points. If the first point already fails,
    return its photon number as the upper bound, not an extrapolation.
    Return None when none of the three observables reaches the threshold.
    """
    threshold = 0.10
    previous = None
    for point in points:
        hits: list[Crossing] = []
        for metric in ("pull", "dephasing", "iq"):
            after = abs(float(getattr(point, metric)))
            if after < threshold:
                continue
            photons = point.photons
            if previous is not None:
                before = abs(float(getattr(previous, metric)))
                fraction = (threshold - before) / (after - before)
                photons = previous.photons + fraction * (photons - previous.photons)
            hits.append(Crossing(photons, metric))
        if hits:
            return min(hits, key=lambda hit: hit.photons)
        previous = point
    return None
