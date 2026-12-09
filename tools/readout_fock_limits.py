"""Calibrate dispersive readout limits against conditional Fock branches."""

import argparse
import json
from dataclasses import dataclass
from math import copysign, isfinite
from pathlib import Path


@dataclass(frozen=True)
class Response:
    """One branch's cavity pull in GHz and pairwise IQ separation in sqrt photons."""

    pull_ghz: float
    iq: float


@dataclass(frozen=True)
class Deviation:
    """One positive photon number and signed fractional Fock changes."""

    photons: float
    pull: float
    dephasing: float
    iq: float


def response_deviation(
    photons: float, fock: Response, dispersive: Response
) -> Deviation:
    """Compare models at equal incident drive; reject undefined relative changes.

    photons is the positive dispersive occupation of the reported branch.
    Both models use the same damping, so the dephasing proxy ratio is the
    square of the IQ separation ratio. A zero dispersive denominator raises.
    """
    if dispersive.pull_ghz == 0 or dispersive.iq == 0:
        raise ValueError("relative deviation requires nonzero dispersive pull and IQ")
    iq_ratio = fock.iq / dispersive.iq
    return Deviation(
        photons, fock.pull_ghz / dispersive.pull_ghz - 1, iq_ratio**2 - 1, iq_ratio - 1
    )


@dataclass(frozen=True)
class Crossing:
    """The first estimated threshold photon number and the metric that crosses."""

    photons: float
    metric: str
    bracket_low_photons: float | None = None


@dataclass(frozen=True)
class CutoffComparison:
    """The doubled-cutoff ratio, fractional change and usability as a limit."""

    ratio: float | None
    fractional_change: float | None
    converged: bool


@dataclass(frozen=True)
class RatioAssessment:
    """Whether the measured ratios admit one environment-wide coefficient.

    coefficient is set only for a complete, converged, consistent environment.
    spread is largest divided by smallest observed converged ratio, if available.
    stop is true when a tested subset already disproves the 2× consistency rule.
    """

    coefficient: float | None
    spread: float | None
    stop: bool


def assess_ratios(rows: list[CutoffComparison], expected_rows: int) -> RatioAssessment:
    """Assess all or an early subset of an environment's calibration cells.

    expected_rows counts unique (resonator, level) cells, not repeats. The
    caller supplies at most one comparison per cell. Unconverged ratios do not
    count as measurements, so they cannot admit or disprove a coefficient.
    """
    if expected_rows <= 0 or len(rows) > expected_rows:
        raise ValueError("expected_rows must cover all supplied rows")
    ratios = [row.ratio for row in rows if row.converged and row.ratio is not None]
    if not ratios:
        return RatioAssessment(None, None, False)
    minimum = min(ratios)
    spread = max(ratios) / minimum
    stop = spread > 2
    coefficient = minimum if not stop and len(ratios) == expected_rows else None
    return RatioAssessment(coefficient, spread, stop)


def compare_cutoffs(
    smaller: Crossing | None,
    larger: Crossing | None,
    critical_photons: float,
) -> CutoffComparison:
    """Compare two independently bracketed crossings at N and 2N.

    The larger result sets the ratio and denominator for the 5% check.
    A missing or left-censored crossing, or nonpositive/nonfinite critical
    photon number, cannot certify a usable limit.
    """
    if larger is None or not isfinite(critical_photons) or critical_photons <= 0:
        return CutoffComparison(None, None, False)
    ratio = larger.photons / critical_photons
    if (
        smaller is None
        or smaller.bracket_low_photons is None
        or larger.bracket_low_photons is None
    ):
        return CutoffComparison(ratio, None, False)
    change = abs(smaller.photons - larger.photons) / larger.photons
    return CutoffComparison(ratio, change, change < 0.05)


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
            after = float(getattr(point, metric))
            if abs(after) < threshold:
                continue
            photons = point.photons
            if previous is not None:
                before = float(getattr(previous, metric))
                threshold_on_side = copysign(threshold, after)
                fraction = (threshold_on_side - before) / (after - before)
                photons = previous.photons + fraction * (photons - previous.photons)
            hits.append(
                Crossing(
                    photons,
                    metric,
                    None if previous is None else previous.photons,
                )
            )
        if hits:
            return min(hits, key=lambda hit: hit.photons)
        previous = point
    return None


def main(argv: list[str] | None = None) -> int:
    """Print one cavity's raw paired-cutoff calibration as JSON; run on Colab."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="directory containing the default simulation environments",
    )
    parser.add_argument("environment", choices=("ftf", "single", "integer", "six"))
    parser.add_argument(
        "cavity", help="R1/R2 for FTF, R1 for single/integer, Q1..Q6 for six"
    )
    parser.add_argument(
        "--levels", type=int, choices=(0, 1, 2), nargs="+", default=[0, 1, 2]
    )
    parser.add_argument(
        "--cutoff",
        type=int,
        required=True,
        help="smaller photon cutoff; also run twice this size",
    )
    parser.add_argument("--points-per-decade", type=int, default=36)
    args = parser.parse_args(argv)

    from tools._readout_fock_sweep import sweep_cavity

    payload = sweep_cavity(
        args.root,
        args.environment,
        args.cavity,
        levels=tuple(args.levels),
        cutoff=args.cutoff,
        points_per_decade=args.points_per_decade,
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
