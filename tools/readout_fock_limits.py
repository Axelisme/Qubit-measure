"""Calibrate dispersive readout limits against conditional Fock branches."""

import argparse
import json
from dataclasses import dataclass
from math import copysign, isfinite
from pathlib import Path

_MAX_ERROR_OVER_KAPPA = 0.05


@dataclass(frozen=True)
class Response:
    """Cavity pulls in GHz for the scanned level and optional reference level."""

    pull_ghz: float
    reference_pull_ghz: float | None = None


@dataclass(frozen=True)
class Deviation:
    """One scan-axis photon number and signed pull errors divided by linewidth."""

    photons: float
    pull: float
    reference_pull: float | None = None
    pair_difference: float | None = None


def response_deviation(
    photons: float, fock: Response, dispersive: Response, *, linewidth_ghz: float
) -> Deviation:
    """Compare pulls at equal incident drive with κ/(2π) in GHz.

    photons is the dispersive occupation of the scanned level. For a pair,
    also compare the reference pull and the difference between the two pulls.
    """
    if not isfinite(linewidth_ghz) or linewidth_ghz <= 0:
        raise ValueError("pull error requires positive finite cavity linewidth")
    pull = (fock.pull_ghz - dispersive.pull_ghz) / linewidth_ghz
    if fock.reference_pull_ghz is None and dispersive.reference_pull_ghz is None:
        return Deviation(photons, pull)
    if fock.reference_pull_ghz is None or dispersive.reference_pull_ghz is None:
        raise ValueError("both models must supply the reference pull")
    reference = (
        fock.reference_pull_ghz - dispersive.reference_pull_ghz
    ) / linewidth_ghz
    return Deviation(photons, pull, reference, pull - reference)


@dataclass(frozen=True)
class Crossing:
    """The first estimated threshold photon number and the metric that crosses."""

    photons: float
    metric: str
    bracket_low_photons: float | None = None
    sampled_abs_error: float | None = None


@dataclass(frozen=True)
class BranchScale:
    """One occupied branch's critical photons and occupation relative to the scan axis."""

    critical_photons: float
    photon_scale: float = 1.0


@dataclass(frozen=True)
class CutoffComparison:
    """Convergence evidence for a crossing or an unfailed scan.

    Crossings report fractional_change. Unfailed scans report the larger
    configuration's peak error and the maximum curve shift, both in linewidths.
    """

    ratio: float | None
    fractional_change: float | None
    converged: bool
    lower_bound: bool = False
    peak_error_over_kappa: float | None = None
    max_shift_over_kappa: float | None = None


@dataclass(frozen=True)
class RatioAssessment:
    """Whether the measured ratios admit one coefficient for a readout cavity.

    coefficient is the smallest crossing ratio when all required cells converge
    and their results support that minimum within the 2× rule; otherwise None.
    spread is the largest converged ratio or lower bound divided by the smallest
    converged crossing ratio, or None if there is no converged crossing.
    stop is true when the observed ratios already exceed the 2× spread.
    """

    coefficient: float | None
    spread: float | None
    stop: bool


def assess_ratios(rows: list[CutoffComparison], expected_rows: int) -> RatioAssessment:
    """Assess all or an early subset of one readout cavity's calibration cells.

    Supply rows for only one cavity, with at most one result per cell.
    expected_rows counts that cavity's distinct level-group comparisons,
    including any required single-occupied cell. Unconverged ratios cannot
    admit or disprove a coefficient.
    """
    if expected_rows <= 0 or len(rows) > expected_rows:
        raise ValueError("expected_rows must cover all supplied rows")
    measured = [row.ratio for row in rows if row.converged and row.ratio is not None]
    crossings = [
        row.ratio
        for row in rows
        if row.converged and not row.lower_bound and row.ratio is not None
    ]
    if not crossings:
        return RatioAssessment(None, None, False)
    minimum = min(crossings)
    spread = max(measured) / minimum
    stop = spread > 2
    coefficient = (
        minimum
        if not stop and len(measured) == expected_rows and min(measured) >= minimum
        else None
    )
    return RatioAssessment(coefficient, spread, stop)


def compare_cutoffs(
    smaller: Crossing | None,
    larger: Crossing | None,
    branches: tuple[BranchScale, ...],
) -> CutoffComparison:
    """Compare two independently bracketed crossings at N and 2N.

    At the larger cutoff's crossing, take the largest occupation-to-critical
    ratio using each branch's own critical number. The photon scales and
    critical numbers are fixed across cutoffs, so they cancel in the
    convergence check.
    A missing or left-censored crossing cannot certify a usable limit.
    """
    if (
        larger is None
        or not branches
        or any(
            not isfinite(value) or value <= 0
            for branch in branches
            for value in (branch.critical_photons, branch.photon_scale)
        )
    ):
        return CutoffComparison(None, None, False)
    ratio = larger.photons * max(
        branch.photon_scale / branch.critical_photons for branch in branches
    )
    if (
        smaller is None
        or smaller.bracket_low_photons is None
        or larger.bracket_low_photons is None
    ):
        return CutoffComparison(ratio, None, False)
    change = abs(smaller.photons - larger.photons) / larger.photons
    return CutoffComparison(ratio, change, change < 0.05)


def compare_unfailed(
    smaller: list[Deviation],
    larger: list[Deviation],
    *,
    cap_photons: float,
    ratio_cap: float,
) -> CutoffComparison:
    """Certify a lower bound on a shared, exact-cap grid of pull errors.

    Leave enough headroom to absorb another shift as large as the measured
    shift without exceeding the failure threshold.
    """
    if (
        not smaller
        or not larger
        or smaller[-1].photons != cap_photons
        or larger[-1].photons != cap_photons
        or [p.photons for p in smaller] != [p.photons for p in larger]
    ):
        return CutoffComparison(None, None, False)

    def errors(points: list[Deviation]) -> list[float]:
        return [
            error
            for p in points
            for error in (p.pull, p.reference_pull or 0.0, p.pair_difference or 0.0)
        ]

    before, after = errors(smaller), errors(larger)
    peak = max(map(abs, after))
    shift = max(abs(a - b) for a, b in zip(after, before, strict=True))
    return CutoffComparison(
        ratio_cap,
        None,
        peak + shift < _MAX_ERROR_OVER_KAPPA,
        lower_bound=True,
        peak_error_over_kappa=peak,
        max_shift_over_kappa=shift,
    )


def find_crossing(points: list[Deviation]) -> Crossing | None:
    """Locate the first |pull error|/κ > 0.05 on an increasing photon grid.

    Interpolate the crossing; keep the absolute error at the first failing
    sample. If the first point fails, return its photon number as an upper
    bound, not an extrapolation.
    """
    threshold = _MAX_ERROR_OVER_KAPPA
    previous = None
    for point in points:
        hits: list[Crossing] = []
        for metric in ("pull", "reference_pull", "pair_difference"):
            after = getattr(point, metric)
            if after is None or abs(after) <= threshold:
                continue
            photons = point.photons
            bracket = None
            if (
                previous is not None
                and (before := getattr(previous, metric)) is not None
            ):
                threshold_on_side = copysign(threshold, after)
                fraction = (threshold_on_side - before) / (after - before)
                bracket = previous.photons
                photons = bracket + fraction * (photons - bracket)
            hits.append(Crossing(photons, metric, bracket, abs(after)))
        if hits:
            return min(hits, key=lambda hit: hit.photons)
        previous = point
    return None


def main(argv: list[str] | None = None) -> int:
    """Print one cavity's raw doubled-cutoff calibration as JSON; run on Colab."""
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
    parser.add_argument(
        "--single-occupied",
        action="store_true",
        help="compare each selected level's own pull without a reference level",
    )
    parser.add_argument("--points-per-decade", type=int, default=36)
    parser.add_argument(
        "--window-photons", type=int, help="base photon window; also double its width"
    )
    parser.add_argument(
        "--ratio-cap", type=float, default=1.0, help="maximum per-level nbar/n_crit"
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--start-photons",
        type=float,
        help="lower nbar of one windowed single-occupied segment",
    )
    start.add_argument(
        "--start-ratio",
        type=float,
        help="lower per-level ratio for each cell of a windowed segment",
    )
    args = parser.parse_args(argv)

    from tools._readout_fock_sweep import SweepGrid, sweep_cavity

    payload = sweep_cavity(
        args.root,
        args.environment,
        args.cavity,
        levels=tuple(args.levels),
        grid=SweepGrid(
            args.cutoff,
            args.points_per_decade,
            args.window_photons,
            args.ratio_cap,
            args.start_photons,
            args.start_ratio,
        ),
        single_occupied=args.single_occupied,
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
