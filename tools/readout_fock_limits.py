"""Calibrate dispersive readout limits against each level's own Fock ladder."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import copysign, isfinite
from pathlib import Path

MAX_ERROR_OVER_KAPPA = 0.05


@dataclass(frozen=True)
class Deviation:
    """The level's mean photon number and signed pull error divided by linewidth."""

    photons: float
    pull: float


def response_deviation(
    photons: float,
    fock_pull_ghz: float,
    dispersive_pull_ghz: float,
    *,
    linewidth_ghz: float,
) -> Deviation:
    """Compare one level's pulls in GHz using κ/(2π) in GHz."""
    if not isfinite(linewidth_ghz) or linewidth_ghz <= 0:
        raise ValueError("pull error requires positive finite cavity linewidth")
    return Deviation(photons, (fock_pull_ghz - dispersive_pull_ghz) / linewidth_ghz)


@dataclass(frozen=True)
class Crossing:
    """The estimated threshold and the sample that first exceeded it."""

    photons: float
    bracket_low_photons: float | None
    sampled_abs_error: float


@dataclass(frozen=True)
class CutoffComparison:
    """Convergence evidence for a crossing or an unfailed scan.

    Crossings report fractional_change. Unfailed scans report the peak used
    for certification and the maximum curve shift, both in linewidths.
    """

    ratio: float | None
    fractional_change: float | None
    converged: bool
    lower_bound: bool = False
    peak_error_over_kappa: float | None = None
    max_shift_over_kappa: float | None = None


def compare_cutoffs(
    smaller: Crossing | None,
    larger: Crossing | None,
    critical_photons: float,
) -> CutoffComparison:
    """Compare independently bracketed crossings of one level at N and 2N."""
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


def compare_unfailed(
    smaller: list[Deviation],
    larger: list[Deviation],
    *,
    cap_photons: float,
    ratio_cap: float,
    peak_floor_over_kappa: float = 0.0,
) -> CutoffComparison:
    """Certify a lower bound on a shared, exact-cap grid of pull errors.

    Leave enough headroom to absorb another shift as large as the measured
    shift without exceeding the failure threshold. Take the larger curve's
    peak or peak_floor_over_kappa, whichever is greater. The floor includes
    any known peak between shared samples.
    """
    if (
        not smaller
        or not larger
        or smaller[-1].photons != cap_photons
        or larger[-1].photons != cap_photons
        or [p.photons for p in smaller] != [p.photons for p in larger]
        or any(abs(p.pull) > MAX_ERROR_OVER_KAPPA for p in smaller)
    ):
        return CutoffComparison(None, None, False)

    peak = max(peak_floor_over_kappa, max(abs(p.pull) for p in larger))
    shift = max(abs(a.pull - b.pull) for a, b in zip(larger, smaller, strict=True))
    return CutoffComparison(
        ratio_cap,
        None,
        peak + shift < MAX_ERROR_OVER_KAPPA,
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
    threshold = MAX_ERROR_OVER_KAPPA
    previous = None
    for point in points:
        if abs(point.pull) > threshold:
            photons = point.photons
            bracket = None
            if previous is not None:
                threshold_on_side = copysign(threshold, point.pull)
                fraction = (threshold_on_side - previous.pull) / (
                    point.pull - previous.pull
                )
                bracket = previous.photons
                photons = bracket + fraction * (photons - bracket)
            return Crossing(photons, bracket, abs(point.pull))
        previous = point
    return None


def main(argv: list[str] | None = None) -> int:
    """Print one cavity's per-level calibration evidence as JSON; run on Colab."""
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
        help="global photon cutoff; dense scans also run at twice this size",
    )
    parser.add_argument("--points-per-decade", type=int, default=36)
    parser.add_argument(
        "--window-photons", type=int, help="base photon window; also double its width"
    )
    parser.add_argument(
        "--window-sample-every",
        type=int,
        default=4,
        help="wide-window block sampling stride; 1 checks every log-grid occupation",
    )
    parser.add_argument(
        "--ratio-cap",
        type=float,
        default=1.0,
        help="maximum per-level nbar/n_crit (at most 1)",
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--start-photons",
        type=float,
        help="shared lower nbar of a windowed segment",
    )
    start.add_argument(
        "--start-ratio",
        type=float,
        help="lower nbar/n_crit for each level of a windowed segment",
    )
    parser.add_argument(
        "--stop-photons",
        type=float,
        help="shared upper nbar of a windowed segment, limited by each level's cap",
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
            args.stop_photons,
            args.window_sample_every,
        ),
    )
    print(json.dumps(asdict(payload), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
