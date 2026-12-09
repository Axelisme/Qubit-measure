"""Run one default-cavity Fock calibration over preset-drive photon levels."""

from dataclasses import asdict, dataclass
from math import ceil, floor, isfinite, log10, pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import gammainc, gammaincc, gammaln
from scipy.stats import poisson as poisson_distribution
from zcu_tools.simulators.readout_limits import (
    critical_photon_numbers,
    steady_state_photons,
)

from tools._readout_fock_branch import FockLadders, dressed_ladders
from tools._readout_fock_inputs import NumericCase, load_case
from tools.readout_fock_limits import (
    BranchScale,
    Crossing,
    CutoffComparison,
    Deviation,
    Response,
    compare_cutoffs,
    find_crossing,
    response_deviation,
)


@dataclass(frozen=True)
class SweepGrid:
    """Base solver sizes and the common logarithmic scan grid.

    start_photons optionally resumes one single-occupied windowed scan at this
    exact photon occupation. start_ratio resumes each cell at the same ratio.
    ratio_cap remains the exact upper endpoint.
    """

    cutoff: int
    points_per_decade: int
    window_photons: int | None = None
    ratio_cap: float = 1.0
    start_photons: float | None = None
    start_ratio: float | None = None


@dataclass(frozen=True)
class _PhotonGrid:
    density: int
    lower: float | None
    cap: float


@dataclass(frozen=True)
class _Dressing:
    cutoff: int
    width: int | None
    span: tuple[int, int] | None


@dataclass(frozen=True)
class _Point:
    deviation: Deviation
    incident_amplitude: float
    fock: Response
    dispersive: Response
    poisson_tail: float
    mean_overlap: float


@dataclass(frozen=True)
class _Scan:
    cutoff: int
    window_photons: int | None
    seconds: float
    samples: list[_Point]
    crossing: Crossing | None
    reached_cap: bool


@dataclass(frozen=True)
class _Cell:
    level: int
    reference: int | None
    branches: dict[int, BranchScale]
    limiting_neighbors: dict[int, int]
    scans: tuple[_Scan, ...]
    comparison: CutoffComparison
    window_comparison: CutoffComparison | None


def _scan(
    case: NumericCase,
    ladders: FockLadders,
    branches: dict[int, BranchScale],
    unit_photons: float,
    grid: _PhotonGrid,
    dressing: _Dressing,
) -> _Scan:
    start = perf_counter()
    cavity = case.cavity
    first_photon, last_photon = dressing.span or (0, dressing.cutoff)
    photon_numbers = np.arange(first_photon, last_photon - 1)
    log_factorial = gammaln(photon_numbers + 1)
    measured = list(branches)
    scales = np.array([branch.photon_scale for branch in branches.values()])
    pull_by_photon = np.diff(ladders.energies_ghz[measured]) - cavity.bare_ghz
    linear = (case.dispersive_ghz[measured] - cavity.bare_ghz).tolist()
    dispersive = Response(*linear)
    critical = min(branch.critical_photons for branch in branches.values())
    lower, cap = grid.lower, grid.cap

    # Append the exact cap instead of overshooting it by a log-grid step.
    density = grid.density
    if lower is None:
        first = floor(log10(min(1e-3, cap, critical * 1e-5)) * density)
        occupations = []
    else:
        first = ceil(log10(lower) * density)
        occupations = [lower]
    last = ceil(log10(cap) * density)
    for index in range(first, last + 1):
        photons = 10.0 ** (index / density)
        if photons < cap and (lower is None or photons > lower):
            occupations.append(photons)
    occupations.append(cap)
    samples: list[_Point] = []
    crossing = None
    reached_cap = False
    for photons in occupations:
        # The incident amplitude is common. Each branch's Poisson mean comes
        # from that branch's own fixed-tone dispersive occupation.
        means = photons * scales
        tails = gammainc(last_photon - 1, means)
        if first_photon:
            tails += gammaincc(first_photon, means)
        tail = float(tails.max())
        if tail > 1e-6:
            break
        amplitude = sqrt(photons / unit_photons)
        poisson = np.exp(
            -means[:, None] + photon_numbers * np.log(means[:, None]) - log_factorial
        )
        pulls = (
            np.sum(poisson * pull_by_photon, axis=1) / poisson.sum(axis=1)
        ).tolist()
        fock = Response(*pulls)
        deviation = response_deviation(
            photons, fock, dispersive, linewidth_ghz=cavity.kappa_per_ns / (2 * pi)
        )
        mean_overlap = float(
            ladders.overlap[measured, np.rint(means).astype(int) - first_photon].min()
        )
        samples.append(
            _Point(deviation, amplitude, fock, dispersive, tail, mean_overlap)
        )
        crossing = find_crossing([sample.deviation for sample in samples[-2:]])
        reached_cap = photons == cap
        if crossing is not None or reached_cap:
            break
    return _Scan(
        dressing.cutoff,
        dressing.width,
        perf_counter() - start,
        samples,
        crossing,
        reached_cap,
    )


def _compare_scans(
    smaller: _Scan,
    larger: _Scan,
    branches: tuple[BranchScale, ...],
    ratio_cap: float,
) -> CutoffComparison:
    if (
        smaller.crossing is not None
        or larger.crossing is not None
        or not (smaller.reached_cap and larger.reached_cap)
    ):
        return compare_cutoffs(smaller.crossing, larger.crossing, branches)

    # For censored results the cap itself cannot move. Check the change of
    # the entire normalized error curve against its larger-solver peak.
    def errors(scan: _Scan) -> np.ndarray:
        return np.array(
            [
                [d.pull, d.reference_pull or 0.0, d.pair_difference or 0.0]
                for d in (point.deviation for point in scan.samples)
            ]
        )

    larger_errors = errors(larger)
    peak = float(np.abs(larger_errors).max())
    delta = float(np.abs(larger_errors - errors(smaller)).max())
    change = delta / peak if peak > 0 else (None if delta > 0 else 0.0)
    return CutoffComparison(
        ratio_cap, change, change is not None and change < 0.05, lower_bound=True
    )


def _poisson_span(
    lower: float | None, upper: float, cutoff: int
) -> tuple[int, int] | None:
    if lower is None:
        return None
    # Restrict only the returned columns. The eigensolver still uses the
    # global cutoff and the same aligned windows and halos.
    return (
        int(poisson_distribution.ppf(1e-13, lower)),
        min(cutoff, int(poisson_distribution.isf(1e-13, upper)) + 2),
    )


def _validate_grid(
    grid: SweepGrid, levels: tuple[int, ...], *, single_occupied: bool
) -> None:
    if grid.cutoff < 4 or grid.points_per_decade < 1:
        raise ValueError("need cutoff >= 4 and a positive sampling density")
    if not isfinite(grid.ratio_cap) or grid.ratio_cap <= 0:
        raise ValueError("need a positive finite ratio cap")
    lower = grid.start_photons
    if lower is not None and (
        not isfinite(lower)
        or lower <= 0
        or not single_occupied
        or len(levels) != 1
        or grid.window_photons is None
    ):
        raise ValueError(
            "a positive start requires a windowed single-occupied scan of one level"
        )
    start_ratio = grid.start_ratio
    if start_ratio is not None and (
        not isfinite(start_ratio)
        or not 0 < start_ratio < grid.ratio_cap
        or grid.window_photons is None
        or lower is not None
    ):
        raise ValueError("start ratio requires windowing and 0 < start ratio < cap")


def _photon_grids(
    grid: SweepGrid, branch_scales: dict[int, dict[int, BranchScale]]
) -> tuple[dict[int, _PhotonGrid], tuple[float | None, float]]:
    grids = {}
    lower_means = []
    upper_means = []
    for level, branches in branch_scales.items():
        axis_photons = min(
            branch.critical_photons / branch.photon_scale
            for branch in branches.values()
        )
        lower = (
            grid.start_ratio * axis_photons
            if grid.start_ratio is not None
            else grid.start_photons
        )
        cap = grid.ratio_cap * axis_photons
        grids[level] = _PhotonGrid(grid.points_per_decade, lower, cap)
        if lower is None:
            continue
        if lower >= cap:
            raise ValueError("start photons must be below the scan cap")
        for branch in branches.values():
            lower_means.append(lower * branch.photon_scale)
            upper_means.append(cap * branch.photon_scale)
    # The shared ladder slice must cover the Poisson means of all branches.
    return grids, (min(lower_means, default=None), max(upper_means, default=0.0))


def sweep_cavity(
    root: Path,
    environment: str,
    cavity_name: str,
    *,
    levels: tuple[int, ...],
    grid: SweepGrid,
    single_occupied: bool = False,
) -> dict[str, object]:
    """Return serializable timing, raw samples and paired-cutoff crossing evidence.

    root is simulation_envs; environment/cavity select its default YAML and
    nominal fixed drive. levels are unique members of 0, 1, 2. Compare cutoff
    and 2*cutoff on one logarithmic photon grid. In single-occupied mode the
    pull is the only observable; otherwise each level has a reference branch.
    When windowed, also compare the base and doubled window at fixed cutoff.
    Censored comparisons require both scans to reach the cap with converged pulls.
    A start_photons value requires a windowed single-occupied scan of one level
    and must be positive and below that level's cap. Alternatively, start_ratio
    starts each cell of a windowed scan at that ratio, strictly below ratio_cap.
    Resumed scans check only the selected segment, not the earlier samples.
    Nonpositive or unbounded critical limits raise ValueError.
    """
    if not levels or len(set(levels)) != len(levels) or not set(levels) <= {0, 1, 2}:
        raise ValueError("select one or more distinct levels from 0, 1, 2")
    _validate_grid(grid, levels, single_occupied=single_occupied)
    started = perf_counter()
    case = load_case(root, environment, cavity_name).numeric()
    retained = case.retained
    critical = critical_photon_numbers(
        case.energies_ghz[:retained],
        case.charge[:retained, :retained],
        case.cavity.bare_ghz,
        case.coupling_ghz,
    )
    references = {
        level: None if single_occupied else (1 if level == 0 else 0) for level in levels
    }
    groups = {level: (level, reference) for level, reference in references.items()}
    selected = list(
        {branch for group in groups.values() for branch in group if branch is not None}
    )
    limits = critical.photons[selected]
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("calibration requires positive finite n_crit,k")
    unit_photons = steady_state_photons(
        case.cavity.drive_ghz,
        1.0,
        case.dispersive_ghz,
        case.cavity.external_per_ns,
        case.cavity.internal_per_ns,
    )
    if not np.isfinite(unit_photons[selected]).all() or np.any(
        unit_photons[selected] <= 0
    ):
        raise ValueError("a driven cavity must have positive steady-state photons")
    input_seconds = perf_counter() - started

    branch_scales = {
        level: {
            branch: BranchScale(
                float(critical.photons[branch]),
                float(unit_photons[branch] / unit_photons[level]),
            )
            for branch in groups[level]
            if branch is not None
        }
        for level in levels
    }
    scans: dict[int, list[_Scan]] = {level: [] for level in levels}
    dressing_seconds: dict[str, float] = {}
    base_width = grid.window_photons
    wide = None if base_width is None else 2 * base_width
    configurations = [(grid.cutoff, base_width), (2 * grid.cutoff, wide)]
    if base_width is not None:
        configurations.insert(1, (grid.cutoff, wide))
    photon_grids, (lower_mean, upper_mean) = _photon_grids(grid, branch_scales)
    for photon_cutoff, width in configurations:
        span = _poisson_span(lower_mean, upper_mean, photon_cutoff)
        dressing = _Dressing(photon_cutoff, width, span)
        dressing_started = perf_counter()
        ladders = dressed_ladders(
            case.energies_ghz,
            case.coupling_ghz * case.charge,
            case.cavity.bare_ghz,
            photon_cutoff,
            window_photons=width,
            photon_span=span,
        )
        dressing_seconds[f"{photon_cutoff}:{width}"] = perf_counter() - dressing_started
        for level in levels:
            scans[level].append(
                _scan(
                    case,
                    ladders,
                    branch_scales[level],
                    float(unit_photons[level]),
                    photon_grids[level],
                    dressing,
                )
            )
    cells = []
    for level in levels:
        base, *wider, larger = scans[level]
        branches = branch_scales[level]
        scales = tuple(branches.values())
        window_comparison = (
            _compare_scans(base, wider[0], scales, grid.ratio_cap) if wider else None
        )
        comparison = _compare_scans(
            wider[0] if wider else base, larger, scales, grid.ratio_cap
        )
        cells.append(
            asdict(
                _Cell(
                    level,
                    references[level],
                    branches,
                    {branch: int(critical.neighbors[branch]) for branch in branches},
                    tuple(scans[level]),
                    comparison,
                    window_comparison,
                )
            )
        )
    return {
        "environment": environment,
        "cavity_name": cavity_name,
        "cavity": asdict(case.cavity),
        "dispersive_ghz": case.dispersive_ghz.tolist(),
        "parent_levels": len(case.energies_ghz),
        "retained_levels": retained,
        "points_per_decade": grid.points_per_decade,
        "ratio_cap": grid.ratio_cap,
        "start_photons": grid.start_photons,
        "start_ratio": grid.start_ratio,
        "input_seconds": input_seconds,
        "dressing_seconds": dressing_seconds,
        "total_seconds": perf_counter() - started,
        "cells": cells,
    }
