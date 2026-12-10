"""Compare each level's own Fock pull with the static dispersive pull."""

from dataclasses import asdict, dataclass
from math import ceil, floor, isfinite, log10, tau
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import gammainc, gammaincc, gammaln
from scipy.stats import poisson as poisson_distribution
from zcu_tools.simulators.readout_limits import critical_photon_numbers

from tools._readout_fock_branch import FockLadders, dressed_ladders
from tools._readout_fock_inputs import NumericCase, load_case
from tools.readout_fock_limits import (
    Crossing,
    CutoffComparison,
    Deviation,
    compare_cutoffs,
    compare_unfailed,
    find_crossing,
    response_deviation,
)


@dataclass(frozen=True)
class SweepGrid:
    """Base solver sizes and the common logarithmic scan grid.

    start_photons resumes one level's windowed scan at this exact mean photon
    occupation. start_ratio resumes each level at the same nbar/n_crit. ratio_cap
    sets the exact upper endpoint for each level.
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
    fock_pull_ghz: float
    dispersive_pull_ghz: float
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
    critical_photons: float
    limiting_neighbor: int
    scans: tuple[_Scan, ...]
    comparison: CutoffComparison
    window_comparison: CutoffComparison | None


def _scan(
    case: NumericCase,
    ladders: FockLadders,
    level: int,
    critical: float,
    grid: _PhotonGrid,
    dressing: _Dressing,
) -> _Scan:
    start = perf_counter()
    cavity = case.cavity
    first_photon, last_photon = dressing.span or (0, dressing.cutoff)
    photon_numbers = np.arange(first_photon, last_photon - 1)
    log_factorial = gammaln(photon_numbers + 1)
    pull_by_photon = np.diff(ladders.energies_ghz[level]) - cavity.bare_ghz
    dispersive = float(case.dispersive_ghz[level] - cavity.bare_ghz)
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
        tail = float(gammainc(last_photon - 1, photons))
        if first_photon:
            tail += float(gammaincc(first_photon, photons))
        if tail > 1e-6:
            break
        poisson = np.exp(-photons + photon_numbers * np.log(photons) - log_factorial)
        fock = float(np.dot(poisson, pull_by_photon) / poisson.sum())
        deviation = response_deviation(
            photons, fock, dispersive, linewidth_ghz=cavity.kappa_per_ns / tau
        )
        mean_overlap = float(ladders.overlap[level, round(photons) - first_photon])
        samples.append(_Point(deviation, fock, dispersive, tail, mean_overlap))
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
    critical: float,
    cap_photons: float,
    ratio_cap: float,
) -> CutoffComparison:
    if (
        smaller.crossing is not None
        or larger.crossing is not None
        or not (smaller.reached_cap and larger.reached_cap)
    ):
        return compare_cutoffs(smaller.crossing, larger.crossing, critical)

    return compare_unfailed(
        [p.deviation for p in smaller.samples],
        [p.deviation for p in larger.samples],
        cap_photons=cap_photons,
        ratio_cap=ratio_cap,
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


def _validate_grid(grid: SweepGrid, levels: tuple[int, ...]) -> None:
    if grid.cutoff < 4 or grid.points_per_decade < 1:
        raise ValueError("need cutoff >= 4 and a positive sampling density")
    if not 0 < grid.ratio_cap <= 1:
        raise ValueError("need a ratio cap in (0, 1]")
    lower = grid.start_photons
    if lower is not None and (
        not isfinite(lower)
        or lower <= 0
        or len(levels) != 1
        or grid.window_photons is None
    ):
        raise ValueError("a positive start requires a windowed scan of one level")
    start_ratio = grid.start_ratio
    if start_ratio is not None and (
        not isfinite(start_ratio)
        or not 0 < start_ratio < grid.ratio_cap
        or grid.window_photons is None
        or lower is not None
    ):
        raise ValueError("start ratio requires windowing and 0 < start ratio < cap")


def _photon_grids(grid: SweepGrid, limits: dict[int, float]) -> dict[int, _PhotonGrid]:
    grids = {}
    for level, critical in limits.items():
        lower = (
            grid.start_ratio * critical
            if grid.start_ratio is not None
            else grid.start_photons
        )
        cap = grid.ratio_cap * critical
        if lower is not None and lower >= cap:
            raise ValueError("start photons must be below the scan cap")
        grids[level] = _PhotonGrid(grid.points_per_decade, lower, cap)
    return grids


def sweep_cavity(
    root: Path,
    environment: str,
    cavity_name: str,
    *,
    levels: tuple[int, ...],
    grid: SweepGrid,
) -> dict[str, object]:
    """Return raw samples, timing, and convergence evidence per selected level.

    root is simulation_envs; environment/cavity select its default YAML. levels
    are unique members of 0, 1, 2. Dress the cavity once per solver configuration.
    Each level's logarithmic grid ends at ratio_cap times its own n_crit, never
    above n_crit. Compare cutoff and 2*cutoff, and when windowed, also compare the
    base and doubled window at fixed cutoff. For an unfailed scan, convergence
    requires both scans to reach the exact cap and the larger scan's peak error
    plus the maximum curve shift to be <0.05 κ.
    A positive start_photons resumes a windowed scan of one level below its cap.
    Alternatively, start_ratio resumes each selected level at that ratio,
    strictly below ratio_cap. These scans certify only the selected segment.
    Nonpositive or unbounded critical limits raise ValueError.
    """
    if not levels or len(set(levels)) != len(levels) or not set(levels) <= {0, 1, 2}:
        raise ValueError("select one or more distinct levels from 0, 1, 2")
    _validate_grid(grid, levels)
    started = perf_counter()
    case = load_case(root, environment, cavity_name).numeric()
    retained = case.retained
    critical = critical_photon_numbers(
        case.energies_ghz[:retained],
        case.charge[:retained, :retained],
        case.cavity.bare_ghz,
        case.coupling_ghz,
    )
    limits = {level: float(critical.photons[level]) for level in levels}
    if any(not isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError("calibration requires positive finite n_crit,k")
    input_seconds = perf_counter() - started

    scans: dict[int, list[_Scan]] = {level: [] for level in levels}
    dressing_seconds: dict[str, float] = {}
    base_width = grid.window_photons
    wide = None if base_width is None else 2 * base_width
    configurations = [(grid.cutoff, base_width), (2 * grid.cutoff, wide)]
    if base_width is not None:
        configurations.insert(1, (grid.cutoff, wide))
    photon_grids = _photon_grids(grid, limits)
    # Share one ladder slice across all selected levels in this segment.
    lower_mean = min(
        (g.lower for g in photon_grids.values() if g.lower is not None), default=None
    )
    upper_mean = max(g.cap for g in photon_grids.values())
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
                    level,
                    limits[level],
                    photon_grids[level],
                    dressing,
                )
            )
    cells = []
    for level in levels:
        base, *wider, larger = scans[level]
        limit, cap = limits[level], photon_grids[level].cap
        window_comparison = (
            _compare_scans(base, wider[0], limit, cap, grid.ratio_cap)
            if wider
            else None
        )
        comparison = _compare_scans(
            wider[0] if wider else base, larger, limit, cap, grid.ratio_cap
        )
        cells.append(
            asdict(
                _Cell(
                    level,
                    limit,
                    int(critical.neighbors[level]),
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
