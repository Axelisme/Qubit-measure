"""Compare each level's own Fock pull with the static dispersive pull."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, floor, isfinite, log10, sqrt, tau
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammainc, gammaincc, gammaln
from scipy.stats import poisson as poisson_distribution
from zcu_tools.simulators.readout_limits import critical_photon_numbers

from tools._readout_fock_branch import FockLadders, dressed_ladders, window_stride
from tools._readout_fock_inputs import Cavity, NumericCase, load_case
from tools._readout_fock_sampling import (
    WindowCache,
    WindowCoverage,
    refine_occupations,
    sample_occupations,
)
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

    start_photons resumes each level's windowed scan at the same mean photon
    occupation. start_ratio resumes each level at the same nbar/n_crit. The
    upper endpoint is each level's ratio_cap times n_crit, limited by an
    optional common stop_photons.
    """

    cutoff: int
    points_per_decade: int
    window_photons: int | None = None
    ratio_cap: float = 1.0
    start_photons: float | None = None
    start_ratio: float | None = None
    stop_photons: float | None = None
    window_sample_every: int = 4


@dataclass(frozen=True)
class _PhotonGrid:
    density: int
    lower: float | None
    cap: float
    ratio_cap: float
    critical: float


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
    log_samples: list[Deviation] | None
    comparison: CutoffComparison
    window_comparison: CutoffComparison | None


@dataclass(frozen=True)
class WindowCutoffCheck:
    """Window support checked against the caller's global photon cutoff.

    photon_span is the half-open range of photon labels needed for the sampled
    means. minimum_cutoff is the smallest cutoff that keeps both window halos.
    """

    photon_span: tuple[int, int]
    minimum_cutoff: int


@dataclass(frozen=True)
class CavitySweep:
    """One cavity's calibration result, serialized as JSON by the CLI.

    environment and cavity_name identify the selected case; cavity gives its
    bare frequency and decay rates, dispersive_ghz the three dressed frequencies.
    parent_levels and retained_levels give the Fock and runtime qubit basis sizes.
    points_per_decade, ratio_cap and optional start/stop settings give the scan
    grid; missing endpoints are None. window_sample_every, window_sampling and
    window_cutoff_check describe the wide-window stride sampling and halo check,
    or are None for dense scans. Times are wall seconds: input_seconds for the
    circuit and limits, dressing_seconds by cutoff:width (None means dense),
    and total_seconds for the whole sweep. cells holds scan and convergence
    evidence for each requested level, in request order.
    """

    environment: str
    cavity_name: str
    cavity: Cavity
    dispersive_ghz: list[float]
    parent_levels: int
    retained_levels: int
    points_per_decade: int
    ratio_cap: float
    start_photons: float | None
    start_ratio: float | None
    stop_photons: float | None
    window_sample_every: int | None
    window_sampling: WindowCoverage | None
    input_seconds: float
    dressing_seconds: dict[str, float]
    window_cutoff_check: WindowCutoffCheck | None
    total_seconds: float
    cells: list[_Cell]


def _occupations(grid: _PhotonGrid) -> list[float]:
    lower, cap = grid.lower, grid.cap
    # Append the exact cap instead of overshooting it by a log-grid step.
    density = grid.density
    if lower is None:
        first = floor(log10(min(1e-3, cap, grid.critical * 1e-5)) * density)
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
    return occupations


def _resolve_poisson_scale(occupations: list[float]) -> list[float]:
    resolved = [occupations[0]]
    for left, right in pairwise(occupations):
        # Bound every subdivision by half the standard deviation at the
        # left endpoint; sqrt(nbar) only grows over the interval.
        pieces = ceil(2 * (right - left) / sqrt(left))
        resolved.extend(left + (right - left) * (i / pieces) for i in range(1, pieces))
        resolved.append(right)
    return resolved


@dataclass(frozen=True)
class _Pulls:
    first: int
    numbers: NDArray[np.int64]
    log_factorial: NDArray[np.float64]
    pulls_ghz: NDArray[np.float64]
    overlap: NDArray[np.float64]
    dispersive_ghz: float
    linewidth_ghz: float

    def __call__(self, photons: float) -> _Point | None:
        tail = float(gammainc(self.first + len(self.numbers), photons))
        if self.first:
            tail += float(gammaincc(self.first, photons))
        if tail > 1e-6:
            return None
        poisson = np.exp(-photons + self.numbers * np.log(photons) - self.log_factorial)
        fock = float(np.dot(poisson, self.pulls_ghz) / poisson.sum())
        deviation = response_deviation(
            photons, fock, self.dispersive_ghz, linewidth_ghz=self.linewidth_ghz
        )
        mean_overlap = float(self.overlap[round(photons) - self.first])
        return _Point(deviation, fock, self.dispersive_ghz, tail, mean_overlap)


def _pulls(
    case: NumericCase,
    energies: NDArray[np.float64],
    overlap: NDArray[np.float64],
    level: int,
    span: tuple[int, int],
) -> _Pulls:
    first, last = span
    numbers = np.arange(first, last - 1)
    return _Pulls(
        first,
        numbers,
        gammaln(numbers + 1),
        np.diff(energies) - case.cavity.bare_ghz,
        overlap,
        float(case.dispersive_ghz[level] - case.cavity.bare_ghz),
        case.cavity.kappa_per_ns / tau,
    )


def _scan(
    case: NumericCase,
    ladders: FockLadders,
    level: int,
    occupations: list[float],
    dressing: _Dressing,
) -> _Scan:
    start = perf_counter()
    pulls = _pulls(
        case,
        ladders.energies_ghz[level],
        ladders.overlap[level],
        level,
        dressing.span or (0, dressing.cutoff),
    )
    samples: list[_Point] = []
    crossing = None
    reached_cap = False
    for photons in occupations:
        point = pulls(photons)
        if point is None:
            break
        samples.append(point)
        crossing = find_crossing([sample.deviation for sample in samples[-2:]])
        reached_cap = photons == occupations[-1]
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
    *,
    peak_floor_over_kappa: float = 0.0,
) -> CutoffComparison:
    if (
        smaller.crossing is not None
        or larger.crossing is not None
        or not (smaller.reached_cap and larger.reached_cap)
    ):
        return compare_cutoffs(smaller.crossing, larger.crossing, critical)

    wider_occupations = {p.deviation.photons for p in larger.samples}
    return compare_unfailed(
        [
            p.deviation
            for p in smaller.samples
            if p.deviation.photons in wider_occupations
        ],
        [p.deviation for p in larger.samples],
        cap_photons=cap_photons,
        ratio_cap=ratio_cap,
        peak_floor_over_kappa=peak_floor_over_kappa,
    )


def _poisson_span(lower: float | None, upper: float) -> tuple[int, int]:
    # Restrict only the returned columns. The eigensolver still uses the
    # same aligned windows and halos.
    return (
        0 if lower is None else int(poisson_distribution.ppf(1e-13, lower)),
        int(poisson_distribution.isf(1e-13, upper)) + 2,
    )


def _crossing_occupations(base: _Scan, grid: _PhotonGrid) -> list[float]:
    assert base.crossing is not None
    occupations = _occupations(grid)
    failed = base.samples[-1].deviation.photons
    # Allow the crossing to move to a later full-grid bracket; keep W32
    # support at least three standard deviations past the failing occupation.
    thru = max(1.05 * base.crossing.photons, failed + 3 * sqrt(failed))
    return occupations[: bisect_left(occupations, thru) + 1]


def _sample_wide(
    case: NumericCase,
    dressing: _Dressing,
    log_scans: dict[int, _Scan],
    resolved_scans: dict[int, _Scan],
    photon_grids: dict[int, _PhotonGrid],
    every: int,
) -> tuple[dict[int, _Scan], WindowCoverage, float]:
    assert dressing.span is not None and dressing.width is not None
    cache = WindowCache(dressing.span, dressing.width)
    base = {k: [p.deviation for p in scan.samples] for k, scan in log_scans.items()}
    occupations = {
        k: _crossing_occupations(scan, photon_grids[k])
        if scan.crossing
        else [p.photons for p in base[k]]
        for k, scan in log_scans.items()
    }
    picked = {
        k: set(range(len(xs)))
        if log_scans[k].crossing
        else sample_occupations(base[k], cache.stride, every)
        for k, xs in occupations.items()
    }
    plan = _WidePlan(base, occupations, picked)
    scans, elapsed = _measure_wide(case, dressing, cache, plan, photon_grids)

    # Keep both selection and margin-triggered refinement on the original grid.
    # Only the resolved crossing endpoints may ask for extra blocks.
    brackets = {
        k: [p.deviation for p in scan.samples[-2:]]
        for k, scan in resolved_scans.items()
        if scan.crossing is not None
    }
    if brackets:
        bracket_plan = _WidePlan(
            brackets,
            {k: [p.photons for p in points] for k, points in brackets.items()},
            {k: set(range(len(points))) for k, points in brackets.items()},
        )
        checks, extra = _measure_wide(case, dressing, cache, bracket_plan, photon_grids)
        elapsed += extra
        for k, check in checks.items():
            scans[k] = _merge_bracket(scans[k], check)
    return scans, cache.coverage(), elapsed


def _merge_bracket(log_scan: _Scan, bracket: _Scan) -> _Scan:
    samples = {p.deviation.photons: p for p in (*log_scan.samples, *bracket.samples)}
    chosen = log_scan
    if bracket.crossing is not None and (
        log_scan.crossing is None
        or (
            bracket.crossing.bracket_low_photons is not None
            and bracket.samples[-1].deviation.photons
            <= log_scan.samples[-1].deviation.photons
        )
    ):
        chosen = bracket
    if chosen.crossing is not None:
        stop = chosen.samples[-1].deviation.photons
        samples = {n: p for n, p in samples.items() if n <= stop}
    return replace(
        chosen,
        samples=[samples[n] for n in sorted(samples)],
        seconds=log_scan.seconds + bracket.seconds,
    )


@dataclass(frozen=True)
class _WidePlan:
    base: dict[int, list[Deviation]]
    occupations: dict[int, list[float]]
    picked: dict[int, set[int]]


def _measure_wide(
    case: NumericCase,
    dressing: _Dressing,
    cache: WindowCache,
    plan: _WidePlan,
    photon_grids: dict[int, _PhotonGrid],
) -> tuple[dict[int, _Scan], float]:
    base, occupations, picked = plan.base, plan.occupations, plan.picked
    results: dict[int, dict[int, _Point]] = {k: {} for k in picked}
    seconds = {k: 0.0 for k in picked}
    dressing_seconds = 0.0
    while any(picked[k] - results[k].keys() for k in picked):
        pending = {
            k: {i: _poisson_span(xs[i], xs[i]) for i in picked[k] - results[k].keys()}
            for k, xs in occupations.items()
        }
        started = perf_counter()
        cache.populate(
            (span for level in pending.values() for span in level.values()),
            lambda span: dressed_ladders(
                case.energies_ghz,
                case.coupling_ghz * case.charge,
                case.cavity.bare_ghz,
                dressing.cutoff,
                window_photons=dressing.width,
                photon_span=span,
            ),
        )
        dressing_seconds += perf_counter() - started
        for k, indices in pending.items():
            started = perf_counter()
            for i, span in indices.items():
                energies, overlap = cache.ladder(k, span)
                sample = _pulls(case, energies, overlap, k, span)(occupations[k][i])
                if sample is None:
                    raise ValueError("sampled window does not cover its Poisson tail")
                results[k][i] = sample
            if len(picked[k]) < len(occupations[k]):
                picked[k].update(
                    refine_occupations(
                        base[k],
                        {i: p.deviation for i, p in results[k].items()},
                        cache.stride,
                    )
                )
            seconds[k] += perf_counter() - started
    scans = {
        k: _summarize_wide(samples, dressing, photon_grids[k].cap, seconds[k])
        for k, samples in results.items()
    }
    return scans, dressing_seconds


def _summarize_wide(
    samples: dict[int, _Point],
    dressing: _Dressing,
    cap: float,
    seconds: float,
) -> _Scan:
    kept = []
    crossing = None
    for i, point in sorted(samples.items()):
        kept.append(point)
        previous = [samples[i - 1].deviation] if i - 1 in samples else []
        crossing = find_crossing([*previous, point.deviation])
        if crossing is not None:
            break
    return _Scan(
        dressing.cutoff,
        dressing.width,
        seconds,
        kept,
        crossing,
        bool(kept and kept[-1].deviation.photons == cap),
    )


def _minimum_window_cutoff(last: int, width: int) -> int:
    halo = width // 4
    stride = window_stride(width)
    last_block_stop = ((last + stride - 1) // stride) * stride
    # The bands extend to the end of the aligned stride even if only one
    # label in that stride is requested. Keep the boundary assignment label.
    return max(last + halo + 2, last_block_stop + halo)


def _validate_grid(grid: SweepGrid) -> None:
    if grid.cutoff < 4 or grid.points_per_decade < 1 or grid.window_sample_every < 1:
        raise ValueError("need cutoff >= 4 and positive sampling densities")
    if not 0 < grid.ratio_cap <= 1:
        raise ValueError("need a ratio cap in (0, 1]")
    lower = grid.start_photons
    if lower is not None and (
        not isfinite(lower) or lower <= 0 or grid.window_photons is None
    ):
        raise ValueError("a positive start requires a windowed scan")
    stop = grid.stop_photons
    if stop is not None and (
        not isfinite(stop) or stop <= 0 or grid.window_photons is None
    ):
        raise ValueError("a positive absolute stop requires a windowed scan")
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
        ratio_cap = grid.ratio_cap
        cap = ratio_cap * critical
        if grid.stop_photons is not None and grid.stop_photons < cap:
            cap = grid.stop_photons
            ratio_cap = cap / critical
        if lower is not None and lower >= cap:
            raise ValueError(
                f"start photons must be below the scan cap for level {level}"
            )
        grids[level] = _PhotonGrid(
            grid.points_per_decade, lower, cap, ratio_cap, critical
        )
    return grids


def _summarize_cell(
    level: int,
    grid: _PhotonGrid,
    neighbor: int,
    scans: tuple[_Scan, ...],
    log_scan: _Scan | None,
) -> _Cell:
    base, larger = scans
    window_comparison = None
    smaller_cutoff = base
    peak_floor = 0.0
    if log_scan is not None:
        peak_floor = max((abs(p.deviation.pull) for p in base.samples), default=0.0)
        window_comparison = _compare_scans(
            base,
            larger,
            grid.critical,
            grid.cap,
            grid.ratio_cap,
            peak_floor_over_kappa=peak_floor,
        )
        # The cutoff guard checked all band edges; 2N would give the same trace.
        smaller_cutoff = larger
    comparison = _compare_scans(
        smaller_cutoff,
        larger,
        grid.critical,
        grid.cap,
        grid.ratio_cap,
        peak_floor_over_kappa=peak_floor,
    )
    return _Cell(
        level,
        grid.critical,
        neighbor,
        scans,
        [p.deviation for p in log_scan.samples] if log_scan is not None else None,
        comparison,
        window_comparison,
    )


def sweep_cavity(
    root: Path,
    environment: str,
    cavity_name: str,
    *,
    levels: tuple[int, ...],
    grid: SweepGrid,
) -> CavitySweep:
    """Return raw samples, timing, and convergence evidence per selected level.

    root is simulation_envs; environment/cavity select its default YAML. levels
    are unique members of 0, 1, 2. Dress the cavity once per solver configuration.
    Each level's logarithmic grid ends at ratio_cap times its own n_crit, never
    above n_crit. Compare cutoff and 2*cutoff in dense mode. In windowed mode,
    resolve the base window at steps no larger than sqrt(nbar)/2 and keep its
    original log grid as log_samples in each cell. The doubled window samples
    the log grid and the resolved crossing bracket. Reject a cutoff that clips
    either halo. For an unfailed scan, both scans must reach the exact cap, and
    the larger configuration's peak plus the maximum curve shift must be
    <0.05 κ. In windowed mode also include the resolved base peak in the bound.
    Absolute start and stop occupations define a shared windowed segment;
    each selected level ends at its own cap if that comes first. Alternatively,
    start_ratio resumes each selected level at that ratio, strictly below its
    cap. These scans certify only the selected segment.
    Nonpositive or unbounded critical limits raise ValueError.
    """
    if not levels or len(set(levels)) != len(levels) or not set(levels) <= {0, 1, 2}:
        raise ValueError("select one or more distinct levels from 0, 1, 2")
    _validate_grid(grid)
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
    log_scans: dict[int, _Scan] = {}
    dressing_seconds: dict[str, float] = {}
    window_sampling = None
    base_width = grid.window_photons
    wide = None if base_width is None else 2 * base_width
    photon_grids = _photon_grids(grid, limits)
    # Share one ladder slice across all selected levels in this segment.
    lower_mean = min(
        (g.lower for g in photon_grids.values() if g.lower is not None), default=None
    )
    upper_mean = max(g.cap for g in photon_grids.values())
    span = None
    cutoff_check = None
    if base_width is not None and wide is not None:
        span = _poisson_span(lower_mean, upper_mean)
        minimum_cutoff = max(
            _minimum_window_cutoff(span[1], w) for w in (base_width, wide)
        )
        if grid.cutoff < minimum_cutoff:
            raise ValueError(
                f"cutoff must be at least {minimum_cutoff} to keep the window halos"
            )
        cutoff_check = WindowCutoffCheck(span, minimum_cutoff)
        configurations = [(grid.cutoff, base_width)]
    else:
        configurations = [(grid.cutoff, None), (2 * grid.cutoff, None)]
    for photon_cutoff, width in configurations:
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
            occupations = _occupations(photon_grids[level])
            if width is not None:
                # Keep the original log grid through its own crossing, even
                # when the resolved curve finds a crossing earlier.
                log_scans[level] = _scan(case, ladders, level, occupations, dressing)
                occupations = _resolve_poisson_scale(occupations)
            scans[level].append(_scan(case, ladders, level, occupations, dressing))
    if wide is not None:
        wide_scans, window_sampling, elapsed = _sample_wide(
            case,
            _Dressing(grid.cutoff, wide, span),
            log_scans,
            {k: s[0] for k, s in scans.items()},
            photon_grids,
            grid.window_sample_every,
        )
        dressing_seconds[f"{grid.cutoff}:{wide}"] = elapsed
        for level in levels:
            scans[level].append(wide_scans[level])
    cells = [
        _summarize_cell(
            level,
            photon_grids[level],
            int(critical.neighbors[level]),
            tuple(scans[level]),
            log_scans.get(level),
        )
        for level in levels
    ]
    return CavitySweep(
        environment=environment,
        cavity_name=cavity_name,
        cavity=case.cavity,
        dispersive_ghz=case.dispersive_ghz.tolist(),
        parent_levels=len(case.energies_ghz),
        retained_levels=retained,
        points_per_decade=grid.points_per_decade,
        ratio_cap=grid.ratio_cap,
        start_photons=grid.start_photons,
        start_ratio=grid.start_ratio,
        stop_photons=grid.stop_photons,
        window_sample_every=grid.window_sample_every if wide is not None else None,
        window_sampling=window_sampling,
        input_seconds=input_seconds,
        dressing_seconds=dressing_seconds,
        window_cutoff_check=cutoff_check,
        total_seconds=perf_counter() - started,
        cells=cells,
    )
