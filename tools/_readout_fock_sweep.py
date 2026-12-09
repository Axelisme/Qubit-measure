"""Run one default-cavity Fock calibration over preset-drive photon levels."""

from dataclasses import asdict, dataclass
from math import ceil, floor, log10, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import gammainc, gammaln
from zcu_tools.simulators.readout_limits import (
    critical_photon_numbers,
    steady_state_photons,
)

from tools._readout_fock_branch import FockLadders, dressed_ladders, stationary_pointer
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
    """The smaller Fock cutoff and log-grid density shared by both sweeps."""

    cutoff: int
    points_per_decade: int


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
    seconds: float
    samples: list[_Point]
    crossing: Crossing | None


@dataclass(frozen=True)
class _Cell:
    level: int
    reference: int | None
    branches: dict[int, BranchScale]
    limiting_neighbors: dict[int, int]
    scans: tuple[_Scan, _Scan]
    comparison: CutoffComparison


def _scan(
    case: NumericCase,
    ladders: FockLadders,
    group: tuple[int, int | None],
    critical: float,
    unit_photons: float,
    points_per_decade: int,
) -> _Scan:
    start = perf_counter()
    level, reference = group
    cavity = case.cavity
    cutoff = ladders.energies_ghz.shape[1]
    indices = np.arange(cutoff)
    photon_numbers = indices[:-1]
    log_factorial = gammaln(photon_numbers + 1)
    pull_by_photon = np.diff(ladders.energies_ghz[level]) - cavity.bare_ghz
    rotating = (
        2
        * np.pi
        * (
            ladders.energies_ghz
            - ladders.energies_ghz[:, :1]
            - cavity.drive_ghz * indices
        )
    )
    per_unit_drive = sqrt(cavity.external_per_ns / 2)
    linear_response = per_unit_drive / (
        cavity.kappa_per_ns / 2 + 2j * np.pi * (case.dispersive_ghz - cavity.drive_ghz)
    )
    linear_separation = (
        None
        if reference is None
        else float(abs(linear_response[level] - linear_response[reference]))
    )
    linear_pull = float(case.dispersive_ghz[level] - cavity.bare_ghz)

    # Use the same logarithmic grid at both cutoffs. Stop when a crossing is
    # bracketed or the Poisson part of the pull is no longer resolved.
    first = floor(log10(min(1e-3, critical * 1e-5)) * points_per_decade)
    last = ceil(log10(cutoff) * points_per_decade)
    samples: list[_Point] = []
    crossing = None
    measured = [level] if reference is None else [level, reference]
    for index in range(first, last + 1):
        photons = 10.0 ** (index / points_per_decade)
        tail = float(gammainc(cutoff - 1, photons))
        if tail > 1e-6:
            break
        amplitude = sqrt(photons / unit_photons)
        fock_iq = None
        if reference is not None:
            pointers = [
                stationary_pointer(
                    rotating[k],
                    amplitude * per_unit_drive,
                    cavity.kappa_per_ns,
                    transitions=ladders.transitions[k],
                )
                for k in measured
            ]
            fock_iq = abs(pointers[0] - pointers[1])
        poisson = np.exp(-photons + photon_numbers * np.log(photons) - log_factorial)
        fock_pull = float((poisson @ pull_by_photon) / poisson.sum())
        fock = Response(fock_pull, fock_iq)
        dispersive = Response(
            linear_pull,
            None if linear_separation is None else amplitude * linear_separation,
        )
        deviation = response_deviation(photons, fock, dispersive)
        mean_overlap = float(ladders.overlap[measured, round(photons)].min())
        samples.append(
            _Point(deviation, amplitude, fock, dispersive, tail, mean_overlap)
        )
        crossing = find_crossing([sample.deviation for sample in samples[-2:]])
        if crossing is not None:
            break
    return _Scan(cutoff, perf_counter() - start, samples, crossing)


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
    Relative responses require a driven cavity and nonzero dispersive values.
    Nonpositive or unbounded critical limits raise ValueError.
    """
    if not levels or len(set(levels)) != len(levels) or not set(levels) <= {0, 1, 2}:
        raise ValueError("select one or more distinct levels from 0, 1, 2")
    if grid.cutoff < 4 or grid.points_per_decade < 1:
        raise ValueError("need cutoff >= 4 and a positive sampling density")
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

    scans: dict[int, list[_Scan]] = {level: [] for level in levels}
    dressing_seconds: dict[int, float] = {}
    for photon_cutoff in (grid.cutoff, 2 * grid.cutoff):
        dressing_started = perf_counter()
        ladders = dressed_ladders(
            case.energies_ghz,
            case.coupling_ghz * case.charge,
            case.cavity.bare_ghz,
            photon_cutoff,
        )
        dressing_seconds[photon_cutoff] = perf_counter() - dressing_started
        for level in levels:
            scans[level].append(
                _scan(
                    case,
                    ladders,
                    groups[level],
                    float(critical.photons[level]),
                    float(unit_photons[level]),
                    grid.points_per_decade,
                )
            )
    cells = []
    for level in levels:
        smaller, larger = scans[level]
        branches = {
            branch: BranchScale(
                float(critical.photons[branch]),
                float(unit_photons[branch] / unit_photons[level]),
            )
            for branch in groups[level]
            if branch is not None
        }
        cells.append(
            asdict(
                _Cell(
                    level,
                    references[level],
                    branches,
                    {branch: int(critical.neighbors[branch]) for branch in branches},
                    (smaller, larger),
                    compare_cutoffs(
                        smaller.crossing, larger.crossing, tuple(branches.values())
                    ),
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
        "input_seconds": input_seconds,
        "dressing_seconds": dressing_seconds,
        "total_seconds": perf_counter() - started,
        "cells": cells,
    }
