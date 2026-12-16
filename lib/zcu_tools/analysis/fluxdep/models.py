from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import NotRequired

import numpy as np
from numpy.typing import NDArray
from typing_extensions import TypedDict  # extra_items (PEP 728) not in stdlib 3.13

from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.simulate.fluxonium import calculate_energy_vs_flux


class TransitionDict(TypedDict, extra_items=list[tuple[int, int]]):
    r_f: NotRequired[float]
    sample_f: NotRequired[float]


class NativePoints(TypedDict):
    """Paired annotated points, sorted by device value."""

    dev_values: NDArray[np.float64]  # Native units of the scanned device.
    freqs: NDArray[np.float64]  # Frequencies in GHz.


class PointsData(NativePoints):
    """Checkpoint point arrays, including the calibrated reduced flux axis."""

    fluxs: NDArray[np.float64]


class DeviceSnapshotValue(TypedDict):
    """One device's fixed native value and its nonempty unit at acquisition."""

    value: float
    unit: str


class SpectrumResult(TypedDict):
    """Processed spectrum with its acquisition-specific affine flux mapping.

    offset is reduced flux at zero scanned-device value, including all fixed
    devices and flux jumps. period is the signed nonzero native span per Φ0.
    device names the scanned instrument; unit describes its native axis.
    spectrum and points retain their stored arrays, including reduced fluxs.
    type optionally identifies the picker. device_snapshot optionally preserves
    acquisition values, never additional contributions to this affine mapping.
    """

    type: NotRequired[str]
    offset: float
    period: float
    device: str
    unit: str
    device_snapshot: NotRequired[dict[str, DeviceSnapshotValue]]
    spectrum: SpectrumData
    points: PointsData


def spectrum_device_value_at_flux(spectrum: SpectrumResult, *, flux: float) -> float:
    """Return the scanned device value in spectrum's native axis unit.

    flux and the dataset's zero-device offset are in Phi0. The signed period
    is in native device units per Phi0. The offset already includes other
    devices and flux jumps; do not add the acquisition snapshot again.
    Raise ValueError for a nonfinite flux, offset, period or projected value,
    or a zero period.
    """
    offset, period = spectrum["offset"], spectrum["period"]
    if not isfinite(flux):
        raise ValueError("flux must be finite")
    if not isfinite(offset):
        raise ValueError("spectrum offset must be finite")
    if not isfinite(period) or period == 0.0:
        raise ValueError("spectrum period must be finite and nonzero")
    value = (flux - offset) * period
    if not isfinite(value):
        raise ValueError("projected spectrum device value must be finite")
    return value


def fit_model_energies(
    params: tuple[float, float, float],
    fluxs: NDArray[np.float64],
    transitions: Sequence[TransitionDict],
) -> NDArray[np.float64]:
    """Simulate absolute GHz energies for EJ/EC/EL in GHz and reduced fluxs.

    Each row corresponds to one input flux, in input order. Simulate at least
    15 levels and enough for every transition set listed, with cutoff 40.
    Unknown transition categories raise ValueError; solver errors propagate.
    """
    # The compiler uses the transition types and validation defined here.
    from zcu_tools.analysis.fluxdep.search_models import count_max_evals

    levels = max(15, max(map(count_max_evals, transitions), default=0))
    _, energies = calculate_energy_vs_flux(params, fluxs, cutoff=40, evals_count=levels)
    return energies


def transitions_with_freqs(
    transitions: TransitionDict,
    r_f: float | None,
    sample_f: float | None,
) -> TransitionDict:
    """A copy of ``transitions`` with r_f / sample_f keys added when provided.

    Frequencies are in GHz. None leaves an existing key alone and does not add
    a missing key. This does not validate the resulting transition set.
    """
    out = transitions.copy()
    if r_f is not None:
        out["r_f"] = r_f
    if sample_f is not None:
        out["sample_f"] = sample_f
    return out


def validate_transition_frequencies(transitions: TransitionDict) -> None:
    """Raise ValueError when a non-empty category lacks its frequency.

    Side-band categories (blue side, red side, mirror blue, mirror red) need
    r_f. Every mirror category (mirror, mirror blue, mirror red, mirror{n})
    needs sample_f. Empty categories need nothing.
    """
    if (
        any(
            transitions.get(name, [])
            for name in ("blue side", "red side", "mirror blue", "mirror red")
        )
        and "r_f" not in transitions
    ):
        raise ValueError(
            "r_f is required for blue side, red side, mirror blue, and mirror red transitions"
        )
    if (
        any("mirror" in name and pairs for name, pairs in transitions.items())
        and "sample_f" not in transitions
    ):
        raise ValueError("sample_f is required for mirror transitions")


def energy2linearform(
    energies: NDArray[np.float64], transitions: TransitionDict
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (B, C) so scaling energies by a gives frequencies abs(a*B + C).

    energies has shape (flux points, levels) in GHz. transitions selects
    supported categories and zero-based level pairs, with offsets in GHz.
    Supply enough levels for all indices and multiphoton orders. Missing
    required offsets raise ValueError; out-of-range indices raise IndexError.
    B and C have shape (flux points, selected transitions), in GHz, in the
    same column order as energy2transition. No labels are returned here.
    """
    N, M = energies.shape
    K = sum(len(v) for v in transitions.values() if isinstance(v, list))
    Bs = np.empty((N, K))
    Cs = np.empty((N, K))

    validate_transition_frequencies(transitions)
    r_f = transitions.get("r_f", 0.0)
    sample_f = transitions.get("sample_f", 0.0)

    idx = 0
    for i, j in transitions.get("transitions", []):  # E = E_ji
        Bs[:, idx] = energies[:, j] - energies[:, i]
        Cs[:, idx] = 0.0
        idx += 1
    for i, j in transitions.get("blue side", []):  # E = E_ji + r_f
        Bs[:, idx] = energies[:, j] - energies[:, i]
        Cs[:, idx] = r_f
        idx += 1
    for i, j in transitions.get("red side", []):  # E = abs(r_f - E_ji)
        Bs[:, idx] = -1 * (energies[:, j] - energies[:, i])
        Cs[:, idx] = r_f
        idx += 1
    for i, j in transitions.get("mirror", []):  # E = sample_f - E_ji
        Bs[:, idx] = -1 * (energies[:, j] - energies[:, i])
        Cs[:, idx] = sample_f
        idx += 1
    for i, j in transitions.get("mirror blue", []):  # E = sample_f - E_ji - r_f
        Bs[:, idx] = -1 * (energies[:, j] - energies[:, i])
        Cs[:, idx] = sample_f - r_f
        idx += 1
    for i, j in transitions.get("mirror red", []):  # E = sample_f - r_f + E_ji
        Bs[:, idx] = energies[:, j] - energies[:, i]
        Cs[:, idx] = sample_f - r_f
        idx += 1

    for n in range(2, M):
        # Transition N
        for i, j in transitions.get(f"transitions{n}", []):  # E = E_ji / n
            Bs[:, idx] = (energies[:, j] - energies[:, i]) / n
            Cs[:, idx] = 0.0
            idx += 1

        # Mirror N
        for i, j in transitions.get(f"mirror{n}", []):  # E = sample_f - E_ji / n
            Bs[:, idx] = -(energies[:, j] - energies[:, i]) / n
            Cs[:, idx] = sample_f
            idx += 1

    return Bs, Cs


def energy2transition(
    energies: NDArray[np.float64], transitions: TransitionDict
) -> tuple[NDArray[np.float64], list[str]]:
    """Return transition frequencies in GHz and one label per frequency column.

    energies and transitions follow energy2linearform's shape, category and
    level requirements; its validation errors propagate. Frequencies are
    abs(B + C) in the same order as the coefficient columns.

    When adding a category, keep these labels and the coefficients in sync
    with search_models.count_max_evals and its search-side projection.
    """
    _, M = energies.shape

    B, C = energy2linearform(energies, transitions)
    fs = np.abs(B + C)
    names = []
    for i, j in transitions.get("transitions", []):  # E = E_ji
        names.append(f"{i} -> {j}")
    for i, j in transitions.get("blue side", []):  # E = E_ji + r_f
        names.append(f"{i} -> {j} blue side")
    for i, j in transitions.get("red side", []):  # E = abs(E_ji - r_f)
        names.append(f"{i} -> {j} red side")
    for i, j in transitions.get("mirror", []):  # E = sample_f - E_ji
        names.append(f"{i} -> {j} mirror")
    for i, j in transitions.get("mirror blue", []):  # E = sample_f - E_ji - r_f
        names.append(f"{i} -> {j} mirror blue")
    for i, j in transitions.get("mirror red", []):  # E = sample_f - r_f + E_ji
        names.append(f"{i} -> {j} mirror red")
    for n in range(2, M):
        for i, j in transitions.get(f"transitions{n}", []):  # E = E_ji / n
            names.append(f"{n} {i} -> {j}")
        for i, j in transitions.get(f"mirror{n}", []):  # E = sample_f - E_ji / n
            names.append(f"{n} {i} -> {j} mirror")

    return fs, names
