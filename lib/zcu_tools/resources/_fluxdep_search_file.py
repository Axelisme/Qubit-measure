"""Spectrums v3 Filter output, Search inputs and compact fit summary."""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    validate_transition_frequencies,
)
from zcu_tools.analysis.fluxdep.search import (
    ExplainedPoints,
    ParamBounds,
    TransitionPoints,
)
from zcu_tools.analysis.fluxdep.search_models import transition_requires_levels

from . import _fluxdep_hdf5 as hdf


@dataclass(frozen=True, kw_only=True)
class FluxdepSearchSettings:
    """Search inputs, with no requirement that the database be available.

    database is the path as entered. bounds are ordered EJ/EC/EL GHz pairs.
    transitions preserves category pairs and optional r_f/sample_f in GHz.
    Constructing or saving settings does not run Search or discard a fit.
    """

    database: str
    bounds: ParamBounds
    transitions: TransitionDict

    def validate(self) -> None:
        """Raise ValueError for invalid v3 settings, without accessing the database.

        Require a nonempty path, finite ordered bounds, known transition groups
        and nonnegative int64 levels. Used frequencies must be supplied and
        any supplied frequencies must be finite. Does not check DB-level limits.
        """
        hdf.text(self.database, "database")
        _check_bounds(self.bounds)
        transition_requires_levels(self.transitions)
        validate_transition_frequencies(self.transitions)
        for name, value in self.transitions.items():
            if name in ("r_f", "sample_f"):
                hdf.number(value, name)
            else:
                if not isinstance(value, list):
                    raise ValueError(f"{name}: expected a list of level pairs")
                for i, j in value:
                    _level(i, name)
                    _level(j, name)


@dataclass(frozen=True, kw_only=True)
class FluxdepSearchPoints:
    """Paired 1-D points in unfolded reduced flux and GHz, in Search input order.

    These are the normalized coordinates supplied to Search, not recomputed
    from the current masks or the kernel's modulo-one coordinates. Paired empty
    arrays represent a published empty cloud, distinct from no cloud.
    """

    fluxs: NDArray[np.float64]
    freqs_ghz: NDArray[np.float64]


@dataclass(frozen=True, kw_only=True)
class FluxdepFit:
    """Fit parameters in GHz and optional counts of the points they explain.

    params: The fit's (EJ, EC, EL), not necessarily from current settings.
    explained: Total and per-transition point counts, or None when unavailable.
    """

    params: tuple[float, float, float]
    explained: ExplainedPoints | None = None


def _validate_cloud(points: FluxdepSearchPoints) -> None:
    fluxs = hdf.require_array(points.fluxs, "iuf", 1, "search_points/fluxs")
    freqs = hdf.require_array(points.freqs_ghz, "iuf", 1, "search_points/freqs_ghz")
    if fluxs.shape != freqs.shape or not (
        np.isfinite(fluxs).all() and np.isfinite(freqs).all()
    ):
        raise ValueError("search_points: flux and frequency must be paired and finite")


def write_cloud(group: h5py.Group, points: FluxdepSearchPoints) -> None:
    _validate_cloud(points)
    hdf.write_array(group, "fluxs", points.fluxs, "Φ0")
    hdf.write_array(group, "freqs_ghz", points.freqs_ghz, "GHz")


def read_cloud(group: h5py.Group) -> FluxdepSearchPoints:
    points = FluxdepSearchPoints(
        fluxs=hdf.read_array(group, "fluxs", "iuf", 1, unit="Φ0"),
        freqs_ghz=hdf.read_array(group, "freqs_ghz", "iuf", 1, unit="GHz"),
    )
    _validate_cloud(points)
    return points


def _check_bounds(bounds: ParamBounds) -> None:
    for name, (lo, hi) in (("EJ", bounds.EJ), ("EC", bounds.EC), ("EL", bounds.EL)):
        if hdf.number(lo, name) > hdf.number(hi, name):
            raise ValueError(f"{name} bounds must be in increasing order")


def _write_bounds(group: h5py.Group, bounds: ParamBounds) -> None:
    group.attrs["unit"] = "GHz"
    hdf.write_numbers(
        group,
        EJ_min=bounds.EJ[0],
        EJ_max=bounds.EJ[1],
        EC_min=bounds.EC[0],
        EC_max=bounds.EC[1],
        EL_min=bounds.EL[0],
        EL_max=bounds.EL[1],
    )


def _read_bounds(group: h5py.Group) -> ParamBounds:
    hdf.require_unit(group, "GHz")
    return ParamBounds(
        EJ=(hdf.read_number(group, "EJ_min"), hdf.read_number(group, "EJ_max")),
        EC=(hdf.read_number(group, "EC_min"), hdf.read_number(group, "EC_max")),
        EL=(hdf.read_number(group, "EL_min"), hdf.read_number(group, "EL_max")),
    )


def _level(value: object, field: str) -> int:
    index = hdf.integer(value, field)
    if index < 0:
        raise ValueError(f"{field}: negative index or count")
    if index > np.iinfo(np.int64).max:
        raise ValueError(f"{field}: level index exceeds int64")
    return index


def write_settings(group: h5py.Group, settings: FluxdepSearchSettings) -> None:
    settings.validate()
    group.attrs["database"] = settings.database
    group.attrs["unit"] = "GHz"
    _write_bounds(group.create_group("bounds"), settings.bounds)
    transitions = settings.transitions
    hdf.write_numbers(
        group, r_f=transitions.get("r_f"), sample_f=transitions.get("sample_f")
    )
    stored = group.create_group("transitions", track_order=True)
    for category, pairs in transitions.items():
        if isinstance(pairs, list):
            stored.create_dataset(
                category, data=np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
            )


def read_settings(group: h5py.Group) -> FluxdepSearchSettings:
    hdf.require_unit(group, "GHz")
    transitions: TransitionDict = {}
    stored = hdf.group(group, "transitions")
    if (r_f := hdf.read_optional_number(group, "r_f")) is not None:
        transitions["r_f"] = r_f
    if (sample_f := hdf.read_optional_number(group, "sample_f")) is not None:
        transitions["sample_f"] = sample_f
    for category in list(stored.keys()):
        pairs = hdf.read_array(stored, category, "iu", 2)
        if category in ("r_f", "sample_f") or pairs.shape[1] != 2:
            raise ValueError(
                f"{stored.name}/{category}: expected a transition category with two columns"
            )
        transitions[category] = [(int(i), int(j)) for i, j in pairs]
    settings = FluxdepSearchSettings(
        database=hdf.text(group.attrs["database"], f"{group.name}/database"),
        bounds=_read_bounds(hdf.group(group, "bounds")),
        transitions=transitions,
    )
    settings.validate()
    return settings


def _write_explained(group: h5py.Group, explained: ExplainedPoints) -> None:
    group.attrs["points"] = _level(explained.points, f"{group.name}/points")
    group.attrs["total"] = _level(explained.total, f"{group.name}/total")
    transitions = group.create_group("per_transition", track_order=True)
    for index, transition in enumerate(explained.per_transition):
        row = transitions.create_group(f"{index:02d}")
        row.attrs["transition"] = hdf.text(
            transition.transition, f"{row.name}/transition"
        )
        row.attrs["points"] = _level(transition.points, f"{row.name}/points")


def _read_transition_points(group: h5py.Group) -> TransitionPoints:
    return TransitionPoints(
        transition=hdf.text(group.attrs["transition"], f"{group.name}/transition"),
        points=_level(group.attrs["points"], f"{group.name}/points"),
    )


def _read_explained(group: h5py.Group) -> ExplainedPoints:
    transitions = hdf.group(group, "per_transition")
    names = transitions.keys()
    return ExplainedPoints(
        points=_level(group.attrs["points"], f"{group.name}/points"),
        total=_level(group.attrs["total"], f"{group.name}/total"),
        per_transition=tuple(
            _read_transition_points(hdf.group(transitions, name)) for name in names
        ),
    )


def write_fit(group: h5py.Group, fit: FluxdepFit) -> None:
    """Write GHz parameters and available point counts into a new fit group."""
    group.attrs["unit"] = "GHz"
    ej, ec, el = fit.params
    hdf.write_numbers(group, EJ=ej, EC=ec, EL=el)
    if fit.explained is not None:
        _write_explained(group.create_group("explained"), fit.explained)


def read_fit(group: h5py.Group) -> FluxdepFit:
    """Read GHz parameters and optional point counts, ignoring old fit fields."""
    hdf.require_unit(group, "GHz")
    return FluxdepFit(
        params=(
            hdf.read_number(group, "EJ"),
            hdf.read_number(group, "EC"),
            hdf.read_number(group, "EL"),
        ),
        explained=_read_explained(hdf.group(group, "explained"))
        if "explained" in group
        else None,
    )
