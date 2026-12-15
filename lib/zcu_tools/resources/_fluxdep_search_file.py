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
    ParamBounds,
    SearchQuality,
    TransitionResidual,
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
        and nonnegative integer levels. Used frequencies must be supplied and
        any supplied frequencies must be finite. Does not check DB-level limits.
        """
        hdf.text(self.database, "database")
        _check_bounds(self.bounds)
        _check_transitions(self.transitions)
        for name, value in self.transitions.items():
            if name in ("r_f", "sample_f"):
                hdf.number(value, name)
            else:
                if not isinstance(value, list):
                    raise ValueError(f"{name}: expected a list of level pairs")
                for i, j in value:
                    if max(_level(i, name), _level(j, name)) > np.iinfo(np.int64).max:
                        raise ValueError(f"{name}: level index exceeds int64")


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
    """Current EJ/EC/EL tuple in GHz and optional residual summary.

    best_distance is the winning search score in GHz, if available. quality is
    the compact residual summary (including per-transition statistics), or None
    if unavailable. A fit does not assert freshness with respect to other state.
    """

    params: tuple[float, float, float]
    best_distance: float | None = None
    quality: SearchQuality | None = None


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
    bounds = ParamBounds(
        EJ=(hdf.read_number(group, "EJ_min"), hdf.read_number(group, "EJ_max")),
        EC=(hdf.read_number(group, "EC_min"), hdf.read_number(group, "EC_max")),
        EL=(hdf.read_number(group, "EL_min"), hdf.read_number(group, "EL_max")),
    )
    _check_bounds(bounds)
    return bounds


def _check_transitions(transitions: TransitionDict) -> None:
    transition_requires_levels(transitions)
    validate_transition_frequencies(transitions)


def _level(value: object, field: str) -> int:
    index = hdf.integer(value, field)
    if index < 0:
        raise ValueError(f"{field}: negative index or count")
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
        transitions[category] = [
            (_level(i, category), _level(j, category)) for i, j in pairs
        ]
    _check_transitions(transitions)
    return FluxdepSearchSettings(
        database=hdf.text(group.attrs["database"], f"{group.name}/database"),
        bounds=_read_bounds(hdf.group(group, "bounds")),
        transitions=transitions,
    )


def _write_quality(group: h5py.Group, quality: SearchQuality) -> None:
    hdf.write_numbers(
        group, mean=quality.mean, outlier_threshold=quality.outlier_threshold
    )
    group.attrs["outliers"] = _level(quality.outliers, f"{group.name}/outliers")
    residuals = group.create_group("per_transition", track_order=True)
    for index, residual in enumerate(quality.per_transition):
        row = residuals.create_group(f"{index:02d}")
        row.attrs["transition"] = hdf.text(
            residual.transition, f"{row.name}/transition"
        )
        row.attrs["points"] = _level(residual.points, f"{row.name}/points")
        hdf.write_numbers(row, mean=residual.mean, max=residual.max)


def _read_residual(group: h5py.Group) -> TransitionResidual:
    return TransitionResidual(
        transition=hdf.text(group.attrs["transition"], f"{group.name}/transition"),
        points=_level(group.attrs["points"], f"{group.name}/points"),
        mean=hdf.read_optional_number(group, "mean"),
        max=hdf.read_optional_number(group, "max"),
    )


def _read_quality(group: h5py.Group) -> SearchQuality:
    residuals = hdf.group(group, "per_transition")
    names = residuals.keys()
    return SearchQuality(
        mean=hdf.read_number(group, "mean"),
        outliers=_level(group.attrs["outliers"], f"{group.name}/outliers"),
        outlier_threshold=hdf.read_number(group, "outlier_threshold"),
        per_transition=tuple(
            _read_residual(hdf.group(residuals, name)) for name in names
        ),
    )


def write_fit(group: h5py.Group, fit: FluxdepFit) -> None:
    group.attrs["unit"] = "GHz"
    ej, ec, el = fit.params
    hdf.write_numbers(group, EJ=ej, EC=ec, EL=el, best_distance=fit.best_distance)
    if fit.quality is not None:
        _write_quality(group.create_group("quality"), fit.quality)


def read_fit(group: h5py.Group) -> FluxdepFit:
    hdf.require_unit(group, "GHz")
    return FluxdepFit(
        params=(
            hdf.read_number(group, "EJ"),
            hdf.read_number(group, "EC"),
            hdf.read_number(group, "EL"),
        ),
        best_distance=hdf.read_optional_number(group, "best_distance"),
        quality=_read_quality(hdf.group(group, "quality"))
        if "quality" in group
        else None,
    )
