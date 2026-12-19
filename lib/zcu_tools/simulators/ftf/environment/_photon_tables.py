"""Environment-lifetime storage for deterministic fixed-DC photon tables."""

from collections import OrderedDict
from math import isfinite

from zcu_tools.simulators.ftf.physics import (
    PHOTON_CEILINGS,
    JointModel,
    JointParameters,
    PhotonTransitions,
    Resonator,
)


class PhotonTableCache:
    """Keep tables for the latest 1000 physical DC points, by cavity and ceiling.

    Set fixed_losses only for sources configured without acquisition drift.
    Only these sources may reuse a disk table on a memory miss.
    """

    def __init__(self, *, fixed_losses: bool) -> None:
        self._fixed_losses = fixed_losses
        self._points: OrderedDict[
            tuple[JointParameters, bytes, bytes, float, tuple[Resonator, Resonator]],
            dict[tuple[int, float], PhotonTransitions],
        ] = OrderedDict()

    def get(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        max_photons: float,
    ) -> PhotonTransitions:
        """Borrow or build the smallest fixed ceiling covering the requested mean.

        The numeric inputs, exact flux bytes and projected basis identify a point.
        Cavity is the zero-based index. Above 1000 mean photons the table uses
        its endpoint. Invalid cavity or nonfinite/negative ceiling raises
        ValueError without changing the cache.
        """
        if cavity not in (0, 1) or not isfinite(max_photons) or max_photons < 0:
            raise ValueError(
                "expected cavity index 0 or 1 and a finite nonnegative photon ceiling"
            )
        ceiling = next(
            (n for n in PHOTON_CEILINGS if n >= max_photons), PHOTON_CEILINGS[-1]
        )
        key = (
            joint.parameters,
            joint.dc_flux.tobytes(),
            joint.dc_projection_key,
            joint.temperature_k,
            resonators,
        )
        tables = self._points.get(key, {})
        table_key = (cavity, ceiling)
        entry = tables.get(table_key)
        if entry is None:
            lower = max(
                (tier for index, tier in tables if index == cavity and tier < ceiling),
                default=0.0,
            )
            prefix = tables[cavity, lower] if lower else None
            if self._fixed_losses:
                entry = PhotonTransitions.cached(
                    joint, resonators, cavity, ceiling, prefix=prefix
                )
            elif prefix is not None:
                entry = prefix.extended(joint, resonators, cavity, ceiling)
            else:
                entry = PhotonTransitions(joint, resonators, cavity, ceiling)
            tables[table_key] = entry
            self._points[key] = tables
        self._points.move_to_end(key)
        if len(self._points) > 1000:
            self._points.popitem(last=False)
        return entry

    def clear(self) -> None:
        """Release all environment-owned photon tables."""
        self._points.clear()
