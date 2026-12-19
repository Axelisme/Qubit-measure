"""Environment-lifetime storage for deterministic fixed-DC photon tables."""

from collections import OrderedDict
from math import isfinite

from zcu_tools.simulators.ftf.physics import (
    PHOTON_LIMIT,
    JointModel,
    JointParameters,
    PhotonTransitions,
    Resonator,
)

# Double the field amplitude between tiers; retain each tier used so that
# choosing a table for a given peak never depends on sweep direction.
_PHOTON_CEILINGS = (4.0, 16.0, 64.0, 256.0, PHOTON_LIMIT)


class PhotonTableCache:
    """Keep tables for the latest 1000 physical DC points, by cavity and ceiling."""

    def __init__(self) -> None:
        self._points: OrderedDict[
            tuple[JointParameters, bytes, float, tuple[Resonator, Resonator]],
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

        The numeric inputs, including exact flux bytes, identify the DC point.
        Cavity is the zero-based index. Above 1000 mean photons the table uses
        its endpoint. Invalid cavity or nonfinite/negative ceiling raises
        ValueError without changing the cache.
        """
        if cavity not in (0, 1) or not isfinite(max_photons) or max_photons < 0:
            raise ValueError(
                "expected cavity index 0 or 1 and a finite nonnegative photon ceiling"
            )
        ceiling = next(
            (n for n in _PHOTON_CEILINGS if n >= max_photons), _PHOTON_CEILINGS[-1]
        )
        key = (
            joint.parameters,
            joint.dc_flux.tobytes(),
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
            if lower:
                entry = tables[cavity, lower].extended(
                    joint, resonators, cavity, ceiling
                )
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
