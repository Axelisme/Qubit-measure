"""Environment-lifetime storage for deterministic fixed-DC photon tables."""

from collections import OrderedDict
from math import isfinite

from zcu_tools.simulators.ftf.physics import (
    PHOTON_CEILINGS,
    JointModel,
    PhotonNumericsMismatch,
    PhotonPointKey,
    PhotonTransitions,
    Resonator,
    photon_point_key,
)


class PhotonTableCache:
    """Keep tables for the latest 1000 physical DC points, by cavity and ceiling.

    Set fixed_losses only for sources configured without acquisition drift.
    Only these sources may reuse a disk table on a memory miss.
    """

    def __init__(self, *, fixed_losses: bool) -> None:
        self._fixed_losses = fixed_losses
        self._points: OrderedDict[
            PhotonPointKey, dict[tuple[int, float], PhotonTransitions]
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
        key = photon_point_key(joint, resonators)
        tables = self._points.get(key, {})
        table_key = (cavity, ceiling)
        entry = tables.get(table_key)
        if entry is None:
            lower = max(
                (tier for index, tier in tables if index == cavity and tier < ceiling),
                default=0.0,
            )
            prefix = tables[cavity, lower] if lower else None
            entry = self._load_or_build(joint, resonators, cavity, ceiling, prefix)
            tables[table_key] = entry
            self._points[key] = tables
        self._points.move_to_end(key)
        if len(self._points) > 1000:
            self._points.popitem(last=False)
        return entry

    def _load_or_build(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        ceiling: float,
        prefix: PhotonTransitions | None,
    ) -> PhotonTransitions:
        try:
            if self._fixed_losses:
                return PhotonTransitions.cached(
                    joint, resonators, cavity, ceiling, prefix=prefix
                )
            if prefix is not None:
                return prefix.extended(joint, resonators, cavity, ceiling)
        except PhotonNumericsMismatch:
            # The environment may reuse a lower tier after BLAS limits changed.
            if self._fixed_losses:
                return PhotonTransitions.cached(joint, resonators, cavity, ceiling)
        return PhotonTransitions(joint, resonators, cavity, ceiling)

    def clear(self) -> None:
        """Release all environment-owned photon tables."""
        self._points.clear()
