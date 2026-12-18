"""Environment-lifetime storage for deterministic fixed-DC photon tables."""

from collections import OrderedDict

from zcu_tools.simulators.ftf.physics import (
    JointModel,
    JointParameters,
    PhotonTransitions,
    Resonator,
)


class PhotonTableCache:
    """Keep the latest 1000 physical DC keys, each with up to two cavity tables."""

    def __init__(self) -> None:
        self._points: OrderedDict[
            tuple[JointParameters, bytes, float, tuple[Resonator, Resonator]],
            dict[int, tuple[float, PhotonTransitions]],
        ] = OrderedDict()

    def get(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        cavity: int,
        max_photons: float,
    ) -> PhotonTransitions:
        """Return a table covering this request, or build and retain a replacement.

        The numeric inputs, including exact flux bytes, identify the point.
        Cavity is the zero-based index; max_photons has PhotonTransitions units
        and limits. A failed request does not mutate the cache.
        """
        key = (
            joint.parameters,
            joint.dc_flux.tobytes(),
            joint.temperature_k,
            resonators,
        )
        tables = self._points.get(key, {})
        entry = tables.get(cavity)
        if entry is None or not 0 <= max_photons <= entry[0]:
            entry = (
                max_photons,
                PhotonTransitions(joint, resonators, cavity, max_photons),
            )
            tables[cavity] = entry
            self._points[key] = tables
        self._points.move_to_end(key)
        if len(self._points) > 1000:
            self._points.popitem(last=False)
        return entry[1]

    def clear(self) -> None:
        """Release all environment-owned photon tables."""
        self._points.clear()
