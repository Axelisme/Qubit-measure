"""A small photon model and two work counters for tests of photon tables."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.baths import BathSource, PurcellLoss
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulate.photon_transitions import PhotonModel


def two_level_model(temperature_k: float = 0.02) -> PhotonModel:
    """Couple two DC states to one lossy cavity; the temperature tells models apart."""
    coupling = np.array([[0, 0.1], [0.1, 0]], dtype=complex)
    return PhotonModel(
        energies_ghz=np.array([0.0, 4.5]),
        frequency_ghz=6.0,
        coupling_ghz=coupling,
        sources=(BathSource(coupling, PurcellLoss(6.0, 0.02)),),
        temperature_k=temperature_k,
        vacuum_rates_per_ns=np.zeros((2, 2)),
    )


@pytest.fixture
def sidebands(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the sideband rates of each growth; equal results cannot show reuse."""
    evaluated: list[int] = []
    spectrum = photon_transitions.bath_spectrum

    def record(gaps: NDArray[np.float64], temperature: float, channel):
        evaluated.append(gaps.size)
        return spectrum(gaps, temperature, channel)

    monkeypatch.setattr(photon_transitions, "bath_spectrum", record)
    return evaluated


@pytest.fixture
def writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Use an empty private disk cache and record the key of every write.

    A repeated write leaves the same stored bytes, so only the calls show it.
    """
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    keys: list[bytes] = []
    publish = NumericCache.put

    def record(cache: NumericCache, key: bytes, payload: bytes) -> None:
        keys.append(key)
        publish(cache, key, payload)

    monkeypatch.setattr(NumericCache, "put", record)
    return keys
