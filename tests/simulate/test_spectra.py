"""Input contracts of the shared directional loss spectra."""

import pytest
from zcu_tools.simulate.spectra import purcell_spectrum


@pytest.mark.parametrize("invalid", [-1.0, 0.0, float("inf"), float("nan")])
def test_purcell_spectrum_rejects_invalid_resonator_frequency(invalid: float) -> None:
    with pytest.raises(ValueError, match="frequency"):
        purcell_spectrum(12.0, 0.04, frequency_ghz=invalid, kappa_per_ns=0.01)


@pytest.mark.parametrize("invalid", [-1.0, 0.0, float("inf"), float("nan")])
def test_purcell_spectrum_rejects_invalid_decay_rate(invalid: float) -> None:
    with pytest.raises(ValueError, match="kappa"):
        purcell_spectrum(12.0, 0.04, frequency_ghz=6.0, kappa_per_ns=invalid)
