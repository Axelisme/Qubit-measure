"""The multilevel model picks the dominant decay mode and reports the second one."""

import numpy as np
import pytest
from zcu_tools.notebook.analysis.t1_curve.forward import predict_manifold_t1
from zcu_tools.simulate.fluxonium import (
    calculate_eff_t1_vs_flux_fast,
    calculate_manifold_t1_vs_flux_fast,
)

PARAMS = (3.469, 0.952, 0.582)
CAPACITIVE: list[tuple[str, dict[str, float]]] = [("t1_capacitive", {"Q_cap": 1e6})]


def test_hot_qubit_lifetime_is_the_dominant_mode_not_the_pair_lifetime() -> None:
    fluxs = np.linspace(0.55, 0.8, 5)
    modes = calculate_manifold_t1_vs_flux_fast(PARAMS, fluxs, CAPACITIVE, 0.05)
    prediction = predict_manifold_t1(PARAMS, fluxs, CAPACITIVE, 0.05)
    np.testing.assert_allclose(prediction.T1_ns, [point[0].t1_ns for point in modes])
    pair = calculate_eff_t1_vs_flux_fast(PARAMS, fluxs, CAPACITIVE, 0.05)
    assert np.max(np.abs(pair / prediction.T1_ns - 1)) > 0.1


def test_negative_secondary_fraction_keeps_its_sign() -> None:
    prediction = predict_manifold_t1(
        PARAMS, np.array([0.7]), CAPACITIVE, 0.05, qub_dim=3
    )
    np.testing.assert_allclose(
        prediction.secondary_fractions, [-0.070001410], rtol=1e-6
    )


def test_flux_without_decay_modes_is_named() -> None:
    with pytest.raises(ValueError, match="flux index 0.*0.7"):
        predict_manifold_t1(
            (0.0, 0.952, 0.582),
            np.array([0.7]),
            [("t1_quasiparticle_tunneling", {"x_qp": 2e-7})],
            0.05,
            qub_dim=3,
        )
