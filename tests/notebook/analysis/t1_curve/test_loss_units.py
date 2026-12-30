"""Recover standard loss parameters from external scqubits ns data."""

from __future__ import annotations

import numpy as np
import pytest
from scqubits.core.fluxonium import Fluxonium
from zcu_tools.notebook.analysis.t1_curve.forward import predict_manifold_t1
from zcu_tools.notebook.analysis.t1_curve.Qcap import calc_Qcap_vs_omega
from zcu_tools.notebook.analysis.t1_curve.Qind import calc_Qind_vs_omega
from zcu_tools.notebook.analysis.t1_curve.Qqp import calc_Qqp_vs_omega

_PARAMS = (3.469, 0.952, 0.582)


@pytest.mark.parametrize("mechanism", ["capacitive", "inductive", "quasiparticle"])
@pytest.mark.parametrize("temp", [0.02, 0.08])
def test_pointwise_loss_recovers_raw_scqubits_truth(
    mechanism: str, temp: float
) -> None:
    fluxs = np.array([0.11, 0.27, 0.43])
    qubit = Fluxonium(*_PARAMS, flux=0, cutoff=30, truncated_dim=4)
    omegas, times, elements = [], [], []
    q = 2.7e6
    for flux in fluxs:
        qubit.flux = flux
        esys = qubit.eigensys(evals_count=4)
        omegas.append(2 * np.pi * (esys[0][1] - esys[0][0]))
        if mechanism == "capacitive":
            times.append(qubit.t1_capacitive(Q_cap=q, T=temp, total=True, esys=esys))
            elements.append(qubit.n_operator(energy_esys=esys))
        elif mechanism == "inductive":
            times.append(qubit.t1_inductive(Q_ind=q, T=temp, total=True, esys=esys))
            elements.append(qubit.phi_operator(energy_esys=esys))
        else:
            times.append(
                qubit.t1_quasiparticle_tunneling(
                    x_qp=1 / q, T=temp, total=True, esys=esys
                )
            )
            elements.append(
                qubit.sin_phi_operator(alpha=0.5, beta=np.pi * flux, energy_esys=esys)
            )
    extract = {
        "capacitive": calc_Qcap_vs_omega,
        "inductive": calc_Qind_vs_omega,
        "quasiparticle": calc_Qqp_vs_omega,
    }[mechanism]
    t1s = np.array(times, dtype=np.float64)
    values, errors = extract(
        _PARAMS,
        np.array(omegas),
        t1s,
        np.array(elements, dtype=np.complex128),
        T1errs=0.03 * t1s,
        Temp=temp,
    )
    np.testing.assert_allclose(values, q, rtol=1e-9)
    np.testing.assert_allclose(errors, 0.03 * q, rtol=1e-9)


def test_two_level_forward_matches_scqubits_effective_t1() -> None:
    """The two-level manifold is the externally calibrated pair lifetime."""
    fluxs = np.linspace(0.05, 0.47, 21)
    channels: list[tuple[str, dict[str, float]]] = [
        ("t1_capacitive", {"Q_cap": 1.6e6}),
        ("t1_inductive", {"Q_ind": 4e8}),
        ("t1_quasiparticle_tunneling", {"x_qp": 1.2e-6}),
    ]
    qubit = Fluxonium(*_PARAMS, flux=0, cutoff=30, truncated_dim=4)
    expected = []
    for flux in fluxs:
        qubit.flux = flux
        expected.append(
            qubit.t1_effective(
                noise_channels=channels,
                common_noise_options={"T": 0.055, "total": True},
            )
        )
    prediction = predict_manifold_t1(
        _PARAMS, fluxs, channels, 0.055, cutoff=30, qub_dim=2
    )
    np.testing.assert_allclose(prediction.T1_ns, expected, rtol=1e-8)
    np.testing.assert_array_equal(prediction.secondary_fractions, 0.0)
