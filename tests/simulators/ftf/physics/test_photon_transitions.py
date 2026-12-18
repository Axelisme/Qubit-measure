"""DC photon-induced transitions in a calibrated retained FTF basis."""

import numpy as np

from zcu_tools.simulators.ftf import physics


def test_photon_transfer_has_a_resolved_crossing_and_saturates_decay() -> None:
    # At this calibration the first two excited states, |001> and |100>,
    # cross at about 113 photons, with a 0.40 MHz gap and 0.61 MHz/photon slope.
    f1 = physics.FluxoniumCircuit(6.27, 1.41, 0.80, 24, 4, 1e6, 1e8, 2e-7)
    coupler = physics.SquidCircuit(16.4, 0.32, 0.58536585, 8, 4, q_cap=1e6)
    f2 = physics.FluxoniumCircuit(5.71, 1.30, 0.59, 24, 4, 1e6, 1e8, 2e-7)
    joint = physics.JointModel(
        physics.JointParameters(f1, coupler, f2, 0.157, 0.156, 0.055, 24),
        np.array([0.499998008, 0.20040144, 0.49999864]),
        temperature_k=0.05,
    )
    linewidth = 2 * np.pi * 1e-3
    resonators = (
        physics.Resonator(7.19, (0.03, 0.005, 0), linewidth, linewidth / 10, 0),
        physics.Resonator(7.08, (0, 0.005, 0.03), linewidth, linewidth / 10, 0),
    )
    assert callable(getattr(physics, "PhotonTransitions", None)), (
        "photon transfer is missing"
    )
    model = physics.PhotonTransitions(joint, resonators, 1, 1200)
    identity = np.eye(24)

    def transfer(photons: float, duration_ns: float):
        return model.transfer(np.full((1, 24), photons), np.array([duration_ns]))

    np.testing.assert_array_equal(transfer(0, 2100), identity)
    before, crossing, after = (transfer(n, 2100) for n in (60, 113, 200))
    for matrix in (before, crossing, after):
        assert (matrix >= 0).all()
        np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-13, rtol=0)
    for source, target in ((1, 2), (2, 1)):
        assert crossing[source, target] > 0.1
        assert crossing[source, target] > 4 * max(
            before[source, target], after[source, target]
        )
        # A 1 ns step isolates the direct rate: it matches the calibrated
        # crossing (~9e-5/ns), not the much larger resonant bath rate plus it.
        assert 6e-5 < transfer(113, 1)[source, target] < 1.3e-4

    one_source = np.zeros((1, 24))
    one_source[0, 2] = 113
    directed = model.transfer(one_source, np.array([2100.0]))
    np.testing.assert_array_equal(directed[:2], identity[:2])
    assert directed[2, 1] > 0.1

    capped = transfer(1001, 2100)
    assert not np.array_equal(capped, identity)
    np.testing.assert_array_equal(capped, transfer(2000, 2100))
