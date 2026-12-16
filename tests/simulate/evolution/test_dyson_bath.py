"""Fixed-family Dyson evolution in a weakly driven spectator bath."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import evolution, routing

from ._engine import batch, track
from .contract.reference import converged_reference


def _spectator_model(*, grouped: bool, detuning: float) -> evolution.SecularModel:
    # |gg>, |ge>, |eg>, |ee>. A flipping spectator cannot distinguish the
    # driven qubit's two levels; each branch of the jump carries its phase.
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = 0.02
    rates[0, 1] = rates[2, 3] = 0.03
    drive = np.asarray(
        0.00025 * np.kron([[0, 1], [1, 0]], np.eye(2)), dtype=np.complex128
    )
    return evolution.SecularModel(
        (0,),
        "dyson-spectator",
        np.array([0.0, 0.03, 0.08, 0.11 + detuning]),
        np.eye(4, dtype=complex),
        (evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
        rates,
        np.zeros_like(rates),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(0.02))), (3, 2, 1j * np.sqrt(0.02))),
            ((0, 1, complex(np.sqrt(0.03))), (2, 3, -1j * np.sqrt(0.03))),
        )
        if grouped
        else (),
    )


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
def test_dyson_weak_pulse_matches_the_lindblad_bath(grouped: bool) -> None:
    model = _spectator_model(grouped=grouped, detuning=0.006)
    initial = np.asarray(np.kron(np.full((2, 2), 0.5), np.diag([1, 0])), dtype=complex)
    duration = 6.0
    pulse = track(1, evolution.EnvelopeSpec("constant"), duration=duration)
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=("dyson",))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"dyson": 1}
    assert not result.paths.guard_failed_by_family
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=2e-3)
