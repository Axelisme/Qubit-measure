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


def _weak_pulse(duration: float, frequency: float) -> evolution.TimelineBatch:
    pulse = replace(
        track(1, evolution.EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=np.array([frequency]),
    )
    return replace(batch(1, duration=duration), tracks=(pulse,))


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "independent"])
def test_dyson_weak_pulse_matches_the_lindblad_bath(grouped: bool) -> None:
    model = _spectator_model(grouped=grouped, detuning=0.006)
    initial = np.asarray(np.kron(np.full((2, 2), 0.5), np.diag([1, 0])), dtype=complex)
    timeline = _weak_pulse(6.0, 0.1)
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=("dyson",))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"dyson": 1}
    assert not result.paths.guard_failed_by_family
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=2e-3)


def test_checked_dyson_near_weak_drive_edge_keeps_the_bath_relay() -> None:
    # A full circular drive has no 0--2--4 or 1--3--4 Hilbert path. The jump
    # instead connects the two separate edges: rho[00] -> rho[02] -> rho[13]
    # -> rho[14]. E4-E1 equals two carrier quanta. At 30 ns the 530 kHz
    # matrix element puts the checked one-photon ratio just below 0.0315.
    rate = 0.002
    rates = np.zeros((5, 5))
    rates[1, 0] = rates[3, 2] = rate
    plus = np.zeros((5, 5), dtype=complex)
    plus[0, 2] = plus[3, 4] = 0.00053
    model = evolution.SecularModel(
        (0,),
        "dyson-bath-relay",
        np.array([0.0, 0.031, 0.110, 0.145, 0.231]),
        np.eye(5, dtype=complex),
        (evolution.SecularDrive("drive", plus + plus.T, 1j * (plus - plus.T)),),
        rates,
        np.zeros_like(rates),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(rate))), (3, 2, complex(np.sqrt(rate)))),
        ),
    )
    initial = np.diag([1, 0, 0, 0, 0]).astype(complex)
    timeline = _weak_pulse(30.0, 0.1)
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(
            engine, source, (timeline,), families=("dyson",), budget=2e-3
        )
        expected = converged_reference(source, timeline).density
    assert result.paths.segments_by_kernel == {"dyson": 1}
    assert not result.paths.guard_failed_by_family
    # The receiver is populated by transfer, not by a coherent Hilbert path.
    assert abs(expected[0, 1, 4]) > 1e-5
    np.testing.assert_allclose(result.densities[:, 1, 4], expected[:, 1, 4], rtol=0.1)
    np.testing.assert_allclose(result.densities, expected, rtol=0, atol=2e-3)


@pytest.mark.parametrize("inverted", [False, True], ids=["ascending", "inverted"])
def test_dyson_hard_weak_drive_limit_keeps_grouped_narrowing(inverted: bool) -> None:
    # A shared bath preserves one qubit coherence mode under spectator flips.
    # At resonance the 1 us pulse resolves that narrow mode: a 250 kHz drive
    # is not weak on the 1 MHz duration scale, despite large line-wise losses.
    model = _spectator_model(grouped=True, detuning=0.0)
    initial = np.diag([0.3, 0.2, 0.3, 0.2]).astype(complex)
    timeline = _weak_pulse(1000.0, 0.08)
    if inverted:
        # Both driven gaps change from +80 MHz to -80 MHz, without changing
        # the spectator jumps or the resonance with the real drive.
        shift = evolution.SegmentShift(
            0.0, 1000.0, np.array([0.0, 0.0, -0.16, -0.16]), np.zeros((4, 4))
        )
        timeline = replace(timeline, segment_shifts=((shift,),))
    routes = {routing.RowKey(0, 0, 0): routing.Use("dyson", check_guard=False)}
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as grouped,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        with pytest.raises(evolution.NoValidKernel, match=r"requires .*r <= 0.1"):
            routing.evolve(engine, grouped, (timeline,), routes=routes)
        with pytest.raises(evolution.NoValidKernel, match=r"requires .*r <= 0.1"):
            routing.inspect_dispatch(engine, grouped, (timeline,), families=("dyson",))

        independent = replace(model, coherence_groups=())
        with closing(evolution.ModelSource(initial, lambda _: independent)) as source:
            result = routing.evolve(engine, source, (timeline,), routes=routes)
    assert result.paths.segments_by_kernel == {"dyson": 1}
    assert result.paths.guard_unchecked_by_family == {"dyson": 1}


def test_dyson_reports_a_defective_grouped_coherence_block() -> None:
    # A one-way jump sends rho[0,2] to rho[1,3]. Equal Bohr frequencies and
    # equal losses put that block at a Jordan root, not two independent modes.
    rate = 1 / 64
    model = _spectator_model(grouped=False, detuning=0.0)
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = rate
    labels = np.array([0.0, 0.0, 0.0, 1.0])
    model = replace(
        model,
        energies_ghz=np.array([0.0, 1 / 32, 1 / 8, 5 / 32]),
        rates_per_ns=rates,
        dephasing_per_ns=rate * (labels[:, None] - labels[None, :]) ** 2,
        coherence_groups=(((1, 0, 0.125 + 0j), (3, 2, 0.125 + 0j)),),
    )
    initial = np.asarray(np.kron(np.full((2, 2), 0.5), np.diag([1, 0])), dtype=complex)
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
        pytest.raises(RuntimeError, match="Dyson coherence modes"),
    ):
        routing.evolve(
            engine,
            source,
            (_weak_pulse(6.0, 0.1),),
            routes={routing.RowKey(0, 0, 0): routing.Use("dyson", check_guard=False)},
        )
