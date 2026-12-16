"""Low-frequency plateau routing through the public engine interface."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    ModelSource,
    NoValidKernel,
    SecularDrive,
    SecularModel,
    SegmentShift,
)

from ._engine import RecordingKernel, batch, run, source, track
from .contract.accuracy_cases import coherent_source, drive_track, timeline
from .contract.reference import converged_reference
from .contract.synthetic_models import synthetic_model


@pytest.mark.parametrize("frequency", [0.001, 0.003, 0.01, -0.01, 0.0])
def test_low_frequency_plateau_uses_slow_envelope(frequency: float) -> None:
    kernels = tuple(
        RecordingKernel(name)
        for name in (
            "slow_envelope",
            "dyson",
            "single_tone_rwa",
            "floquet_period",
            "t6",
        )
    )
    pulse = replace(
        track(1, EnvelopeSpec("constant"), duration=50.0),
        frequency_ghz=np.array([frequency]),
    )
    timeline = replace(batch(1, duration=50.0), tracks=(pulse,))
    result = run(Engine(1, kernels=kernels), source(), (timeline,))
    assert result.paths.segments_by_kernel == {"slow_envelope": 1}


@pytest.mark.parametrize("grouped", [True, False], ids=["common-bath", "separate"])
@pytest.mark.parametrize(
    ("frequency", "tolerance"), [(0.0, 1e-9), (-0.029999, 2e-3)], ids=["dc", "ac"]
)
def test_slow_tone_evolves_spectator_coherence(
    frequency: float, tolerance: float, grouped: bool
) -> None:
    # Basis |gg>, |ge>, |eg>, |ee>. The same spectator excitation jump
    # sends the qubit coherence to the other sector with a relative phase.
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = 0.06
    x = np.kron(np.array([[0, 0.012], [0.012, 0]]), np.eye(2)).astype(complex)
    y = np.kron(np.array([[0, -0.006j], [0.006j, 0]]), np.eye(2)).astype(complex)
    model = SecularModel(
        (0,),
        "slow-tone-spectator",
        np.array([0.0, 0.03, 0.08, 0.115]),
        np.eye(4, dtype=complex),
        (SecularDrive("drive", x, y),),
        rates,
        np.zeros_like(rates),
        coherence_groups=(
            (((1, 0, complex(np.sqrt(0.06))), (3, 2, 1j * np.sqrt(0.06))),)
            if grouped
            else ()
        ),
    )
    amplitudes = np.array([1, 0, 1j, 0]) / np.sqrt(2)
    initial = np.outer(amplitudes, amplitudes.conj())
    single = timeline(1, 3.0)
    pulse = replace(
        drive_track(single, EnvelopeSpec("constant"), frequency=frequency, gain=1.0),
        phase_rad=np.array([0.7]),
    )
    # A segment shift changes both Bohr phases and the decay in this basis.
    is_excited = np.array([False, False, True, True])
    shift = SegmentShift(
        0.0,
        3.0,
        np.array([0.0, 0.0, 0.0, 0.004]),
        0.009 * (is_excited[:, None] != is_excited[None, :]),
    )
    single = replace(single, tracks=(pulse,))
    shifted = replace(single, segment_shifts=((shift,),))
    # The shift spans the whole shot. Give the independent static oracle the
    # equivalent Hamiltonian and dephasing, without passing a routing shift.
    reference_model = replace(
        model,
        energies_ghz=model.energies_ghz + shift.energy_shift_ghz,
        dephasing_per_ns=model.dephasing_per_ns + shift.dephasing_per_ns,
    )
    with (
        closing(ModelSource(initial, lambda _: model)) as src,
        closing(ModelSource(initial, lambda _: reference_model)) as oracle_source,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, src, (shifted,), families=("slow_envelope",))
        expected = converged_reference(oracle_source, single).density
    assert result.paths.segments_by_kernel == {"slow_envelope": 1}
    if grouped:
        assert abs(expected[0, 3, 1]) > 0.05
    np.testing.assert_allclose(result.densities, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("frequency", [-0.03, 0.03])
def test_slow_envelope_excludes_the_signed_plateau_boundary(frequency: float) -> None:
    single = timeline(1, 3.0)
    pulse = drive_track(
        single, EnvelopeSpec("constant"), frequency=frequency, gain=0.02
    )
    single = replace(single, tracks=(pulse,))
    with (
        closing(coherent_source(synthetic_model(3))) as src,
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="domain plateau"),
    ):
        routing.evolve(engine, src, (single,), families=("slow_envelope",))


def test_single_use_dissipative_dc_avoids_dense_channel_build() -> None:
    model = synthetic_model(32)
    single = timeline(1, 100.0)
    pulse = drive_track(single, EnvelopeSpec("constant"), frequency=0.0, gain=0.02)
    single = replace(single, tracks=(pulse,))
    with closing(coherent_source(model)) as src, closing(Engine(1)) as engine:
        query = routing.inspect_dispatch(engine, src, (single,))
        assert [row.family for row in query.rows] == ["dop853"]
        result = routing.evolve(engine, src, (single,), telemetry=True)
    assert result.paths.segments_by_kernel == {"dop853": 1}


def test_dc_channel_build_is_amortized_only_over_this_acquires_exact_keys() -> None:
    model = synthetic_model(32)
    repeated = timeline(400, 100.0)
    pulse = replace(
        drive_track(repeated, EnvelopeSpec("constant"), frequency=0.0, gain=0.02),
        phase_rad=np.full(400, 0.17),
    )
    repeated = replace(repeated, tracks=(pulse,))
    distinct = replace(
        repeated, tracks=(replace(pulse, phase_rad=np.linspace(0.17, 0.27, 400)),)
    )
    single = timeline(1, 100.0)
    single = replace(
        single,
        tracks=(
            drive_track(single, EnvelopeSpec("constant"), frequency=0.0, gain=0.02),
        ),
    )
    with closing(coherent_source(model)) as src, closing(Engine(1)) as engine:
        shared_query = routing.inspect_dispatch(engine, src, (repeated,))
        assert {row.family for row in shared_query.rows} == {"slow_envelope"}
        distinct_query = routing.inspect_dispatch(engine, src, (distinct,))
        assert {row.family for row in distinct_query.rows} == {"dop853"}
        shared_result = routing.evolve(engine, src, (repeated,), telemetry=True)
        assert shared_result.paths.segments_by_kernel == {"slow_envelope": 400}
        # Even a previous large inventory cannot subsidize the next channel build.
        later_query = routing.inspect_dispatch(engine, src, (single,))
        assert [row.family for row in later_query.rows] == ["dop853"]
        later_result = routing.evolve(engine, src, (single,), telemetry=True)
        assert later_result.paths.segments_by_kernel == {"dop853": 1}
    np.testing.assert_allclose(
        shared_result.densities,
        np.broadcast_to(later_result.densities, shared_result.densities.shape),
        atol=2e-3,
        rtol=0,
    )
