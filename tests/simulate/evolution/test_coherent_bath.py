"""Common-bath evolution with a flipping spectator, through the Engine seam."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.simulate import baths, evolution, routing

from ._engine import batch, track
from .contract.interaction_reference import interaction_reference
from .contract.reference import converged_reference, density_error

_QUBIT_GHZ = 0.08
_QUBIT_RELAXATION = 0.04  # ns^-1
_QUBIT_DEPHASING = 0.015  # ns^-1
_QUBIT_GAMMA2 = _QUBIT_RELAXATION / 2 + _QUBIT_DEPHASING


def _model(detuning: float, up: float, down: float) -> evolution.SecularModel:
    # Basis: |gg>, |ge>, |eg>, |ee>. Only |ee> carries the ZZ shift.
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = up
    rates[0, 1] = rates[2, 3] = down
    rates[0, 2] = rates[1, 3] = _QUBIT_RELAXATION
    qubit = np.array([0, 0, 1, 1])
    dephasing = _QUBIT_DEPHASING * (qubit[:, None] != qubit[None, :])
    return evolution.SecularModel(
        (0,),
        "ramsey-spectator",
        np.array([0, 0.03, _QUBIT_GHZ, _QUBIT_GHZ + 0.03 + detuning / (2 * np.pi)]),
        np.eye(4, dtype=complex),
        (),
        rates,
        dephasing,
        coherence_groups=(
            ((1, 0, complex(np.sqrt(up))), (3, 2, complex(np.sqrt(up)))),
            ((0, 1, complex(np.sqrt(down))), (2, 3, complex(np.sqrt(down)))),
        ),
    )


def _initial(spectator_excited: float) -> NDArray[np.complex128]:
    return np.asarray(
        np.kron(
            np.full((2, 2), 0.5), np.diag([1 - spectator_excited, spectator_excited])
        ),
        dtype=np.complex128,
    )


def _xy(densities: NDArray[np.complex128]) -> NDArray[np.complex128]:
    return 2 * (densities[:, 2, 0] + densities[:, 3, 1])


def _telegraph_rates(
    detuning: float, up: float, down: float
) -> tuple[complex, complex]:
    # The poles solve λ² + (up + down + iδ)λ + iδ*up = 0 after removing
    # the observed qubit's own relaxation, pure dephasing and carrier.
    trace = -(up + down + 1j * detuning)
    root = np.sqrt(trace**2 - 4j * detuning * up)
    return (trace + root) / 2, (trace - root) / 2


@pytest.mark.parametrize(
    ("detuning", "thermal"),
    [(0.0, True), (0.13, True), (600.0, False)],
    ids=["unresolved", "intermediate", "resolved"],
)
def test_ramsey_xy_and_population_follow_spectator_telegraph_model(
    detuning: float, thermal: bool
) -> None:
    up, down = 0.06, 0.10
    excited = up / (up + down) if thermal else 0.0
    model, initial = _model(detuning, up, down), _initial(excited)
    times = np.array([0.4, 2.5, 8.0, 19.0, 31.0, 46.0])
    timeline = replace(batch(len(times)), end_ns=times)
    split_model = replace(model, coherence_groups=())
    with (
        closing(evolution.ModelSource(initial, lambda level: model)) as source,
        closing(evolution.ModelSource(initial, lambda level: split_model)) as split,
        closing(evolution.Engine(1)) as engine,
        closing(evolution.Engine(1, backend="cpu")) as default_engine,
    ):
        assert routing.inspect_dispatch(
            default_engine, source, (timeline,)
        ) == routing.inspect_dispatch(default_engine, split, (timeline,))
        result = routing.evolve(engine, source, (timeline,), families=("t4",))
        independent = routing.evolve(
            engine, split, (timeline,), families=("t4",)
        ).densities
    assert result.paths.segments_by_kernel == {"t4": len(times)}
    np.testing.assert_allclose(
        result.densities.diagonal(axis1=1, axis2=2),
        independent.diagonal(axis1=1, axis2=2),
        rtol=0,
        atol=1e-13,
    )

    xy = _xy(result.densities) * np.exp(2j * np.pi * _QUBIT_GHZ * times)
    intrinsic = np.exp(-_QUBIT_GAMMA2 * times)
    slow, fast = _telegraph_rates(detuning, up, down)
    # C(0)=1, C'(0)=-iδ*p_e fix the two mode weights independently of the engine.
    weight = (-1j * detuning * excited - fast) / (slow - fast)
    expected = intrinsic * (
        weight * np.exp(slow * times) + (1 - weight) * np.exp(fast * times)
    )
    np.testing.assert_allclose(xy, expected, rtol=0, atol=1e-10)
    if detuning == 0:
        np.testing.assert_allclose(xy, intrinsic, rtol=0, atol=1e-12)
    elif thermal:
        # The late points constrain the slow decay in addition to the phase.
        slope = np.log(abs(xy[-1] / xy[-2])) / (times[-1] - times[-2])
        assert slope == pytest.approx(slow.real - _QUBIT_GAMMA2, abs=0.002)
    else:
        resolvable = _xy(independent) * np.exp(2j * np.pi * _QUBIT_GHZ * times)
        np.testing.assert_allclose(xy, resolvable, rtol=0, atol=2e-4)


@pytest.mark.parametrize("coherence", [0.0, 1e-7], ids=["diagonal", "weak"])
def test_idle_omits_negligible_transfer_without_changing_populations(
    coherence: float,
) -> None:
    duration = 3.0
    model = _model(0.0, 0.06, 0.10)
    initial = np.diag([0.5, 0.0, 0.5, 0.0]).astype(complex)
    initial[2, 0] = initial[0, 2] = coherence
    timeline = batch(1, duration=duration)
    with (
        closing(evolution.ModelSource(initial, lambda level: model)) as source,
        closing(evolution.Engine(1)) as engine,
    ):
        loose = routing.evolve(engine, source, (timeline,), families=("t4",)).densities
        tight = routing.evolve(
            engine, source, (timeline,), budget=1e-10, families=("t4",)
        ).densities
    np.testing.assert_allclose(
        loose.diagonal(axis1=1, axis2=2),
        tight.diagonal(axis1=1, axis2=2),
        rtol=0,
        atol=1e-14,
    )
    # There is no initial coherence in the excited spectator sector.
    assert loose[0, 3, 1] == pytest.approx(0j, abs=1e-14)
    rate = 0.06 + 0.10
    expected = (
        coherence
        * (0.06 / rate)
        * -np.expm1(-rate * duration)
        * np.exp((-_QUBIT_GAMMA2 - 2j * np.pi * _QUBIT_GHZ) * duration)
    )
    assert tight[0, 3, 1] == pytest.approx(expected, abs=1e-14)


def test_grouped_evolution_is_covariant_under_eigenvector_phases() -> None:
    energies = np.array([0.0, 0.03, 0.08, 0.1101])
    operator = np.zeros((4, 4), dtype=complex)
    operator[0, 1], operator[2, 3] = 1, 0.6 + 0.8j
    operator += operator.conj().T
    channel = baths.CapacitiveLoss(0.8, 1000)
    phase = np.diag(np.exp(1j * np.array([0.2, -1.1, 0.7, 0.5])))
    initial = _initial(0)
    timeline = batch(1, duration=2.3)

    def evolve(op: NDArray[np.complex128], rho: NDArray[np.complex128]):
        gamma = np.zeros_like(op.real)
        bath = baths.grouped_rates(
            energies,
            (baths.BathSource(op, channel),),
            gamma,
            temperature_k=0.08,
            k=1,
        )
        assert bath.groups
        model = evolution.SecularModel(
            (0,),
            "grouped-gauge",
            energies,
            np.eye(4, dtype=complex),
            (),
            bath.total_rates_per_ns,
            gamma,
            coherence_groups=bath.groups,
        )
        with (
            closing(evolution.ModelSource(rho, lambda _: model)) as source,
            closing(evolution.Engine(1, backend="cpu")) as engine,
        ):
            return routing.evolve(
                engine, source, (timeline,), budget=1e-9, families=("t4",)
            ).densities[0]

    density = evolve(operator, initial)
    # The excited spectator sector had no coherence before the grouped jump.
    assert abs(density[3, 1]) > 0.01
    phased = evolve(phase.conj().T @ operator @ phase, phase.conj().T @ initial @ phase)
    np.testing.assert_allclose(
        phased, phase.conj().T @ density @ phase, rtol=0, atol=1e-12
    )


def test_common_frame_transfers_coherence_between_different_carrier_labels() -> None:
    # The two spectator flips are 49 and 54 MHz, on opposite sides of the
    # 50 MHz rounding boundary. Their Q1 coherences rotate at different rates.
    drive = np.kron(np.array([[0, 0.01], [0.01, 0]]), np.eye(2)).astype(complex)
    model = replace(
        _model(0.0, 0.02, 0.03),
        energies_ghz=np.array([0.0, 0.049, 0.120, 0.174]),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
    )
    duration = 3.4
    pulse = track(1, evolution.EnvelopeSpec("constant"), duration=duration)
    timeline = replace(
        batch(1, duration=duration),
        tracks=(
            replace(
                pulse,
                frequency_ghz=np.array([0.098]),
                phase_rad=np.array([0.41]),
                amplitude=np.array([0.005]),
            ),
            replace(
                pulse,
                frequency_ghz=np.array([0.102]),
                phase_rad=np.array([-0.77]),
                amplitude=np.array([0.008]),
            ),
        ),
    )
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=("common_frame",))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"common_frame": 1}
    assert not result.paths.guard_failed_by_family
    assert density_error(result.densities, reference.density) <= 2e-3


def test_common_frame_guard_counts_transfer_splitting_without_sw_dressing() -> None:
    zero = np.zeros((4, 4), dtype=np.complex128)
    model = replace(
        _model(0.0, 0.02, 0.03),
        energies_ghz=np.array([0.0, 0.049, 0.120, 0.174]),
        drives=(evolution.SecularDrive("drive", zero, zero),),
    )
    # Zero gains remove the SW dressing contribution. The free phase still
    # does not commute with transfer between the two Q1 coherences.
    inputs = ("drive", "drive"), (0.098, 0.102), (0.0, 0.0), 160.0
    independent = evolution.common_frame_diagnostic(
        replace(model, coherence_groups=()), *inputs
    )
    grouped = evolution.common_frame_diagnostic(model, *inputs)
    assert independent.accepted
    assert (grouped.accepted, grouped.reason) == (False, "bath")


@pytest.mark.parametrize("family", ["dop853", "t6", "flux_dop853"])
def test_grouped_bath_transfers_coherence_during_a_drive(family: str) -> None:
    drive = np.asarray(
        np.kron(np.array([[0, 0.01], [0.01, 0]]), np.eye(2)), dtype=np.complex128
    )
    model = replace(
        _model(0.13, 0.06, 0.10),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
        # Unequal line phases test the complex transfer coefficient. The ZZ
        # detuning gives source and target coherences different H0 frequencies.
        coherence_groups=(
            ((1, 0, complex(np.sqrt(0.06))), (3, 2, 1j * np.sqrt(0.06))),
            ((0, 1, complex(np.sqrt(0.10))), (2, 3, -1j * np.sqrt(0.10))),
        ),
    )
    duration = 3.0
    envelope = (
        evolution.EnvelopeSpec("constant")
        if family == "t6"
        else evolution.EnvelopeSpec(
            "sampled", np.array([1.0, 0.5]), np.array([0.0, duration])
        )
    )
    pulse = track(1, envelope, duration=duration)
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    expansion = None
    if family == "flux_dop853":
        expansion = evolution.FluxExpansion(
            np.diag(model.energies_ghz).astype(complex),
            (evolution.FluxTerm(0, "sin_2pi", drive * 0.2),),
        )
        timeline = replace(
            timeline,
            flux_waveform=evolution.FluxWaveform(
                np.array([0, 3]),
                np.array([0.0, 0.9, duration]),
                np.array([[0.0], [0.08], [-0.04]]),
            ),
        )
    with (
        closing(
            evolution.ModelSource(_initial(0), lambda _: model, expansion)
        ) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=(family,))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {family: 1}
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("carrier", "cycles"),
    [(2.0, 12.0), (2.0, 12.7), (0.25, 2.37)],
    ids=["whole-periods", "fractional-tail", "long-period-with-tail"],
)
def test_floquet_period_transfers_spectator_coherence(
    carrier: float, cycles: float
) -> None:
    drive = np.kron(np.array([[0, 0.01], [0.01, 0]]), np.eye(2)).astype(complex)
    model = replace(
        _model(0.13, 0.06, 0.10),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(0.06))), (3, 2, 1j * np.sqrt(0.06))),
            ((0, 1, complex(np.sqrt(0.10))), (2, 3, -1j * np.sqrt(0.10))),
        ),
    )
    split = replace(model, coherence_groups=())
    duration = cycles / carrier
    pulse = replace(
        track(1, evolution.EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=np.array([carrier]),
        phase_rad=np.array([0.71]),
        amplitude=np.array([0.1]),
    )
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    family = "floquet_period"
    with (
        closing(evolution.Engine(1, backend="cpu")) as engine,
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as grouped,
        closing(evolution.ModelSource(_initial(0), lambda _: split)) as independent,
    ):
        report = routing.inspect_dispatch(
            engine, grouped, (timeline,), families=(family,)
        )
        result = routing.evolve(engine, grouped, (timeline,), families=(family,))
        no_groups = routing.evolve(engine, independent, (timeline,), families=(family,))
        unchecked = routing.evolve(
            engine,
            independent,
            (timeline,),
            families=(family,),
            routes={routing.RowKey(0, 0, 0): routing.Use(family, check_guard=False)},
        )
        reference = converged_reference(grouped, timeline)
        split_reference = converged_reference(independent, timeline)
    (row,) = report.rows
    assert row.family == family
    assert [(candidate.family, candidate.guard) for candidate in row.candidates] == [
        (family, "accepted")
    ]
    assert (
        result.paths.segments_by_kernel
        == no_groups.paths.segments_by_kernel
        == {family: 1}
    )
    assert not result.paths.guard_failed_by_family
    assert not result.paths.guard_unchecked_by_family
    assert not unchecked.paths.guard_failed_by_family
    assert unchecked.paths.guard_unchecked_by_family == {family: 1}
    np.testing.assert_array_equal(unchecked.densities, no_groups.densities)
    assert density_error(no_groups.densities, split_reference.density) <= 2e-3
    assert density_error(split_reference.density, reference.density) > 1e-2
    assert density_error(result.densities, reference.density) <= 2e-3


def _circular_spectator_period(
    carrier: float, periods: int, drive_ghz: float
) -> tuple[evolution.SecularModel, evolution.TimelineBatch]:
    # Matched spectator jumps transfer qubit coherence between thermal sectors.
    # Remove qubit relaxation so a long row still has a phase-sensitive output.
    rate = 0.002
    model = _model(0.0, rate, rate)
    rates = model.rates_per_ns.copy()
    rates[0, 2] = rates[1, 3] = 0
    energy = carrier + 0.0011
    x = (drive_ghz * np.kron([[0, 1], [1, 0]], np.eye(2))).astype(complex)
    y = (drive_ghz * np.kron([[0, 1j], [-1j, 0]], np.eye(2))).astype(complex)
    model = replace(
        model,
        energies_ghz=np.array([0, 0.028, energy, energy + 0.028]),
        drives=(evolution.SecularDrive("drive", x, y),),
        rates_per_ns=rates,
        dephasing_per_ns=np.zeros_like(rates),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(rate))), (3, 2, 1j * np.sqrt(rate))),
            ((0, 1, complex(np.sqrt(rate))), (2, 3, -1j * np.sqrt(rate))),
        ),
    )
    duration = periods / carrier
    pulse = replace(
        track(1, evolution.EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=np.array([carrier]),
        phase_rad=np.array([0.71]),
    )
    return model, replace(batch(1, duration=duration), tracks=(pulse,))


@pytest.mark.parametrize(
    ("periods", "drive_ghz"),
    [(4, 1e-5), (257, 0.003)],
    ids=["weak-drive-periods", "long-ordered-channel"],
)
def test_floquet_period_plays_complete_grouped_periods(
    periods: int, drive_ghz: float
) -> None:
    # A nonzero phase and circular drive distinguish chronological composition
    # from reversing the substeps. The complex common-jump phase makes a
    # wrong conjugation or an omitted coherence transfer observable.
    model, timeline = _circular_spectator_period(0.25, periods, drive_ghz)
    split = replace(model, coherence_groups=())
    with (
        closing(evolution.Engine(1, backend="cpu")) as engine,
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as grouped,
        closing(evolution.ModelSource(_initial(0), lambda _: split)) as independent,
    ):
        result = routing.evolve(
            engine, grouped, (timeline,), families=("floquet_period",)
        )
        reference = interaction_reference(grouped, timeline, max_step_ns=2.0)
        split_reference = interaction_reference(independent, timeline, max_step_ns=2.0)
    assert result.paths.segments_by_kernel == {"floquet_period": 1}
    assert not result.paths.guard_failed_by_family
    assert density_error(reference.density, split_reference.density) > 1e-2
    assert density_error(result.densities, reference.density) <= 1e-3


def test_dual_tone_floquet_transfers_spectator_coherence() -> None:
    up, down = 0.06, 0.10
    drive = np.kron(np.array([[0, 0.01], [0.01, 0]]), np.eye(2)).astype(complex)
    model = replace(
        _model(0.13, up, down),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
        # A relative jump phase makes conjugating or reversing a transfer visible.
        coherence_groups=(
            ((1, 0, complex(np.sqrt(up))), (3, 2, 1j * np.sqrt(up))),
            ((0, 1, complex(np.sqrt(down))), (2, 3, -1j * np.sqrt(down))),
        ),
    )
    duration = 6.35
    pulse = track(1, evolution.EnvelopeSpec("constant"), duration=duration)
    timeline = replace(
        batch(1, duration=duration),
        tracks=(
            replace(
                pulse,
                frequency_ghz=np.array([1.1]),
                phase_rad=np.array([0.71]),
                amplitude=np.array([0.006]),
            ),
            replace(
                pulse,
                frequency_ghz=np.array([0.41]),
                phase_rad=np.array([-0.37]),
                amplitude=np.array([0.0006]),
            ),
        ),
    )
    split = replace(model, coherence_groups=())
    with (
        closing(evolution.Engine(1, backend="cpu")) as engine,
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as grouped,
        closing(evolution.ModelSource(_initial(0), lambda _: split)) as independent,
    ):
        reference = converged_reference(grouped, timeline)
        split_reference = converged_reference(independent, timeline)
        result = routing.evolve(engine, grouped, (timeline,), families=("floquet",))
        no_groups = routing.evolve(
            engine, independent, (timeline,), families=("floquet",)
        )
    for outcome in (result, no_groups):
        assert outcome.paths.segments_by_kernel == {"floquet": 1}
        assert not outcome.paths.guard_failed_by_family
    assert density_error(no_groups.densities, split_reference.density) <= 1e-3
    assert density_error(split_reference.density, reference.density) > 1e-2
    assert density_error(result.densities, reference.density) <= 1e-3


@pytest.mark.parametrize(
    ("family", "carrier", "duration"),
    [
        pytest.param("period_table", 0.8, 3.41, id="table-periods-and-tail"),
        pytest.param("period_table", 0.8, 0.61, id="table-direct-tail"),
        pytest.param("shaped_sambe", 0.8, 3.41, id="sambe-periods-and-tail"),
        pytest.param("shaped_sambe", 0.8, 0.61, id="sambe-spectral-tail"),
        pytest.param("shaped_sambe", 1.2, 0.61, id="sambe-direct-tail"),
    ],
)
def test_grouped_bath_transfers_coherence_during_shaped_period_evolution(
    family: str, carrier: float, duration: float
) -> None:
    drive = np.kron(np.array([[0, 0.01], [0.01, 0]]), np.eye(2)).astype(complex)
    model = replace(
        _model(0.13, 0.06, 0.10),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
    )
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([1.0, 0.8]), np.array([0.0, duration])
    )
    pulse = replace(
        track(1, envelope, duration=duration),
        frequency_ghz=np.array([carrier]),
        amplitude=np.array([0.1]),
    )
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=(family,))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {family: 1}
    assert density_error(result.densities, reference.density) <= 2e-3


def test_period_table_admits_weak_drive_with_near_matched_grouped_coherences() -> None:
    # A large common Bohr frequency does not make the transfer detuning large.
    # The weak drive couples the same qubit transition in each spectator sector.
    drive = np.kron(np.array([[0, 0.006], [0.006, 0]]), np.eye(2)).astype(complex)
    base = _model(0.13, 0.02, 0.03)
    model = replace(
        base,
        energies_ghz=base.energies_ghz + np.array([0.0, 0.0, 9.0, 9.0]),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
    )
    duration = 3.4
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([1.0, 0.8]), np.array([0.0, duration])
    )
    pulse = replace(
        track(1, envelope, duration=duration),
        frequency_ghz=np.array([0.8]),
        amplitude=np.array([0.1]),
    )
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=("period_table",))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"period_table": 1}
    assert density_error(result.densities, reference.density) <= 2e-3
    assert not result.paths.guard_failed_by_family


@pytest.mark.parametrize("envelope_kind", ["constant", "sampled"])
def test_multitone_rwa_retains_bath_only_target_coherence(envelope_kind: str) -> None:
    duration = 3.0
    # Both circular drives act only on |gg><eg|. The receiving coherence
    # |ge><ee| starts at zero and has no path in the Hamiltonian graph.
    positive = np.zeros((4, 4), dtype=complex)
    positive[0, 2] = 0.004
    x, y = positive + positive.conj().T, 1j * (positive - positive.conj().T)
    model = replace(
        _model(0.13, 0.06, 0.10),
        drives=(
            evolution.SecularDrive("drive", x, y),
            evolution.SecularDrive("second", x, y),
        ),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(0.06))), (3, 2, 1j * np.sqrt(0.06))),
            ((0, 1, complex(np.sqrt(0.10))), (2, 3, -1j * np.sqrt(0.10))),
        ),
    )
    envelope = (
        evolution.EnvelopeSpec("constant")
        if envelope_kind == "constant"
        else evolution.EnvelopeSpec(
            "sampled",
            np.array([1.0, 0.91, 0.84]),
            np.array([0, duration / 2, duration]),
        )
    )
    pulse = track(2, envelope, duration=duration)
    shift = evolution.SegmentShift(
        0.0, duration, np.array([0, 0, 0.002, -0.003]), np.zeros((4, 4))
    )
    timeline = replace(
        batch(2, duration=duration),
        tracks=(
            replace(
                pulse,
                frequency_ghz=np.full(2, _QUBIT_GHZ),
                phase_rad=np.array([0.41, 1.19]),
            ),
            replace(
                pulse,
                port="second",
                frequency_ghz=np.full(2, 0.097),
                phase_rad=np.array([-0.77, 0.31]),
            ),
        ),
        segment_shifts=((shift,), (shift,)),
    )
    # The shift spans the whole row. Fold it into the independent oracle's
    # bare energies because its timeline reader does not implement shifts.
    shifted = replace(model, energies_ghz=model.energies_ghz + shift.energy_shift_ghz)
    if envelope_kind == "constant":
        assert evolution.multitone_rwa_diagnostic(
            shifted, ("drive", "second"), (_QUBIT_GHZ, 0.097), (1.0, 1.0), duration
        ).accepted
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.ModelSource(_initial(0), lambda _: shifted)) as oracle,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        reference = converged_reference(oracle, replace(timeline, segment_shifts=()))
        result = routing.evolve(
            engine, source, (timeline,), families=("multitone_rwa",), telemetry=True
        )
    assert result.paths.segments_by_kernel == {"multitone_rwa": 2}
    assert not result.paths.guard_failed_by_family
    if envelope_kind == "sampled":
        assert result.paths.routing["multitone_rwa"].admission_rows == 2
    assert np.min(np.abs(reference.density[:, 3, 1])) > 0.03
    assert density_error(result.densities, reference.density) <= 2e-3


def test_multitone_rwa_playback_keeps_distinct_shifts_in_one_batch() -> None:
    duration = 6.0
    positive = np.zeros((4, 4), dtype=complex)
    positive[0, 2] = 0.001
    x = positive + positive.conj().T
    y = 1j * (positive - positive.conj().T)
    model = replace(
        _model(0.04, 0.06, 0.10),
        drives=(
            evolution.SecularDrive("drive", x, y),
            evolution.SecularDrive("second", x, y),
        ),
    )

    def pair(points: int) -> evolution.TimelineBatch:
        pulse = track(points, evolution.EnvelopeSpec("constant"), duration=duration)
        return replace(
            batch(points, duration=duration),
            tracks=(
                replace(pulse, frequency_ghz=np.full(points, _QUBIT_GHZ)),
                replace(pulse, port="second", frequency_ghz=np.full(points, 0.097)),
            ),
        )

    shifts = tuple(
        evolution.SegmentShift(
            0, duration, np.array([0, 0, 0, detuning]), np.zeros((4, 4))
        )
        for detuning in (0.002, 0.025)
    )
    shots = replace(pair(2), segment_shifts=tuple((shift,) for shift in shifts))
    timeline = pair(1)
    expected = []
    for shift in shifts:
        shifted = replace(
            model, energies_ghz=model.energies_ghz + shift.energy_shift_ghz
        )
        with closing(
            evolution.ModelSource(_initial(0), lambda _, model=shifted: model)
        ) as oracle:
            expected.append(converged_reference(oracle, timeline).density[0])
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (shots,), families=("multitone_rwa",))
    assert result.paths.segments_by_kernel == {"multitone_rwa": 2}
    assert not result.paths.guard_failed_by_family
    assert abs(expected[0][3, 1] - expected[1][3, 1]) > 0.01
    np.testing.assert_allclose(result.densities, expected, rtol=0, atol=2e-3)


@pytest.mark.parametrize(
    "geometry", ["split-bath", "covariant", "gauge-covariant", "two-orders"]
)
def test_single_tone_rwa_keeps_grouped_coherence_in_the_rotating_frame(
    geometry: str,
) -> None:
    duration, amplitude = 4.1, 0.25
    positive = np.zeros((5, 5), dtype=complex)
    positive[0, 3] = 0.006
    if geometry == "two-orders":
        # Source 0--3 carries one photon, while target 1--2--4 carries two.
        # A shift of the component charge cannot equate these differences.
        positive[1, 2] = positive[2, 4] = 0.004
    elif geometry != "gauge-covariant":
        positive[1, 4] = 0.004
    # The gauge-covariant case has a bath target spanning two isolated labels.
    # It can still be made constant by choosing their relative phase origin.
    rates = np.zeros((5, 5))
    rates[1, 0] = rates[4, 3] = 0.12
    line = float(np.sqrt(0.12))
    group = ((1, 0, complex(line)), (4, 3, 1j * line))
    model = evolution.SecularModel(
        (0,),
        "rwa-rotating-bath",
        np.array([0, 0.025, 0.067, _QUBIT_GHZ, 0.109]),
        np.eye(5, dtype=complex),
        (
            evolution.SecularDrive(
                "drive", positive + positive.T, 1j * (positive - positive.T)
            ),
        ),
        rates,
        np.zeros_like(rates),
        coherence_groups=() if geometry == "split-bath" else (group,),
    )
    vector = np.array([1, 0, 0, 1j, 0], dtype=complex) / np.sqrt(2)
    initial = np.outer(vector, vector.conj())
    pulse = replace(
        track(2, evolution.EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=np.full(2, _QUBIT_GHZ),
        phase_rad=np.array([0.41, 1.19]),
        amplitude=np.full(2, amplitude),
    )
    timeline = replace(batch(2, duration=duration), tracks=(pulse,))
    family = "single_tone_rwa"
    assert evolution.single_tone_rwa_diagnostic(
        model, pulse.port, _QUBIT_GHZ, amplitude, duration
    ).accepted
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        reference = converged_reference(source, timeline)
        result = routing.evolve(engine, source, (timeline,), families=(family,))
    assert result.paths.segments_by_kernel == {family: 2}
    assert not result.paths.guard_failed_by_family
    if geometry != "split-bath":
        assert np.min(np.abs(reference.density[:, 1, 4])) > 0.1
    assert density_error(result.densities, reference.density) <= 2e-3


def _gate_case(family: str) -> tuple[evolution.SecularModel, evolution.TimelineBatch]:
    # Only the ground-spectator transition has a drive edge. Its coherence
    # and the target coherence therefore carry different dressed charges.
    positive = np.zeros((4, 4), dtype=complex)
    positive[0, 2] = 0.008
    model = replace(
        _model(0.13, 0.06, 0.10),
        drives=(
            evolution.SecularDrive(
                "drive",
                positive + positive.conj().T,
                1j * (positive - positive.conj().T),
            ),
        ),
    )
    duration = 3.0
    phases = np.array([0.0, 1.2])
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([1.0, 0.98, 0.96]), np.array([0.0, duration / 2, duration])
    )
    pulse = replace(
        track(len(phases), envelope, duration=duration),
        frequency_ghz=np.full(len(phases), _QUBIT_GHZ),
        phase_rad=phases,
        amplitude=np.full(len(phases), 0.25),
    )
    tracks = (pulse,)
    if family == "multitone_gate":
        tracks += (
            replace(
                pulse,
                frequency_ghz=np.full(len(phases), 0.18),
                phase_rad=0.3 - phases,
                amplitude=np.full(len(phases), 0.1),
            ),
        )
    return model, replace(batch(len(phases), duration=duration), tracks=tracks)


@pytest.mark.parametrize("family", ["single_tone_gate", "multitone_gate"])
def test_grouped_bath_transfers_coherence_across_gate_phases(family: str) -> None:
    model, timeline = _gate_case(family)
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(engine, source, (timeline,), families=(family,))
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {family: 2}
    assert not result.paths.guard_failed_by_family
    errors = [
        (phase, density_error(actual, expected))
        for phase, actual, expected in zip(
            timeline.tracks[0].phase_rad,
            result.densities,
            reference.density,
            strict=True,
        )
    ]
    assert all(error <= 2e-3 for _, error in errors), (
        f"{family}: (phase, error) {errors}"
    )


@pytest.mark.parametrize(
    ("relative_turns", "drive_turns"),
    [(8.0, 1e-6), (7.99, 1e-6), (0.0, 8.0)],
    ids=["bohr-alias", "near-bohr-alias", "driven-alias"],
)
def test_single_tone_gate_resolves_fast_grouped_bath_phases(
    relative_turns: float, drive_turns: float
) -> None:
    duration = 32.0
    rate = (0.008 if relative_turns else 0.016) / duration
    # Two relaxation lines transfer the initial |gg><eg| into |ge><ee|.
    # The first 4-versus-8 comparison can place every kick at the same
    # relative phase, missing the near cancellation between those kicks.
    rates = np.zeros((4, 4))
    rates[1, 0] = rates[3, 2] = rate
    positive = np.zeros((4, 4), dtype=complex)
    positive[0, 2] = drive_turns / duration
    model = evolution.SecularModel(
        (0,),
        "grouped-split-alias",
        np.array([0, 0.03, 0.6, 0.63 + relative_turns / duration]),
        np.eye(4, dtype=complex),
        (
            evolution.SecularDrive(
                "drive", positive + positive.T, 1j * (positive - positive.T)
            ),
        ),
        rates,
        np.zeros((4, 4)),
        coherence_groups=(
            ((1, 0, complex(np.sqrt(rate))), (3, 2, complex(np.sqrt(rate)))),
        ),
    )
    envelope = evolution.EnvelopeSpec(
        "sampled",
        np.array([1.0, 1.0 - 1e-5, 1.0], complex),
        np.array([0.0, duration / 2, duration]),
    )
    pulse = replace(
        track(1, envelope, duration=duration),
        frequency_ghz=np.array([0.6]),
        phase_rad=np.array([np.pi / 2]),
        amplitude=np.ones(1),
    )
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(
            engine, source, (timeline,), families=("single_tone_gate",)
        )
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"single_tone_gate": 1}
    assert not result.paths.guard_failed_by_family
    assert density_error(result.densities, reference.density) <= 2e-3


def test_single_tone_gate_reports_split_budget_refusal() -> None:
    model, timeline = _gate_case("single_tone_gate")
    pulse = timeline.tracks[0]
    timeline = replace(
        timeline, tracks=(replace(pulse, amplitude=pulse.amplitude * 1e-6),)
    )
    # Even almost without a drive, the two bath-linked coherences have
    # different Bohr frequencies. A tight budget exposes the split limit.
    with (
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
        pytest.raises(evolution.NoValidKernel, match="split budget"),
    ):
        routing.evolve(
            engine, source, (timeline,), budget=1e-8, families=("single_tone_gate",)
        )


def test_period_table_guard_counts_transfer_between_detuned_coherences() -> None:
    # A very weak drive makes the old drive-only split score negligible.
    # Lab phases and transfer still fail to commute across the spectator jump.
    drive = np.kron(np.array([[0, 0.001], [0.001, 0]]), np.eye(2)).astype(complex)
    model = replace(
        _model(1.1, 0.06, 0.10),
        drives=(evolution.SecularDrive("drive", drive, np.zeros_like(drive)),),
    )
    duration = 3.4
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([1.0, 0.8]), np.array([0.0, duration])
    )
    pulse = replace(
        track(1, envelope, duration=duration), frequency_ghz=np.array([0.8])
    )
    timeline = replace(batch(1, duration=duration), tracks=(pulse,))
    split = replace(model, coherence_groups=())
    with (
        closing(evolution.Engine(1, backend="cpu")) as engine,
        closing(evolution.ModelSource(_initial(0), lambda _: split)) as independent,
        closing(evolution.ModelSource(_initial(0), lambda _: model)) as grouped,
    ):
        baseline = routing.evolve(
            engine, independent, (timeline,), families=("period_table",)
        )
        with pytest.warns(RuntimeWarning, match="accuracy guard failed"):
            result = routing.evolve(
                engine, grouped, (timeline,), families=("period_table",)
            )
    assert not baseline.paths.guard_failed_by_family
    assert result.paths.guard_failed_by_family == {"period_table": 1}


def test_undriven_flux_ramp_near_t1_matches_secular_reference() -> None:
    dc = _model(0.13, 0.06, 0.10)
    bath = replace(dc, coherence_groups=())
    initial = np.diag([0.0, 0.0, 1.0, 0.0]).astype(complex)
    _assert_undriven_flux_ramp_matches_reference(
        dc, bath, initial, 1 / _QUBIT_RELAXATION
    )


def test_undriven_flux_ramp_grouped_bath_matches_secular_reference() -> None:
    dc = _model(0.13, 0.06, 0.10)
    # The quantized bath's eigenvector phases are independent of the
    # waveform eigensolver's gauge. Only the G→E spectator flip has a
    # physical relative line phase here (and its adjoint flips E→G).
    gauge = np.array([1, 1j, -1, 1], dtype=complex)
    groups = (
        ((1, 0, complex(np.sqrt(0.06))), (3, 2, 1j * np.sqrt(0.06))),
        ((0, 1, complex(np.sqrt(0.10))), (2, 3, -1j * np.sqrt(0.10))),
    )
    bath = replace(
        dc,
        eigenvectors=np.diag(gauge),
        coherence_groups=tuple(
            tuple((i, j, a * gauge[i].conjugate() * gauge[j]) for i, j, a in group)
            for group in groups
        ),
    )
    _assert_undriven_flux_ramp_matches_reference(dc, bath, _initial(0), 9.0)


def _assert_undriven_flux_ramp_matches_reference(
    dc: evolution.SecularModel,
    bath: evolution.SecularModel,
    initial: NDArray[np.complex128],
    duration: float,
) -> None:
    # Fixed eigenvectors isolate the bath and dynamic phase from nonadiabatic
    # errors. A large change in the conditional detuning during the middle of
    # the ramp makes the time of a coherence transfer matter.
    bath = replace(bath, level=(1,), identity="ramp-bath")
    dc = replace(dc, rates_per_ns=np.zeros((4, 4)), coherence_groups=())
    expansion = evolution.FluxExpansion(
        np.diag(dc.energies_ghz).astype(complex),
        (
            evolution.FluxTerm(
                0, "sin_2pi", np.diag([0, 0, 0.02, 0.14]).astype(complex)
            ),
        ),
    )
    timeline = replace(
        batch(1, duration=duration),
        flux=evolution.FluxSchedule(np.array([0, 1]), np.zeros(1), np.array([[1]])),
        flux_waveform=evolution.FluxWaveform(
            np.array([0, 3]),
            np.array([0, duration / 3, duration]),
            np.array([[0.0], [0.20], [0.02]]),
        ),
    )
    models = {dc.level: dc, bath.level: bath}
    with (
        closing(
            evolution.ModelSource(initial, models.__getitem__, expansion)
        ) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        result = routing.evolve(
            engine, source, (timeline,), families=("adiabatic_map",)
        )
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"adiabatic_map": 1}
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=2e-3)


def test_echo_continuation_refocuses_stark_detuning_but_not_spectator_switches() -> (
    None
):
    rate, detuning, half = 0.10, 0.14, 11.0
    model = _model(0.0, rate, rate)
    starks = np.array([0.0, 0.0, 0.0, detuning / (2 * np.pi)])
    first = evolution.SegmentShift(0.0, half, starks, np.zeros((4, 4)))
    second = replace(first, start_ns=half, end_ns=2 * half)
    prefix = replace(batch(1, duration=half), segment_shifts=((first,),))
    flip = np.eye(4, dtype=complex)[[2, 3, 0, 1]]
    with (
        closing(evolution.ModelSource(_initial(0.5), lambda level: model)) as source,
        closing(evolution.Engine(1)) as engine,
    ):
        before_flip = routing.evolve(
            engine, source, (prefix,), families=("t4",)
        ).densities
        suffix = replace(
            prefix,
            end_ns=np.array([2 * half]),
            start_ns=np.array([half]),
            segment_shifts=((first, second),),
            segment_boundaries=((half,),),
            initial_densities=flip @ before_flip @ flip.conj().T,
        )
        result = routing.evolve(engine, source, (suffix,), families=("t4",))
    assert result.paths.segments_by_kernel == {"t4": 1}
    # For symmetric switching, the echo is the squared norm of the first
    # half's response; the π pulse conjugates the conditional coherences.
    delta = detuning / 2
    kappa = np.sqrt(rate**2 - delta**2)
    s = np.sinh(kappa * half) / kappa
    expected = np.exp(-2 * (rate + _QUBIT_GAMMA2) * half) * (
        (np.cosh(kappa * half) + rate * s) ** 2 + (delta * s) ** 2
    )
    assert _xy(result.densities)[0] == pytest.approx(expected, abs=1e-12)
