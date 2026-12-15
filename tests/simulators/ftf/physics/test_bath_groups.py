"""FTF common baths through the public builder and Engine interfaces."""

import re
from collections import Counter
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import evolution, routing
from zcu_tools.simulators.ftf import physics as ftf
from zcu_tools.simulators.ftf.physics.model import prefix_model_source

from tests.simulate.evolution.contract.reference import converged_reference

_DC = (0, 0, 0)


@pytest.fixture
def resonators() -> tuple[ftf.Resonator, ftf.Resonator]:
    return (
        ftf.Resonator(6.0, (0.02, 0.01, 0.0), 0.002, 0.001, 0.0),
        ftf.Resonator(6.2, (0.0, 0.01, 0.03), 0.003, 0.001, 0.0),
    )


@pytest.fixture
def nominal() -> ftf.JointModel:
    f1 = ftf.FluxoniumCircuit(6.27, 1.41, 0.80, 24, 4, 1e6, 1e8, 2e-7, 2e-6)
    f2 = ftf.FluxoniumCircuit(5.71, 1.30, 0.59, 24, 4, 1e6, 1e8, 2e-7, 2e-6)
    coupler = ftf.SquidCircuit(16.4, 0.32, 0.58536585, 8, 4, q_cap=1e6, aphi=2e-6)
    return ftf.JointModel(
        ftf.JointParameters(f1, coupler, f2, 0.157, 0.156, 0.055, 24),
        np.array([0.5, 0.658, 0.5]),
        temperature_k=0.05,
    )


@pytest.fixture
def synthetic_bath() -> ftf.JointModel:
    # Two levels per qubit and a frozen coupler give matching spectator
    # transitions with enough relaxation to distinguish grouped and split baths.
    f1 = ftf.FluxoniumCircuit(3.0, 0.8, 0.6, 8, 2, q_cap=400, aphi=0.002)
    f2 = ftf.FluxoniumCircuit(3.5, 0.85, 0.55, 8, 2, q_cap=600)
    coupler = ftf.SquidCircuit(9.0, 0.4, 0.2, 3, 1)
    return ftf.JointModel(
        ftf.JointParameters(f1, coupler, f2, 0.0, 0.0, 0.0, 4),
        np.array([0.34, 0.21, 0.43]),
        temperature_k=0.06,
        k=1,
    )


def test_purcell_groups_keep_both_resonators_and_intrinsic_bath_separate(
    synthetic_bath: ftf.JointModel, resonators: tuple[ftf.Resonator, ftf.Resonator]
) -> None:
    # All three baths see the same F1 flips, conditioned on the F2 spectator.
    # Opposite signs on the ports must not interfere across R1 and R2.
    joint = _with_grouping(synthetic_bath, k=1, minimum_rate_per_ns=1e-12)
    r1 = replace(resonators[0], charge_coefficients_ghz=(0.02, 0, 0))
    r2 = replace(resonators[1], charge_coefficients_ghz=(-0.03, 0, 0))
    off1 = replace(r1, charge_coefficients_ghz=(0, 0, 0))
    off2 = replace(r2, charge_coefficients_ghz=(0, 0, 0))

    def groups(first: ftf.Resonator, second: ftf.Resonator):
        model = joint.secular_model(_DC, (), resonators=(first, second))
        return Counter(
            frozenset((target, source) for target, source, _ in group)
            for group in model.coherence_groups
        )

    intrinsic = groups(off1, off2)
    first_only = groups(r1, off2) - intrinsic
    second_only = groups(off1, r2) - intrinsic
    assert sum(first_only.values()) == sum(second_only.values()) == 2
    assert first_only == second_only
    assert first_only.keys() <= intrinsic.keys()
    assert groups(r1, r2) == intrinsic + first_only + second_only


def _with_grouping(
    joint: ftf.JointModel, *, k: float, minimum_rate_per_ns: float = 0.0
) -> ftf.JointModel:
    return ftf.JointModel(
        joint.parameters,
        joint.dc_flux,
        temperature_k=joint.temperature_k,
        k=k,
        minimum_rate_per_ns=minimum_rate_per_ns,
    )


@pytest.mark.parametrize("field", ["k", "minimum_rate_per_ns"])
@pytest.mark.parametrize("invalid", [-1.0, float("inf"), float("nan")])
def test_joint_constructor_rejects_invalid_grouping_scales(
    field: str, invalid: float
) -> None:
    fluxonium = ftf.FluxoniumCircuit(3.0, 0.8, 0.6, 8, 2)
    coupler = ftf.SquidCircuit(9.0, 0.4, 0.2, 3, 1)
    parameters = ftf.JointParameters(fluxonium, coupler, fluxonium, 0, 0, 0, 4)

    with pytest.raises(ValueError, match="grouping.*finite and nonnegative"):
        ftf.JointModel(
            parameters,
            np.array([0.34, 0.21, 0.43]),
            temperature_k=0.06,
            **{field: invalid},
        )


def test_nominal_ftf_builds_groups_and_adc_uses_total_rates(
    nominal, resonators
) -> None:
    model = nominal.secular_model(_DC, (), resonators=resonators)
    assert model.coherence_groups, "FTF builder did not supply common-bath groups"
    np.testing.assert_array_equal(
        ftf.readout_model(nominal, resonators).rates_per_ns, model.rates_per_ns
    )


@pytest.mark.parametrize(
    ("k", "require_groups"), [(1.0, False), (64.0, True)], ids=["narrow", "wide"]
)
def test_prefix_recomputes_groups_in_its_own_projection(
    nominal, resonators, k: float, require_groups: bool
) -> None:
    joint = _with_grouping(nominal, k=k)
    prefix_joint = joint.energy_prefix(4)
    direct = prefix_joint.secular_model(_DC, (), resonators=resonators)
    if require_groups:
        assert direct.coherence_groups, (
            "the wide-window fixture must exercise common jumps"
        )
    with (
        closing(ftf.model_source(joint, (), resonators=resonators)) as upper,
        closing(
            prefix_model_source(prefix_joint, upper, resonators=resonators)
        ) as source,
    ):
        prefix = source.model(_DC)
    assert {frozenset(group) for group in prefix.coherence_groups} == {
        frozenset(group) for group in direct.coherence_groups
    }


@pytest.mark.parametrize(
    ("k", "floor"), [(2.0, 1e-12), (1.0, 2e-12)], ids=["linewidth", "floor"]
)
def test_ftf_model_identity_covers_grouping_parameters(
    synthetic_bath, resonators, k: float, floor: float
) -> None:
    # Both positive floors exclude roundoff-sized couplings in the dressed basis.
    baseline = _with_grouping(synthetic_bath, k=1, minimum_rate_per_ns=1e-12)
    model = baseline.secular_model(_DC, (), resonators=resonators)
    assert model.coherence_groups, "FTF builder did not supply common-bath groups"
    weakest_rate = min(
        abs(amplitude) ** 2
        for group in model.coherence_groups
        for _, _, amplitude in group
    )
    assert weakest_rate > floor
    other = _with_grouping(synthetic_bath, k=k, minimum_rate_per_ns=floor)
    changed = other.secular_model(_DC, (), resonators=resonators)
    assert changed.coherence_groups == model.coherence_groups
    assert changed.identity != model.identity


def test_rejected_group_warning_identifies_ftf_flux_and_lines(
    nominal, resonators
) -> None:
    # The wide window puts multiple decays into one candidate at this off-DC point.
    joint = _with_grouping(nominal, k=1e8).energy_prefix(4)
    with pytest.warns(
        RuntimeWarning, match="near-frequency.*shared source or target"
    ) as caught:
        joint.secular_model((10, -2, 3), (), resonators=resonators)

    warning = next(
        str(item.message) for item in caught if "near-frequency" in str(item.message)
    )
    assert re.search(r"\(0\.51,\s*0\.656,\s*0\.503\)\s*Phi0", warning), warning
    lines = set(re.findall(r"(\d+)\s*->\s*(\d+)", warning))
    assert {("1", "0"), ("2", "0")} <= lines, warning


def test_shifted_model_keeps_the_builders_groups(nominal, resonators) -> None:
    broader_bath = _with_grouping(nominal, k=64)
    with closing(
        ftf.model_source(broader_bath.energy_prefix(4), (), resonators=resonators)
    ) as source:
        model = source.model(_DC)
        assert model.coherence_groups, "FTF builder did not supply common-bath groups"
        shifts = np.array([0.0, 0.004, 0.01, 0.02])
        content = source.register_shift(
            evolution.SegmentShift(0, 3, shifts, np.zeros((4, 4)))
        )
        shifted = source.shifted_model(_DC, content)
        np.testing.assert_array_equal(shifted.energies_ghz, model.energies_ghz + shifts)
        assert shifted.coherence_groups == model.coherence_groups


def test_ftf_full_and_secular_baths_evolve_the_same_density(
    synthetic_bath, resonators
) -> None:
    joint = synthetic_bath
    model = joint.secular_model(_DC, (), resonators=resonators)
    assert model.coherence_groups, "FTF builder did not supply common-bath groups"
    numeric = joint.fixed_numeric_model(joint.dc_flux, (), resonators=resonators)
    v = model.eigenvectors
    full = replace(
        model,
        identity="ftf-full-bath",
        rates_per_ns=np.zeros((4, 4)),
        dephasing_per_ns=np.zeros((4, 4)),
        coherence_groups=(),
        collapse_operators=tuple(
            v.conj().T @ op @ v for op in numeric.collapse_operators
        ),
    )
    split = replace(model, coherence_groups=())
    state = np.array([1, 1j, -1j, 1], dtype=complex) / 2
    initial = np.asarray(np.outer(state, state.conj()), dtype=np.complex128)
    timeline = evolution.TimelineBatch(
        np.arange(2),
        (),
        evolution.FluxSchedule(
            np.arange(3), np.zeros(2), np.zeros((2, 3), dtype=np.int64)
        ),
        np.array([0.9, 2.7]),
    )
    with (
        closing(evolution.ModelSource(initial, lambda _: model)) as grouped,
        closing(evolution.ModelSource(initial, lambda _: split)) as independent,
        closing(evolution.ModelSource(initial, lambda _: full)) as complete,
        closing(evolution.Engine(1, backend="cpu")) as t4,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        secular = routing.evolve(
            t4, grouped, (timeline,), budget=1e-9, families=("t4",)
        ).densities
        ungrouped = routing.evolve(
            t4, independent, (timeline,), budget=1e-9, families=("t4",)
        ).densities
        explicit = routing.evolve(engine, complete, (timeline,), budget=1e-9).densities
    assert np.max(np.abs(secular - ungrouped)) > 1e-3
    np.testing.assert_allclose(secular, explicit, rtol=0, atol=2e-7)


@pytest.mark.parametrize(
    "family", ["dop853", "flux_dop853", "shaped_sambe", "multitone_gate"]
)
def test_ftf_builder_groups_transfer_coherence_during_a_drive(
    synthetic_bath: ftf.JointModel,
    resonators: tuple[ftf.Resonator, ftf.Resonator],
    family: str,
) -> None:
    drive = evolution.DriveSource("mw", synthetic_bath.charge_operator(0))
    state = np.array([1, 1j, -1j, 1], dtype=complex) / 2
    initial = np.asarray(np.outer(state, state.conj()), dtype=np.complex128)
    duration = np.array([2.7])
    envelope = evolution.EnvelopeSpec(
        "sampled", np.array([1.0, 0.8]), np.array([0.0, duration[0]])
    )
    track = evolution.DriveTrack(
        "mw",
        np.zeros(1),
        duration,
        np.array([0.4]),
        np.array([0.3]),
        np.array([0.0002 if family in ("shaped_sambe", "multitone_gate") else 0.02]),
        (envelope,),
        np.zeros(1, dtype=int),
        np.ones(1, dtype=bool),
    )
    timeline = evolution.TimelineBatch(
        np.arange(1),
        (track,),
        evolution.FluxSchedule(np.arange(2), np.zeros(1), np.zeros((1, 3), dtype=int)),
        duration,
        segment_boundaries=((1.35,),),
        start_ns=np.zeros(1),
        initial_densities=initial[None, :, :],
    )
    if family == "multitone_gate":
        timeline = replace(
            timeline,
            tracks=(track, replace(track, frequency_ghz=np.array([0.63]))),
        )
    if family == "flux_dop853":
        waveform = evolution.FluxWaveform(
            np.array([0, 3]),
            np.array([0.0, 0.8, duration[0]]),
            synthetic_bath.dc_flux
            + np.array([[0.0, 0, 0], [0.008, 0, 0], [-0.004, 0, 0]]),
        )
        timeline = replace(timeline, flux_waveform=waveform)
    with (
        closing(
            ftf.model_source(synthetic_bath, (drive,), resonators=resonators)
        ) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        assert source.model(_DC).coherence_groups
        budget = 1e-3 if family in ("shaped_sambe", "multitone_gate") else 1e-5
        result = routing.evolve(
            engine, source, (timeline,), budget=budget, families=(family,)
        )
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {family: 2}
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=budget)


def test_ftf_builder_groups_relax_and_transfer_coherence_on_undriven_flux(
    synthetic_bath: ftf.JointModel, resonators: tuple[ftf.Resonator, ftf.Resonator]
) -> None:
    joint = synthetic_bath
    with (
        closing(ftf.model_source(joint, (), resonators=resonators)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        group = max(
            source.model(_DC).coherence_groups,
            key=lambda lines: abs(lines[0][2] * lines[1][2]),
        )
        (target_i, source_i, _), (target_j, source_j, _) = group[:2]
        state = np.zeros(4, dtype=complex)
        state[[source_i, source_j]] = 1 / np.sqrt(2)
        initial = np.outer(state, state.conj())
        duration = 2.7
        # This small excursion exercises the exact FTF waveform expansion
        # without making the independent solution sensitive to nonadiabaticity.
        endpoint = joint.dc_flux + np.array([4e-5, 0.0, 0.0])
        timeline = evolution.TimelineBatch(
            np.array([0]),
            (),
            evolution.FluxSchedule(np.array([0, 1]), np.zeros(1), np.array([_DC])),
            np.array([duration]),
            flux_waveform=evolution.FluxWaveform(
                np.array([0, 2]),
                np.array([0, duration]),
                np.stack([joint.dc_flux, endpoint]),
            ),
            start_ns=np.zeros(1),
            initial_densities=initial[None],
        )
        result = routing.evolve(
            engine, source, (timeline,), families=("adiabatic_map",)
        )
        reference = converged_reference(source, timeline)
    assert result.paths.segments_by_kernel == {"adiabatic_map": 1}
    assert abs(reference.density[0, target_i, target_j]) > 2e-3
    assert np.max(np.abs(np.diag(reference.density[0] - initial))) > 2e-3
    np.testing.assert_allclose(result.densities, reference.density, rtol=0, atol=2e-3)
