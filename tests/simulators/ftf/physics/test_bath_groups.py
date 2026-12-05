"""FTF common baths through the public builder and Engine interfaces."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import evolution
from zcu_tools.simulate.baths import DEFAULT_GROUPING_K
from zcu_tools.simulators.ftf import physics as ftf
from zcu_tools.simulators.ftf.physics.model import prefix_model_source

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
def broader_bath(nominal: ftf.JointModel) -> ftf.JointModel:
    # The four-state projection drops thermal leakage and narrows its lines.
    # Use a wider window to keep the prefix and shift comparisons non-vacuous.
    return ftf.JointModel(nominal.parameters, nominal.dc_flux, temperature_k=0.05, k=64)


def test_nominal_ftf_builds_groups_without_changing_adc_rates(
    nominal, resonators
) -> None:
    model = nominal.secular_model(_DC, (), resonators=resonators)
    assert model.coherence_groups, "FTF builder did not supply common-bath groups"
    np.testing.assert_array_equal(model.rates_per_ns, nominal.rates(nominal.dc_flux))
    np.testing.assert_array_equal(
        ftf.readout_model(nominal, resonators).rates_per_ns, model.rates_per_ns
    )


def test_prefix_recomputes_groups_in_its_own_projection(
    nominal, broader_bath, resonators
) -> None:
    upper = ftf.model_source(nominal, (), resonators=resonators)
    assert upper.model(_DC).coherence_groups, (
        "FTF builder did not supply common-bath groups"
    )
    narrowed = ftf.JointModel(
        nominal.parameters, nominal.dc_flux, temperature_k=0.05, k=1
    )
    narrow = narrowed.energy_prefix(4)
    narrow_source = ftf.model_source(narrowed, (), resonators=resonators)
    narrow_prefix = prefix_model_source(
        narrow, narrow_source, resonators=resonators
    ).model(_DC)
    assert not narrow_prefix.coherence_groups

    broader_upper = ftf.model_source(broader_bath, (), resonators=resonators)
    prefix_joint = broader_bath.energy_prefix(4)
    prefix = prefix_model_source(
        prefix_joint, broader_upper, resonators=resonators
    ).model(_DC)
    direct = prefix_joint.secular_model(_DC, (), resonators=resonators)
    assert direct.coherence_groups and prefix.coherence_groups
    assert {frozenset(group) for group in prefix.coherence_groups} == {
        frozenset(group) for group in direct.coherence_groups
    }


@pytest.mark.parametrize(
    "change", [{"k": DEFAULT_GROUPING_K * 1.000001}, {"minimum_rate_per_ns": 1e-30}]
)
def test_ftf_model_identity_covers_grouping_parameters(
    nominal, resonators, change
) -> None:
    model = nominal.secular_model(_DC, (), resonators=resonators)
    assert model.coherence_groups, "FTF builder did not supply common-bath groups"
    other = ftf.JointModel(
        nominal.parameters, nominal.dc_flux, temperature_k=0.05, **change
    )
    changed = other.secular_model(_DC, (), resonators=resonators)
    assert changed.coherence_groups == model.coherence_groups
    assert changed.identity != model.identity


def test_shifted_model_keeps_the_builders_groups(
    nominal, broader_bath, resonators
) -> None:
    assert nominal.secular_model(_DC, (), resonators=resonators).coherence_groups, (
        "FTF builder did not supply common-bath groups"
    )
    with closing(
        ftf.model_source(broader_bath.energy_prefix(4), (), resonators=resonators)
    ) as source:
        model = source.model(_DC)
        assert model.coherence_groups
        shifts = np.array([0.0, 0.004, 0.01, 0.02])
        content = source.register_shift(
            evolution.SegmentShift(0, 3, shifts, np.zeros((4, 4)))
        )
        shifted = source.shifted_model(_DC, content)
        np.testing.assert_array_equal(shifted.energies_ghz, model.energies_ghz + shifts)
        assert shifted.coherence_groups == model.coherence_groups


def test_ftf_full_and_secular_baths_evolve_the_same_density(resonators) -> None:
    # Retain two levels of each qubit, with a frozen spectator coupler. Use
    # stronger relaxation so dropping a common jump would change the density.
    f1 = ftf.FluxoniumCircuit(3.0, 0.8, 0.6, 8, 2, q_cap=400, aphi=0.002)
    f2 = ftf.FluxoniumCircuit(3.5, 0.85, 0.55, 8, 2, q_cap=600)
    coupler = ftf.SquidCircuit(9.0, 0.4, 0.2, 3, 1)
    joint = ftf.JointModel(
        ftf.JointParameters(f1, coupler, f2, 0.0, 0.0, 0.0, 4),
        np.array([0.34, 0.21, 0.43]),
        temperature_k=0.06,
    )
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
        closing(evolution.Engine(1, families=("t4",), backend="cpu")) as t4,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        secular = t4.evolve(grouped, (timeline,), budget=1e-9).densities
        ungrouped = t4.evolve(independent, (timeline,), budget=1e-9).densities
        explicit = engine.evolve(complete, (timeline,), budget=1e-9).densities
    assert np.max(np.abs(secular - ungrouped)) > 1e-3
    np.testing.assert_allclose(secular, explicit, rtol=0, atol=2e-7)
