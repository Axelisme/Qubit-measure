"""DC photon-induced transitions in a calibrated retained FTF basis."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulators.ftf import physics


@pytest.fixture
def mist_dc() -> tuple[physics.JointModel, tuple[physics.Resonator, physics.Resonator]]:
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
    return joint, resonators


@pytest.fixture
def publications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    # Equal results cannot distinguish a hit from a new publication.
    writes: list[tuple[NumericCache, bytes]] = []
    publish = NumericCache.put

    def record(cache: NumericCache, key: bytes, payload: bytes) -> None:
        writes.append((cache, key))
        publish(cache, key, payload)

    monkeypatch.setattr(NumericCache, "put", record)
    return writes


@pytest.mark.parametrize("cavity", [0, 1])
def test_disk_table_reopens_without_republishing_and_extends_exactly(
    mist_dc, publications, cavity: int
) -> None:
    joint, resonators = mist_dc
    cached = physics.PhotonTransitions.cached
    levels = (4, 16, 64, 256, 1000)
    prefix = None
    ascending = {}
    for level in levels:
        ascending[level] = cached(joint, resonators, cavity, level, prefix=prefix)
        prefix = cached(joint, resonators, cavity, float(level))
    assert len(publications) == len(levels)
    dt = np.array([2100.0])
    for level in reversed(levels):
        reopened = cached(joint, resonators, cavity, level)
        direct = physics.PhotonTransitions(joint, resonators, cavity, level)
        means = [0, level]
        if level >= 256:
            means.extend([112, 113, 114])
        if level == 1000:
            means.append(1001)
        for mean in means:
            counts = np.full((1, 24), float(mean))
            rates = direct.integrated_rates(counts, dt)
            transfer = direct.transfer(counts, dt)
            for table in (ascending[level], reopened):
                assert table.integrated_rates(counts, dt).tobytes() == rates.tobytes()
                assert table.transfer(counts, dt).tobytes() == transfer.tobytes()
    assert len(publications) == len(levels)


def test_each_physical_input_separates_disk_tables(mist_dc, publications) -> None:
    joint, pair = mist_dc
    cached = physics.PhotonTransitions.cached
    cached(joint, pair, 0, 4)
    parameters = joint.parameters
    for axis in range(3):
        flux = joint.dc_flux.copy()
        flux[axis] = np.nextafter(flux[axis], np.inf)
        adjacent = physics.JointModel(
            parameters, flux, temperature_k=joint.temperature_k
        )
        cached(adjacent, pair, 0, 4)
    for params, temperature in (
        (parameters, 0.051),
        (replace(parameters, f1=replace(parameters.f1, q_cap=2e6)), 0.05),
        (replace(parameters, retained_levels=23), 0.05),
        (replace(parameters, g12_ghz=-parameters.g12_ghz), 0.05),
    ):
        other = physics.JointModel(params, joint.dc_flux, temperature_k=temperature)
        cached(other, pair, 0, 4)
    first, second = pair
    cached(joint, (replace(first, frequency_ghz=7.18), second), 0, 4)
    cached(joint, (first, replace(second, thermal_occupation=0.01)), 0, 4)
    cached(joint, (second, first), 1, 4)
    cached(joint, pair, 1, 4)
    assert len({key for _, key in publications}) == 12
    cached(joint, pair, 0, 4)
    assert len(publications) == 12


def test_bad_tier_cavity_or_prefix_fails_even_with_a_warm_target(
    mist_dc, publications
) -> None:
    joint, pair = mist_dc
    cached = physics.PhotonTransitions.cached
    target = cached(joint, pair, 0, 16)
    other = cached(joint, pair, 1, 4)
    for cavity, tier in ((-1, 16), (2, 16), (0, 8), (0, np.inf)):
        with pytest.raises(ValueError, match="cavity|tier"):
            cached(joint, pair, cavity, tier)
    for prefix in (target, other, physics.PhotonTransitions(joint, pair, 0, 8)):
        with pytest.raises(ValueError, match="prefix"):
            cached(joint, pair, 0, 16, prefix=prefix)
    assert len(publications) == 2


def test_cached_rejects_prefix_from_a_different_dc_projection(
    mist_dc, publications
) -> None:
    joint, pair = mist_dc
    projected = joint.energy_prefix(12)
    direct = physics.JointModel(
        projected.parameters, projected.dc_flux, temperature_k=projected.temperature_k
    )
    assert projected.parent_vectors.tobytes() != direct.parent_vectors.tobytes()
    cached = physics.PhotonTransitions.cached
    prefix = cached(projected, pair, 0, 4)
    cached(direct, pair, 0, 16)

    with pytest.raises(ValueError, match="prefix"):
        cached(direct, pair, 0, 16, prefix=prefix)


@pytest.mark.parametrize("warm", [False, True])
def test_cached_rejects_prefix_from_different_blas_settings(
    mist_dc, publications, warm: bool
) -> None:
    joint, pair = mist_dc
    cached = physics.PhotonTransitions.cached
    with threadpool_limits(limits=1, user_api="blas"):
        prefix = cached(joint, pair, 0, 4)
    with threadpool_limits(limits=2, user_api="blas"):
        if warm:
            cached(joint, pair, 0, 16)
        with pytest.raises(ValueError, match="prefix"):
            cached(joint, pair, 0, 16, prefix=prefix)
    assert len(publications) == (2 if warm else 1)


@pytest.mark.parametrize("damage", ["invalid_format", "nonorthogonal_drive"])
def test_invalid_table_with_intact_storage_checksum_is_replaced(
    mist_dc, publications, damage: str
) -> None:
    joint, pair = mist_dc
    cached = physics.PhotonTransitions.cached
    expected = cached(joint, pair, 0, 16)
    ((store, key),) = publications
    payload = store.get(key)
    assert payload is not None
    if damage == "nonorthogonal_drive":
        with np.load(BytesIO(payload), allow_pickle=False) as arrays:
            record = dict(arrays)
        modes = record["modes"]
        modes[:, 1] = modes[:, 0]
        corrupt = BytesIO()
        np.savez(corrupt, **record)
        payload = corrupt.getvalue()
    else:
        payload = b"not a numerical table"
    store.put(key, payload)
    rebuilt = cached(joint, pair, 0, 16)
    restored = cached(joint, pair, 0, 16)
    assert len(publications) == 3
    counts = np.full((1, 24), 15.0)
    dt = np.array([2100.0])
    for table in (rebuilt, restored):
        np.testing.assert_array_equal(
            table.transfer(counts, dt), expected.transfer(counts, dt)
        )


def test_photon_transfer_has_a_resolved_crossing_and_saturates_decay(mist_dc) -> None:
    joint, resonators = mist_dc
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


def test_weak_light_extra_rates_scale_with_photon_count(mist_dc) -> None:
    joint, resonators = mist_dc
    table = physics.PhotonTransitions(joint, resonators, 1, 30)
    duration = np.array([2100.0])
    dim_photons = np.full((1, 24), 0.001)
    dim_rates = table.integrated_rates(dim_photons, duration)[0]
    brighter_rates = table.integrated_rates(2 * dim_photons, duration)[0]

    # With no crossing near vacuum, weak-drive decay is quadratic in field
    # amplitude, so doubling mean photons doubles the ground state's rate.
    assert dim_rates.sum() > 0
    assert brighter_rates.sum() == pytest.approx(2 * dim_rates.sum(), rel=0.01)


def test_add_both_cavity_rates_before_forming_one_transfer(mist_dc) -> None:
    joint, resonators = mist_dc
    assert callable(getattr(physics.PhotonTransitions, "integrated_rates", None)), (
        "the photon table does not expose its integrated rates"
    )
    assert callable(getattr(physics, "transfer_from_rates", None)), (
        "integrated rates cannot be composed before forming a transfer"
    )
    duration = np.array([600.0, 1500.0])
    photons = (np.full((2, 24), 130.0), np.full((2, 24), 113.0))
    tables = tuple(physics.PhotonTransitions(joint, resonators, c, 130) for c in (0, 1))
    rates = tuple(
        table.integrated_rates(n, duration)
        for table, n in zip(tables, photons, strict=True)
    )
    for table, n, rate in zip(tables, photons, rates, strict=True):
        assert rate.shape == (24, 24)
        assert np.all(rate >= 0) and np.any(rate > 0)
        np.testing.assert_array_equal(np.diag(rate), 0)
        np.testing.assert_array_equal(
            table.transfer(n, duration), physics.transfer_from_rates(rate)
        )
    combined = physics.transfer_from_rates(rates[0] + rates[1])
    assert (combined >= 0).all()
    np.testing.assert_allclose(combined.sum(axis=1), 1, atol=1e-13, rtol=0)
