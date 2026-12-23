from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits
from zcu_tools.simulate import photon_transitions
from zcu_tools.simulate.baths import (
    BathSource,
    CapacitiveLoss,
    InductiveLoss,
    PurcellLoss,
)
from zcu_tools.simulate.fluxonium.model import SingleFluxoniumModel
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulate.photon_transitions import PhotonModel, PhotonTable

_STATES = 10
_WIDTHS = np.full(40, 25.0)


@pytest.fixture
def sidebands(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the sideband rates of each growth; equal results cannot show reuse."""
    evaluated: list[int] = []
    spectrum = photon_transitions.bath_spectrum

    def record(gaps: NDArray[np.float64], temperature: float, channel):
        evaluated.append(gaps.size)
        return spectrum(gaps, temperature, channel)

    monkeypatch.setattr(photon_transitions, "bath_spectrum", record)
    return evaluated


@pytest.fixture
def writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Use an empty private disk cache and record the key of every write.

    A repeated write leaves the same stored bytes, so only the calls show it.
    """
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    keys: list[bytes] = []
    publish = NumericCache.put

    def record(cache: NumericCache, key: bytes, payload: bytes) -> None:
        keys.append(key)
        publish(cache, key, payload)

    monkeypatch.setattr(NumericCache, "put", record)
    return keys


def _disk() -> NumericCache:
    return NumericCache("test.photon-table", version=1)


def _fluxonium_model(
    flux: float = 0.5, frequency_ghz: float = 6.45, *, joint: bool = False
) -> PhotonModel:
    """Couple a small fluxonium to one lossy cavity; joint selects the coarse grid.

    The default pairs of dressed states cross near 2, 14 and 37 photons, so
    reads of different strengths need different parts of the crossing list.
    """
    circuit = SingleFluxoniumModel(
        (5.0, 1.1, 0.6), flux, cutoff=30, retained_levels=_STATES, temperature_k=0.05
    )
    charge = circuit.charge_operator()
    coupling = 0.1 * charge
    return PhotonModel(
        energies_ghz=circuit.energies_ghz,
        frequency_ghz=frequency_ghz,
        coupling_ghz=coupling,
        sources=(
            BathSource(charge, CapacitiveLoss(1.1, 1e5)),
            BathSource(coupling, PurcellLoss(frequency_ghz, 2 * np.pi * 0.0011)),
        ),
        temperature_k=circuit.temperature_k,
        vacuum_rates_per_ns=np.zeros((_STATES, _STATES)),
        single_flux_phi0=None if joint else circuit.dc_flux,
    )


def _rising_field(peak: float) -> NDArray[np.float64]:
    """Mean photons (time, DC state) of a ramp that differs between states."""
    return np.linspace(0, peak, len(_WIDTHS))[:, None] * np.linspace(1, 0.6, _STATES)


def test_light_drives_transitions_only_with_cavity_coupling() -> None:
    # The diagonal bath cannot change the undriven DC populations.
    source = BathSource(np.diag([1.0, -1.0]).astype(complex), PurcellLoss(6.0, 0.02))
    durations = np.array([100.0])
    photons = np.full((1, 2), 4.0)
    for coupling in (0.0, 0.1):
        model = PhotonModel(
            energies_ghz=np.array([0.0, 4.5]),
            frequency_ghz=6.0,
            coupling_ghz=np.array([[0, coupling], [coupling, 0]], dtype=complex),
            sources=(source,),
            temperature_k=0.02,
            vacuum_rates_per_ns=np.zeros((2, 2)),
        )
        table = PhotonTable(model)
        np.testing.assert_array_equal(
            table.transfer(np.zeros_like(photons), durations), np.eye(2)
        )
        transfer = table.transfer(photons, durations)
        if coupling == 0:
            np.testing.assert_allclose(transfer, np.eye(2), atol=1e-12)
        else:
            assert transfer[0, 1] + transfer[1, 0] > 0
            np.testing.assert_allclose(transfer.sum(axis=1), 1.0)


def test_ramp_through_a_narrow_purcell_resonance() -> None:
    circuit = SingleFluxoniumModel(
        (5.0, 1.1, 0.6), 0.55, cutoff=40, retained_levels=21, temperature_k=0.05
    )
    coupling = 0.03 * circuit.charge_operator()
    model = PhotonModel(
        energies_ghz=circuit.energies_ghz,
        frequency_ghz=7.2,
        coupling_ghz=coupling,
        sources=(BathSource(coupling, PurcellLoss(7.2, 2 * np.pi * 0.0011)),),
        temperature_k=circuit.temperature_k,
        vacuum_rates_per_ns=np.zeros((21, 21)),
        single_flux_phi0=circuit.dc_flux,
    )
    # Midpoint samples of a 212.5 ns ramp from vacuum to 170 photons.
    ramp = np.broadcast_to(np.linspace(0.1, 169.9, 850)[:, None], (850, 21))
    transfer = PhotonTable(model).transfer(ramp, np.full(850, 0.25))
    # Refined amplitude spacings 0.0125 and 0.00625 agree within 5e-6.
    np.testing.assert_allclose(transfer[0, 9], 0.083285, atol=0.01, rtol=0)


@pytest.mark.parametrize(
    "inputs",
    [{"flux": 0.0, "frequency_ghz": 4.35}, {}, {"joint": True}],
    ids=["integer flux", "half flux", "joint"],
)
def test_earlier_reads_never_change_a_result(inputs) -> None:
    model = _fluxonium_model(**inputs)
    # The next crossing after 1.7 or 3.5 photons is just beyond that read's
    # grid, close enough to change its last bits if a longer list were used.
    peaks = (0.05, 1.7, 3.5, 57.0)
    fresh = {
        peak: PhotonTable(model).transfer(_rising_field(peak), _WIDTHS).tobytes()
        for peak in peaks
    }
    for order in (peaks, peaks[::-1], (3.5, 0.05, 57.0, 1.7)):
        table = PhotonTable(model)
        for peak in (*order, *order):
            transfer = table.transfer(_rising_field(peak), _WIDTHS)
            assert transfer.tobytes() == fresh[peak]


def test_batched_traces_match_separate_reads_exactly() -> None:
    model = _fluxonium_model()
    peaks = (57.0, 0.0, 3.5, 14.0)
    lengths = (40, 40, 40, 23)
    photons = np.stack([_rising_field(peak) for peak in peaks])
    widths = np.stack([_WIDTHS] * len(peaks))
    for row, length in zip(widths, lengths, strict=True):
        # Zero-width padding may hold any photon count.
        row[length:] = 0
    batch = PhotonTable(model).integrated_rates_batch(photons, widths)
    for rates, trace, row, length in zip(batch, photons, widths, lengths, strict=True):
        alone = PhotonTable(model).integrated_rates(trace[:length], row[:length])
        assert rates.tobytes() == alone.tobytes()
    assert not batch[1].any() and batch[0].any()


def test_table_grows_only_for_a_higher_peak() -> None:
    table = PhotonTable(_fluxonium_model())
    sizes = [table.nbytes]
    for peak in (0.0, 1.7, 0.05, 1.7, 14.0):
        table.transfer(_rising_field(peak), _WIDTHS)
        sizes.append(table.nbytes)
    empty, vacuum, first, lower, again, higher = sizes
    assert empty == vacuum < first == lower == again < higher


def test_growth_after_a_blas_change_rebuilds_every_row(sidebands: list[int]) -> None:
    model = _fluxonium_model()

    def growth(table: PhotonTable) -> int:
        sidebands.clear()
        table.transfer(_rising_field(14.0), _WIDTHS)
        return sum(sidebands)

    kept, changed = PhotonTable(model), PhotonTable(model)
    with threadpool_limits(limits=1, user_api="blas"):
        for table in (kept, changed):
            table.transfer(_rising_field(1.7), _WIDTHS)
        added = growth(kept)
    with threadpool_limits(limits=2, user_api="blas"):
        rebuilt = growth(changed)
        complete = growth(PhotonTable(model))
    assert 0 < added < rebuilt == complete


def test_invalid_traces_are_rejected() -> None:
    table = PhotonTable(_fluxonium_model())
    photons = _rising_field(1.7)
    negative = photons.copy()
    negative[3, 0] = -1e-9
    for bad_photons, bad_widths in (
        (photons[:, :-1], _WIDTHS),
        (photons[:-1], _WIDTHS),
        (negative, _WIDTHS),
        (np.where(photons > 1, np.inf, photons), _WIDTHS),
        (photons, -_WIDTHS),
    ):
        with pytest.raises(ValueError, match="photons"):
            table.transfer(bad_photons, bad_widths)


def _changed_models() -> dict[str, PhotonModel]:
    """Change one input at a time, by the least amount that a table must notice."""
    model = _fluxonium_model()
    capacitive, purcell = model.sources
    vacuum = model.vacuum_rates_per_ns.copy()
    vacuum[0, 1] = 1e-9
    return {
        "energies": replace(
            model, energies_ghz=np.nextafter(model.energies_ghz, np.inf)
        ),
        "cavity frequency": replace(
            model, frequency_ghz=np.nextafter(model.frequency_ghz, 8)
        ),
        "coupling": replace(model, coupling_ghz=-model.coupling_ghz),
        "temperature": replace(
            model, temperature_k=np.nextafter(model.temperature_k, 1)
        ),
        "vacuum rates": replace(model, vacuum_rates_per_ns=vacuum),
        "flux": replace(model, single_flux_phi0=np.nextafter(0.5, 1)),
        "joint grid": replace(model, single_flux_phi0=None),
        "bath operator": replace(
            model,
            sources=(
                replace(capacitive, matrix_elements=2 * capacitive.matrix_elements),
                purcell,
            ),
        ),
        "loss value": replace(
            model,
            sources=(replace(capacitive, channel=CapacitiveLoss(1.1, 2e5)), purcell),
        ),
        "loss type": replace(
            model,
            sources=(replace(capacitive, channel=InductiveLoss(1.1, 1e5)), purcell),
        ),
        "missing loss": replace(model, sources=(purcell,)),
    }


def test_content_key_identifies_every_physical_input() -> None:
    key = _fluxonium_model().content_key
    assert _fluxonium_model().content_key == key
    changed = {name: model.content_key for name, model in _changed_models().items()}
    assert len({key, *changed.values()}) == len(changed) + 1


def test_reopened_table_reuses_saved_rows_and_extends_them_exactly(
    sidebands: list[int], writes: list[bytes]
) -> None:
    fresh = {
        peak: PhotonTable(_fluxonium_model())
        .transfer(_rising_field(peak), _WIDTHS)
        .tobytes()
        for peak in (1.7, 14.0, 57.0)
    }

    def rebuilt(table: PhotonTable, peak: float) -> bool:
        sidebands.clear()
        assert table.transfer(_rising_field(peak), _WIDTHS).tobytes() == fresh[peak]
        return bool(sidebands)

    first = PhotonTable(_fluxonium_model(), disk=_disk())
    first.save()
    assert rebuilt(first, 14.0)
    first.save()
    first.save()
    assert not rebuilt(first, 1.7)
    first.save()
    assert len(writes) == 1

    reopened = PhotonTable(_fluxonium_model(), disk=_disk())
    assert not rebuilt(reopened, 1.7)
    assert not rebuilt(reopened, 14.0)
    reopened.save()
    assert len(writes) == 1
    assert rebuilt(reopened, 57.0)
    reopened.save()
    assert len(writes) == 2
    # The longer table replaced the shorter one under the same key.
    assert len(set(writes)) == 1
    assert not rebuilt(PhotonTable(_fluxonium_model(), disk=_disk()), 57.0)
    assert rebuilt(PhotonTable(_fluxonium_model()), 1.7)


def test_saved_rows_belong_to_one_model_and_blas_setting(
    sidebands: list[int], writes: list[bytes]
) -> None:
    def rebuilt(model: PhotonModel) -> bool:
        sidebands.clear()
        table = PhotonTable(model, disk=_disk())
        table.transfer(_rising_field(1.7), _WIDTHS)
        table.save()
        return bool(sidebands)

    with threadpool_limits(limits=1, user_api="blas"):
        assert rebuilt(_fluxonium_model())
        assert rebuilt(_changed_models()["loss value"])
        assert not rebuilt(_fluxonium_model())
        stale = PhotonTable(_fluxonium_model(0.3), disk=_disk())
        stale.transfer(_rising_field(1.7), _WIDTHS)
    with threadpool_limits(limits=2, user_api="blas"):
        # These rows may straddle the change, so they stay in memory.
        stale.save()
        assert len(writes) == 2
        assert rebuilt(_fluxonium_model())
    assert len(set(writes)) == len(writes) == 3


@pytest.mark.parametrize("damage", ["format", "drive", "crossing", "length"])
def test_invalid_saved_rows_are_rebuilt_and_replaced(
    sidebands: list[int], writes: list[bytes], damage: str
) -> None:
    model = _fluxonium_model()
    table = PhotonTable(model, disk=_disk())
    expected = table.transfer(_rising_field(57.0), _WIDTHS)
    table.save()
    (key,) = writes
    payload = _disk().get(key)
    assert payload is not None
    with np.load(BytesIO(payload), allow_pickle=False) as arrays:
        record = dict(arrays)
    if damage == "drive":
        record["modes"][:, 1] = record["modes"][:, 0]
    elif damage == "crossing":
        # A crossing outside its interval would be applied to the wrong reads.
        assert len(record["node"]) > 1
        record["node"][:] = len(record["grid"])
    elif damage == "length":
        record["grid"] = record["grid"][:-1]
    corrupt = BytesIO()
    np.savez(corrupt, **record)
    _disk().put(key, b"not a table" if damage == "format" else corrupt.getvalue())

    for reads_disk in (False, True):
        reopened = PhotonTable(model, disk=_disk())
        sidebands.clear()
        transfer = reopened.transfer(_rising_field(57.0), _WIDTHS)
        assert bool(sidebands) is not reads_disk
        assert transfer.tobytes() == expected.tobytes()
        reopened.save()
    assert len(writes) == 3
