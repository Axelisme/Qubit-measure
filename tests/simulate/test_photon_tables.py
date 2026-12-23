"""Sharing, byte limits and publication of one environment's photon tables."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulate.photon_tables import PhotonTableCache
from zcu_tools.simulate.photon_transitions import PhotonTable

from tests.simulate._photon import two_level_model
from tests.simulate._photon import writes as writes

_AMPLE = 1024**3
_WIDTHS = np.array([100.0])


def _light(table: PhotonTable, photons: float) -> bytes:
    return table.transfer(np.full((1, 2), photons), _WIDTHS).tobytes()


def test_only_equal_models_share_a_table() -> None:
    cache = PhotonTableCache(max_bytes=_AMPLE)
    table = cache.table(two_level_model())
    cache.resize(_AMPLE)

    assert cache.table(two_level_model()) is table
    assert cache.table(two_level_model(0.03)) is not table
    assert cache.table(replace(two_level_model(), single_flux_phi0=0.5)) is not table


def test_resident_bytes_follow_growth_and_eviction() -> None:
    cache = PhotonTableCache(max_bytes=_AMPLE)
    assert cache.resident_bytes == 0
    tables = [cache.table(two_level_model(t)) for t in (0.01, 0.02)]
    cache.resize(_AMPLE)
    empty = cache.resident_bytes
    assert empty >= sum(table.nbytes for table in tables) > 0

    grown = cache.table(two_level_model(0.01))
    _light(grown, 400.0)
    cache.resize(_AMPLE)
    assert cache.resident_bytes >= sum(table.nbytes for table in tables) > empty

    cache.resize(0)
    assert cache.resident_bytes == 0


def test_resize_evicts_the_least_recently_used_table() -> None:
    cache = PhotonTableCache(max_bytes=_AMPLE)
    first, second, third = (cache.table(two_level_model(t)) for t in (0.01, 0.02, 0.03))
    cache.resize(_AMPLE)
    limit = cache.resident_bytes - 1
    assert cache.table(two_level_model(0.01)) is first
    cache.resize(limit)

    assert cache.resident_bytes <= limit
    assert cache.table(two_level_model(0.01)) is first
    assert cache.table(two_level_model(0.03)) is third
    assert cache.table(two_level_model(0.02)) is not second


def test_one_preparation_keeps_its_table_without_any_budget() -> None:
    cache = PhotonTableCache(max_bytes=0)
    held = cache.table(two_level_model())
    expected = _light(held, 4.0)
    assert cache.table(two_level_model()) is held

    cache.resize(0)
    assert cache.resident_bytes == 0
    assert _light(held, 4.0) == expected
    assert cache.table(two_level_model()) is not held


@pytest.mark.parametrize("invalid", [-1, 1.5, True])
def test_invalid_limits_are_rejected_without_changing_the_cache(invalid) -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        PhotonTableCache(max_bytes=invalid)
    cache = PhotonTableCache(max_bytes=_AMPLE)
    table = cache.table(two_level_model())
    with pytest.raises(ValueError, match="max_bytes"):
        cache.resize(invalid)
    assert cache.table(two_level_model()) is table


def test_each_preparation_decides_whether_its_tables_use_the_disk(
    writes: list[bytes],
) -> None:
    disk = NumericCache("test.photon-tables", version=1)
    cache = PhotonTableCache(max_bytes=_AMPLE)
    for photons, store, published in ((4.0, disk, 1), (57.0, None, 1), (4.0, disk, 2)):
        _light(cache.table(two_level_model(), disk=store), photons)
        cache.save()
        cache.resize(_AMPLE)
        assert len(writes) == published


def test_save_publishes_each_grown_table_once(writes: list[bytes]) -> None:
    disk = NumericCache("test.photon-tables", version=1)
    cache = PhotonTableCache(max_bytes=_AMPLE)
    for temperature, photons in ((0.01, 4.0), (0.02, 4.0), (0.03, 0.0)):
        _light(cache.table(two_level_model(temperature), disk=disk), photons)
    _light(cache.table(two_level_model(0.04)), 4.0)
    cache.save()
    cache.save()
    assert len(writes) == len(set(writes)) == 2

    cache.resize(_AMPLE)
    _light(cache.table(two_level_model(0.01), disk=disk), 2.0)
    cache.save()
    assert len(writes) == 2
