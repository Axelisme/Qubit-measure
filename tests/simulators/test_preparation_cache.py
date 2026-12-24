"""Public residency and accounting contract for noiseless preparations."""

import numpy as np
import pytest
from zcu_tools.simulators.preparation_cache import PreparationCache

from tests.simulate._photon import two_level_model


def test_keeps_latest_oversized_preparation_until_next_insert():
    cache: PreparationCache[bytes] = PreparationCache(max_bytes=4096)
    cache.put(b"previous", b"short")
    oversized = b"x" * (cache.max_bytes + 1)
    cache.put(b"large", oversized)

    assert cache.get(b"previous") is None
    assert cache.get(b"large") is oversized
    assert cache.resident_bytes > cache.max_bytes

    cache.put(b"next", b"small")

    assert cache.get(b"large") is None
    assert cache.get(b"next") == b"small"
    assert 0 < cache.resident_bytes <= cache.max_bytes


def test_resident_bytes_include_frozenset_elements():
    cache: PreparationCache[frozenset[bytes]] = PreparationCache()
    payload = bytes(16_384)
    cache.put(b"facts", frozenset({payload}))

    assert cache.resident_bytes >= len(payload)


def test_put_evicts_the_least_recently_used_entry():
    cache: PreparationCache[bytes] = PreparationCache()
    first, second, third = bytes(4096), bytes(4096), bytes(4096)
    cache.put(b"first", first)
    cache.put(b"second", second)
    cache.max_bytes = cache.resident_bytes
    assert cache.get(b"first") is first

    cache.put(b"third", third)

    assert cache.get(b"second") is None
    assert cache.get(b"first") is first
    assert cache.get(b"third") is third
    assert cache.resident_bytes <= cache.max_bytes


def test_lowering_the_budget_evicts_older_preparations_at_once():
    cache: PreparationCache[bytes] = PreparationCache()
    cache.put(b"first", bytes(4096))
    cache.put(b"second", bytes(4096))

    cache.max_bytes = cache.resident_bytes - 1
    assert 0 < cache.resident_bytes <= cache.max_bytes
    cache.max_bytes = 0
    assert cache.resident_bytes == 0
    cache.max_bytes = 4096
    assert cache.resident_bytes == 0


def test_zero_budget_disables_residency():
    cache: PreparationCache[bytes] = PreparationCache()
    cache.put(b"first", b"retained")
    cache.max_bytes = 0

    assert cache.get(b"first") is None
    cache.put(b"second", b"not retained")

    assert cache.resident_bytes == 0
    assert cache.get(b"second") is None


@pytest.mark.sim
def test_photon_tables_fill_only_the_space_left_by_preparations():
    cache: PreparationCache[bytes] = PreparationCache()
    table = cache.photon_tables.table(two_level_model())
    table.transfer(np.full((1, 2), 100.0), np.ones(1))
    preparation = bytes(4096)
    cache.put(b"first", preparation)
    photon_bytes = cache.photon_tables.resident_bytes
    assert photon_bytes >= table.nbytes

    cache.max_bytes = cache.resident_bytes + photon_bytes
    assert cache.photon_tables.resident_bytes == photon_bytes
    cache.max_bytes -= 1
    assert cache.photon_tables.resident_bytes == 0
    assert cache.get(b"first") is preparation


@pytest.mark.sim
@pytest.mark.parametrize("ending", ["put", "clear", "rebalance"])
def test_every_preparation_ending_counts_photon_table_growth(ending: str):
    cache: PreparationCache[bytes] = PreparationCache()
    table = cache.photon_tables.table(two_level_model())
    table.transfer(np.full((1, 2), 100.0), np.ones(1))
    if ending == "put":
        cache.put(b"first", b"record")
    elif ending == "clear":
        cache.clear()
    else:
        cache.rebalance()

    assert cache.photon_tables.resident_bytes >= table.nbytes
    assert cache.photon_tables.table(two_level_model()) is table


def test_trace_identifies_disabled_and_evicted_preparations_by_key():
    from zcu_tools.simulate.rebuild import RebuildTrace, current_trace

    cache: PreparationCache[bytes] = PreparationCache(max_bytes=1)
    trace = RebuildTrace()
    token = current_trace.set(trace)
    try:
        cache.put(b"first", b"a")
        cache.put(b"second", b"b")
        assert cache.get(b"first") is None
        cache.max_bytes = 0
        cache.put(b"third", b"c")
        assert cache.get(b"third") is None
    finally:
        current_trace.reset(token)
    reasons = {
        (e.get("key"), e["status"])
        for e in trace.events
        if e["product"] == "preparation_retention"
    }
    assert (b"first".hex(), "evicted") in reasons
    assert (b"third".hex(), "disabled") in reasons
