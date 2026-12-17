"""Public residency and accounting contract for noiseless preparations."""

import pytest
from zcu_tools.simulators.preparation_cache import PreparationCache

pytestmark = pytest.mark.sim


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


def test_zero_budget_disables_residency():
    cache: PreparationCache[bytes] = PreparationCache()
    cache.put(b"first", b"retained")
    cache.max_bytes = 0

    assert cache.get(b"first") is None
    cache.put(b"second", b"not retained")

    assert cache.resident_bytes == 0
    assert cache.get(b"second") is None
