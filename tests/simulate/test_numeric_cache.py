"""Exercise persistent byte storage without running a simulation."""

import os
import sqlite3
import subprocess
import sys
import time
import warnings
from contextlib import closing
from pathlib import Path

import pytest
from zcu_tools.simulate import numeric_cache


@pytest.fixture(autouse=True)
def cache_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "root"
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(root))
    monkeypatch.delenv("ZCU_TOOLS_SIM_CACHE", raising=False)
    return root


def test_reopen_matches_only_exact_owner_version_and_key() -> None:
    first = numeric_cache.NumericCache("rates", version=1)
    assert first.get(b"k\x00") is None
    first.put(b"k\x00", b"\x00original")
    second = numeric_cache.NumericCache("rates", version=1)
    assert second.get(b"k\x00") == b"\x00original"
    assert second.get(b"k") is None
    assert numeric_cache.NumericCache("rates", version=2).get(b"k\x00") is None
    assert numeric_cache.NumericCache("other", version=1).get(b"k\x00") is None
    second.put(b"k\x00", b"updated")
    assert first.get(b"k\x00") == b"updated"


def test_disabled_layer_skips_reads_and_writes(
    monkeypatch: pytest.MonkeyPatch, cache_root: Path
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "off")
    disabled = numeric_cache.NumericCache("rates", version=1)
    disabled.put(b"key", b"discard")
    assert not cache_root.exists()

    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    enabled = numeric_cache.NumericCache("rates", version=1)
    enabled.put(b"key", b"keep")
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "off")
    reader = numeric_cache.NumericCache("rates", version=1)
    assert reader.get(b"key") is None
    reader.put(b"key", b"ignored")
    assert enabled.get(b"key") == b"keep"


@pytest.mark.parametrize(
    ("owner", "version", "setting", "reason"),
    [
        ("", 1, "off", "owner"),
        ("rates", 0, "on", "version"),
        ("rates", -1, "off", "version"),
        ("rates", True, "on", "version"),
        ("rates", 1, "false", "ZCU_TOOLS_SIM_CACHE"),
        ("rates", 1, "", "ZCU_TOOLS_SIM_CACHE"),
    ],
)
def test_invalid_namespace_or_configuration_fails_before_io(
    owner: str, version: int, setting: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", setting)
    with pytest.raises(ValueError, match=reason):
        numeric_cache.NumericCache(owner, version=version)


def test_disk_reads_renew_one_version_and_purge_all_idle_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cross the UTC day boundary after 29 days plus one second, not 30 full days.
    day_ns = 86_400_000_000_000
    now = day_ns - 1_000_000_000
    monkeypatch.setattr(time, "time_ns", lambda: now)
    cache = numeric_cache.NumericCache("rates", version=1)
    other = numeric_cache.NumericCache("rates", version=2)
    cache.put(b"A", b"hot")
    cache.put(b"B", b"cold")
    other.put(b"A", b"old-version")
    now += 29 * day_ns
    assert cache.get(b"A") == b"hot"
    now += 1_000_000_000
    assert cache.get(b"B") is None
    assert cache.get(b"A") == b"hot"
    # Rewinding distinguishes a global purge from hiding only the requested key.
    now -= day_ns
    assert other.get(b"A") is None
    assert cache.get(b"A") == b"hot"
    now += 30 * day_ns
    assert cache.get(b"A") == b"hot"


def test_a_damaged_payload_misses_until_rebuilt_without_invalidating_others(
    cache_root: Path,
) -> None:
    cache = numeric_cache.NumericCache("rates", version=1)
    payload = b"numeric-payload-with-a-silent-bit-flip"
    cache.put(b"A", payload)
    cache.put(b"B", b"intact")
    # Damage the published bytes from outside, leaving SQLite framing unchanged.
    path = cache_root / "simulation" / "numerics.sqlite3"
    path.write_bytes(path.read_bytes().replace(payload, payload[:-1] + b"q"))
    assert cache.get(b"A") is None
    assert cache.get(b"B") == b"intact"
    cache.put(b"A", b"rebuilt")
    assert cache.get(b"A") == b"rebuilt"


def test_oversized_write_preserves_previous_publication() -> None:
    cache = numeric_cache.NumericCache("rates", version=1)
    cache.put(b"A", b"keep")
    cache.put(b"A", bytes(16 * 1024**2 + 1))
    assert cache.get(b"A") == b"keep"


def test_purge_precedes_global_fifo_and_reads_do_not_reorder_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use a two-entry working set without writing a GiB to the test volume.
    monkeypatch.setattr(numeric_cache, "CAPACITY_BYTES", 6)
    day = 0
    monkeypatch.setattr(time, "time_ns", lambda: day * 86_400_000_000_000)
    first = numeric_cache.NumericCache("one", version=1)
    second = numeric_cache.NumericCache("two", version=2)
    first.put(b"old", b"1234")
    second.put(b"idle", b"56")
    day = 29
    assert first.get(b"old") == b"1234"
    day = 30
    second.put(b"new", b"78")
    assert second.get(b"idle") is None
    assert first.get(b"old") == b"1234"
    second.put(b"last", b"9")
    assert first.get(b"old") is None
    assert second.get(b"new") == b"78"
    assert second.get(b"last") == b"9"


def test_unavailable_database_is_not_replaced_and_failures_warn_once(
    cache_root: Path,
) -> None:
    path = cache_root / "simulation" / "numerics.sqlite3"
    path.parent.mkdir(mode=0o700, parents=True)
    path.write_bytes(b"not a SQLite database")
    cache = numeric_cache.NumericCache("rates", version=1)
    with warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("default", RuntimeWarning)
        for _ in range(3):
            assert cache.get(b"K") is None
            cache.put(b"K", b"rebuilt")
    assert len(reports) == 1
    assert issubclass(reports[0].category, RuntimeWarning)
    assert path.read_bytes() == b"not a SQLite database"


@pytest.mark.skipif(
    os.name != "posix", reason="Unix cache directory permission contract"
)
@pytest.mark.parametrize(
    "unsafe", ["writable-root", "shared-dir", "redirected-dir", "redirected-db"]
)
def test_public_or_redirected_storage_does_not_share_data(
    cache_root: Path, unsafe: str
) -> None:
    cache = numeric_cache.NumericCache("rates", version=1)
    cache.put(b"A", b"local")
    directory = cache_root / "simulation"
    location = (
        directory if unsafe == "redirected-dir" else directory / "numerics.sqlite3"
    )
    target = cache_root / "other"
    if unsafe == "writable-root":
        cache_root.chmod(0o777)
    elif unsafe == "shared-dir":
        directory.chmod(0o755)
    else:
        location.rename(target)
        location.symlink_to(target)

    with pytest.warns(RuntimeWarning, match="Numeric cache unavailable"):
        assert cache.get(b"A") is None
        cache.put(b"A", b"untrusted")
    if unsafe == "writable-root":
        cache_root.chmod(0o700)
    elif unsafe == "shared-dir":
        directory.chmod(0o700)
    else:
        location.unlink()
        target.rename(location)
    assert cache.get(b"A") == b"local"


@pytest.mark.parametrize("setting", ["on", "off"])
def test_mutable_buffers_are_rejected_even_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", setting)
    cache = numeric_cache.NumericCache("rates", version=1)
    mutable = bytearray(b"value")
    pytest.raises(TypeError, cache.get, mutable).match("key")
    pytest.raises(TypeError, cache.put, mutable, b"data").match("key")
    pytest.raises(TypeError, cache.put, b"A", mutable).match("payload")


@pytest.mark.requires_subprocess
def test_another_process_can_renew_but_a_busy_writer_preserves_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    cache_root: Path,
) -> None:
    day = 0
    monkeypatch.setattr(time, "time_ns", lambda: day * 86_400_000_000_000)
    cache = numeric_cache.NumericCache("rates", version=1)
    cache.put(b"A", b"old")
    cache.put(b"B", b"old")
    child = """
import sys
import time
from zcu_tools.simulate.numeric_cache import NumericCache
time.time_ns = lambda: 29 * 86_400_000_000_000
cache = NumericCache("rates", version=1)
assert cache.get(sys.argv[1].encode()) == b"old"
cache.put(b"C", b"published")
"""
    # Lock the public storage file from a different PID, without assuming a schema.
    path = cache_root / "simulation" / "numerics.sqlite3"
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        blocked = subprocess.run(
            [sys.executable, "-c", child, "A"],
            capture_output=True,
            check=True,
            timeout=15,
        )
    assert b"RuntimeWarning" in blocked.stderr
    assert cache.get(b"C") is None
    subprocess.run([sys.executable, "-c", child, "B"], check=True, timeout=15)
    day = 30
    assert cache.get(b"A") is None
    assert cache.get(b"B") == b"old"
    assert cache.get(b"C") == b"published"
