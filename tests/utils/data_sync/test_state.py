"""Exercise durable state through the public PATH-scoped store."""

from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync.state import StateChanges, StateEntry, StateStore


def test_nested_paths_share_one_baseline_without_cross_scope_writes(
    tmp_path: Path,
) -> None:
    cache, labdata = tmp_path / "cache", tmp_path / "data"
    labdata.mkdir()

    def row(path: str, cloud_id: str) -> StateEntry:
        return StateEntry(path, False, (42, 2**63 + 1), cloud_id, 12, 3000, None)

    child = row("op/runs/run.h5", "child")
    sibling = row("op/runs-old/other.h5", "sibling")
    adjusted = replace(child, mtime_ms=4000)
    store = StateStore(cache, labdata, "drive-root")
    assert store.read("op/runs") == {}
    assert not cache.exists()  # Reading an uninitialized baseline is safe in dry runs.
    store.update(None, StateChanges((child, sibling)))

    reopened = StateStore(cache, labdata, "drive-root")
    assert reopened.read("op/runs") == {child.path: child}
    assert reopened.read("op/runs-old") == {sibling.path: sibling}
    assert StateStore(cache, labdata, "other-drive-root").read(None) == {}
    assert StateStore(cache, tmp_path, "drive-root").read(None) == {}

    with pytest.raises(ValueError, match="scope"):
        reopened.update("op/runs", StateChanges((adjusted,), (sibling.path,)))
    assert reopened.read("op") == {child.path: child, sibling.path: sibling}

    reopened.update("op/runs", StateChanges((adjusted,)))
    assert store.read("op") == {child.path: adjusted, sibling.path: sibling}
    reopened.update("op/runs", StateChanges(remove=(child.path,)))
    assert store.read(None) == {sibling.path: sibling}
