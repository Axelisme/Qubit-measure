"""Observe no-follow scanning through a real temporary LabData tree."""

import os
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync.local import scan_local


def test_scan_only_physical_entries_in_scope(tmp_path: Path) -> None:
    scope = tmp_path / "operator"
    scope.mkdir()
    (tmp_path / "outside").touch()
    for name in (".DATA-SYNC", "writer.LOCK"):
        (scope / name).mkdir()
        (scope / name / "hidden").touch()
    (scope / "file.LoCk").touch()
    (scope / "loop").symlink_to(scope, target_is_directory=True)
    data = scope / "run" / "file.h5"
    data.parent.mkdir()
    data.write_bytes(b"sample")
    os.utime(data, ns=(0, 1_721_123_456_789_090_000))

    scan = scan_local(tmp_path, "operator")

    assert scan.items.keys() == {"operator/run", "operator/run/file.h5"}
    assert scan.items["operator/run"].is_dir
    item = scan.items["operator/run/file.h5"]
    assert not item.is_dir
    assert item.inode == (data.stat().st_dev, data.stat().st_ino)
    assert item.size == 6
    assert item.mtime_ms == 1_721_123_456_789
    assert scan.ignored == {"operator/loop"}
    with pytest.raises(ValueError, match="link"):
        scan_local(tmp_path, "operator/loop/run")
