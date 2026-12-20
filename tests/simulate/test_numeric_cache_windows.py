"""Check Windows permissions at the public disk-cache boundary."""

import subprocess
import sys
from pathlib import Path

import pytest
from zcu_tools.simulate.numeric_cache import NumericCache

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows DACLs")


@pytest.mark.requires_subprocess
def test_another_process_reads_a_private_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    cache = NumericCache("rates", version=1)
    cache.put(b"key", b"original")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from zcu_tools.simulate.numeric_cache import NumericCache; "
            "print(NumericCache('rates', version=1).get(b'key'))",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.stdout.strip() == "b'original'"


@pytest.mark.requires_subprocess
@pytest.mark.parametrize("target", ["simulation", "numerics.sqlite3"])
def test_existing_cache_with_broad_read_access_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    root = tmp_path / "cache"
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(root))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    cache = NumericCache("rates", version=1)
    cache.put(b"key", b"original")
    assert NumericCache("rates", version=1).get(b"key") == b"original"

    directory = root / "simulation"
    path = directory if target == "simulation" else directory / target
    # The numeric SID identifies Authenticated Users on all display languages.
    subprocess.run(
        ["icacls", str(path), "/grant", "*S-1-5-11:RX"], check=True, timeout=10
    )
    with pytest.warns(RuntimeWarning, match="Numeric cache unavailable"):
        assert cache.get(b"key") is None
        cache.put(b"key", b"ignored")
    subprocess.run(
        ["icacls", str(path), "/remove:g", "*S-1-5-11"], check=True, timeout=10
    )
    assert cache.get(b"key") == b"original"
