"""Exercise warmup in a fresh interpreter with only small synthetic targets."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_subprocess


_KERNELS = """
from typing import NamedTuple

import numpy as np
from numba import types
from zcu_tools.simulate.compilation import warmup_njit

class Context(NamedTuple):
    samples: np.ndarray
    gain: float

ContextType = types.NamedTuple([types.float64[::1], types.float64], Context)

@warmup_njit("float64(float64)", nogil=True)
def double(value):
    return value * 2

@warmup_njit("(ContextType,)", nogil=True)
def scaled_sum(context):
    return context.samples.sum() * context.gain
"""

_WARM = """
import logging
from numba.core import event
from zcu_tools.simulate.compilation import compile_warmup_targets
import kernels

logging.basicConfig(level=logging.WARNING)
with event.install_recorder("numba:compile") as warming:
    assert compile_warmup_targets() == ()
compiled = {entry.data["dispatcher"].py_func.__name__
            for _, entry in warming.buffer if entry.is_start}
assert compiled >= {"double", "scaled_sum"}, compiled
assert kernels.double(3) == 6  # Cold undeclared signature, for a later disk hit.
"""

_LOAD = """
import logging
import numpy as np
from numba.core import event

logging.basicConfig(level=logging.WARNING)
with event.install_recorder("numba:compile") as loading:
    import kernels
    assert kernels.double(2.5) == 5.0
    assert kernels.scaled_sum(kernels.Context(np.array([1., 3.]), 2.5)) == 10.0
    assert kernels.double(3) == 6
assert not loading.buffer, [entry.data for _, entry in loading.buffer if entry.is_start]
"""


def _launch(tmp_path: Path, code: str) -> subprocess.CompletedProcess[str]:
    library = Path(__file__).resolve().parents[2] / "lib"
    process = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(library),
            "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
        },
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return process


def test_fresh_process_reuses_declared_and_undeclared_signatures(tmp_path: Path):
    (tmp_path / "kernels.py").write_text(_KERNELS, encoding="utf-8")
    warm = _launch(tmp_path, _WARM)
    assert "kernels.double" in warm.stderr and "int64" in warm.stderr
    loaded = _launch(tmp_path, _LOAD)
    assert "WARNING" not in loaded.stderr, loaded.stderr


def test_warmup_reports_a_failed_signature_and_continues(tmp_path: Path):
    (tmp_path / "kernels.py").write_text(
        """
from zcu_tools.simulate.compilation import warmup_njit

@warmup_njit("int64(float64)", "int64(int64[::1])")
def count(values):
    return len(values)

@warmup_njit("float64(float64)")
def double(value):
    return value * 2
""",
        encoding="utf-8",
    )
    _launch(
        tmp_path,
        """
import numpy as np
from numba.core import event
from zcu_tools.simulate.compilation import compile_warmup_targets
import kernels

(failure,) = compile_warmup_targets()
assert "kernels.count" in failure and "len(float64)" in failure, failure
with event.install_recorder("numba:compile") as calling:
    assert kernels.count(np.arange(3, dtype=np.int64)) == 3
    assert kernels.double(2.5) == 5.0
assert not calling.buffer
""",
    )
