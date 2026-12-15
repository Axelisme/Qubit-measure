"""Observe ADC machine-code reuse across independent raw shot processes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_subprocess

_MATERIALIZE = """
import numpy as np
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity

model = adc.ReadoutModel(
    "raw-cache",
    ("g", "e"),
    np.array([[6.0, 6.1], [6.04, 6.1]]),
    6.0,
    np.array([0.04, 0.02]),
    np.array([0.045, 0.03]),
    np.array([[0.0, 0.2], [0.0, 0.0]]),
    receiver=adc.Receiver(gain=100, noise_covariance=np.eye(2)),
)
pulse = adc.ReadoutPulse(0, 24, 0.8 + 0.2j, 6.007)
grid = adc.SampleGrid(np.array([1.0, 3.0, 9.0, 15.0, 20.0, 28.0]), 6.003)
batch = adc.ReadoutBatch(model, ((adc.ReadoutEvent((pulse,), (grid,)),),), np.array([0]))
# Keep exercising the general ADC raw dispatcher, not the flat chain fast path.
readout = adc.ProjectionReadout.unprojected(np.array([0.0, 1.0]))
prepared = adc.PreparedRawShots(readout, {0: batch}, reps=8)
raw = prepared.bind(SamplingIdentity(52)).materialize(8, 0)
print(f"RAW_IQ={raw[0].tolist()}")
"""


def _materialize_in_fresh_process(cache: Path) -> str:
    library = Path(__file__).resolve().parents[3] / "lib"
    environment = {
        **os.environ,
        "PYTHONPATH": str(library),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "NUMBA_DEBUG_CACHE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    }
    # Each child only materializes one small batch; timeout guards a hang.
    process = subprocess.run(
        [sys.executable, "-c", _MATERIALIZE],
        cwd=cache,
        env=environment,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return process.stdout


def test_fresh_process_loads_raw_shot_machine_code(tmp_path: Path) -> None:
    """A second launch uses the cold launch's machine code and preserves seeded IQ."""
    cold = _materialize_in_fresh_process(tmp_path)
    warm = _materialize_in_fresh_process(tmp_path)
    dispatcher = "_integrated_paths._segment_sums-"
    assert any(
        "[cache] data loaded" in line and dispatcher in line
        for line in warm.splitlines()
    ), warm
    assert "[cache] data saved" not in warm, warm
    assert any(
        "[cache] data saved" in line and dispatcher in line
        for line in cold.splitlines()
    ), cold
    assert next(
        line for line in warm.splitlines() if line.startswith("RAW_IQ=")
    ) == next(line for line in cold.splitlines() if line.startswith("RAW_IQ="))
