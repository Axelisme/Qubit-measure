"""Observe ADC machine-code reuse across independent raw shot processes."""

import os
import subprocess
import sys
from ast import literal_eval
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
print("MATERIALIZE", flush=True)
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
    # Each child exits after one finite raw batch. Allow cold JIT to share CPU
    # with parallel tests; the timeout guards hangs, not compilation speed.
    process = subprocess.run(
        [sys.executable, "-c", _MATERIALIZE],
        cwd=cache,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return process.stdout


def _adc_cache_data(output: str, prefix: str) -> set[Path]:
    paths = (
        Path(literal_eval(line.removeprefix(prefix)))
        for line in output.splitlines()
        if line.startswith(prefix)
    )
    # Numba's configured locator names folders <source-directory>_<hash>.
    # Inspect only the public ADC package, not individual dispatchers.
    return {path for path in paths if path.parent.name.startswith("adc_")}


def test_fresh_process_loads_raw_shot_machine_code(tmp_path: Path) -> None:
    """A second launch uses the cold launch's machine code and preserves seeded IQ."""
    cold = _materialize_in_fresh_process(tmp_path).split("MATERIALIZE\n", 1)[1]
    warm = _materialize_in_fresh_process(tmp_path).split("MATERIALIZE\n", 1)[1]
    saved = _adc_cache_data(cold, "[cache] data saved to ")
    assert saved, cold
    loaded = _adc_cache_data(warm, "[cache] data loaded from ")
    # A loaded caller can contain code that was cached separately during its
    # cold compilation. Only the load must have a matching cold artifact.
    assert loaded and loaded <= saved, warm
    assert not _adc_cache_data(warm, "[cache] data saved to "), warm
    assert next(
        line for line in warm.splitlines() if line.startswith("RAW_IQ=")
    ) == next(line for line in cold.splitlines() if line.startswith("RAW_IQ="))
