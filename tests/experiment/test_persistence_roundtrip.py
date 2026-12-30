"""Explicit single-file Labber export contracts (ADR-0063).

Native load contracts live in test_native_persistence and Notebook load tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult, DataMeta, RunSpec
from zcu_tools.experiment.native_persistence import save_labber
from zcu_tools.experiment.records import RunRecord


class _TinyCfg(ConfigBase):
    """Minimal cfg the spec references as ``cfg_type`` (round-trips via comment)."""

    name: str = "roundtrip"
    reps: int = 100


@dataclass(frozen=True)
class _Result2D(BaseResult):
    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    lengths: Annotated[NDArray[np.float64], DataMeta("Pulse length", unit="us")]
    signals: Annotated[
        NDArray[np.complex128], DataMeta("signal", dims=("Pulse length", "Frequency"))
    ]


@dataclass(frozen=True)
class _Result1D(BaseResult):
    freqs: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    signals: Annotated[NDArray[np.complex128], DataMeta("signal", dims=("Frequency",))]


def test_save_applies_scale_on_disk(tmp_path: Path) -> None:
    """Labber exports carry the declared SI axis scales (Hz / s)."""
    from zcu_tools.datafile import load_labber_data

    freqs = np.array([4000.0, 4500.0, 5000.0])  # MHz
    lengths = np.array([1.0, 2.0])  # us
    signals = np.ones((2, 3), dtype=np.complex128)
    cfg = _TinyCfg()
    result = _Result2D(freqs, lengths, signals)

    spec = RunSpec(tag="test/roundtrip2d", result_type=_Result2D, cfg_type=_TinyCfg)
    save_labber(RunRecord(cfg=cfg, result=result), tmp_path / "scaled", spec=spec)
    ld = load_labber_data(str(tmp_path / "scaled.hdf5"))

    # on disk the inner axis is in Hz (MHz * 1e6), outer in s (us * 1e-6)
    np.testing.assert_allclose(ld.axes[0].values, freqs * 1e6, rtol=0, atol=1e-3)
    np.testing.assert_allclose(ld.axes[1].values, lengths * 1e-6, rtol=0, atol=1e-15)


def test_experiment_save_rejects_existing_exact_path(tmp_path: Path) -> None:
    freqs = np.array([4000.0, 5000.0])
    signals = np.ones(2, dtype=np.complex128)
    source = RunRecord(cfg=_TinyCfg(reps=3), result=_Result1D(freqs, signals))
    spec = RunSpec(tag="test/roundtrip1d", result_type=_Result1D, cfg_type=_TinyCfg)
    base = tmp_path / "scan1d"

    save_labber(source, base, spec=spec)
    with pytest.raises(FileExistsError):
        save_labber(source, base, spec=spec)

    assert (tmp_path / "scan1d.hdf5").exists()
    assert not (tmp_path / "scan1d_1.hdf5").exists()


@pytest.mark.parametrize("tag", [None, "custom/t1"])
def test_save_preserves_comment_and_tag(tmp_path: Path, tag: str | None) -> None:
    from zcu_tools.datafile import load_labber_data

    result = _Result1D(
        np.array([4000.0, 5000.0]),
        np.ones(2, dtype=np.complex128),
    )
    path = tmp_path / "metadata.hdf5"
    save_labber(
        RunRecord(cfg=_TinyCfg(reps=17), result=result),
        path,
        comment="T1 observation",
        tag=tag,
        spec=RunSpec(tag="test/roundtrip1d", result_type=_Result1D, cfg_type=_TinyCfg),
    )
    data = load_labber_data(str(path))
    decoded = json.loads(data.comment)
    cfg, comment, timestamp = decoded["cfg"], decoded["comment"], decoded["timestamp"]

    assert cfg is not None
    assert cfg["reps"] == 17
    assert comment == "T1 observation"
    assert timestamp is not None
    assert data.tags == [tag or "test/roundtrip1d"]


def test_save_fast_fails_on_shape_mismatch(tmp_path: Path) -> None:
    """Reject a transposed signal rather than changing the sweep order."""
    freqs = np.linspace(4000.0, 5000.0, 3)  # Nfreq = 3 (inner)
    lengths = np.linspace(0.1, 2.0, 4)  # Nlength = 4 (outer)
    # WRONG orientation: (Nfreq, Nlength) instead of (Nlength, Nfreq)
    bad_signals = np.ones((3, 4), dtype=np.complex128)

    result = _Result2D(freqs=freqs, lengths=lengths, signals=bad_signals)
    spec = RunSpec(tag="test/roundtrip2d", result_type=_Result2D, cfg_type=_TinyCfg)

    with pytest.raises(ValueError, match="dimension .*length"):
        save_labber(
            RunRecord(cfg=_TinyCfg(), result=result),
            tmp_path / "bad",
            spec=spec,
        )


def test_save_fast_fails_without_record_cfg(tmp_path: Path) -> None:
    """A data-only record cannot be saved without comment configuration."""
    result = _Result1D(
        freqs=np.array([4000.0, 5000.0]),
        signals=np.ones(2, dtype=np.complex128),
    )
    spec = RunSpec(tag="test/roundtrip1d", result_type=_Result1D, cfg_type=_TinyCfg)
    with pytest.raises(ValueError, match=r"RunRecord\.cfg is None"):
        save_labber(
            RunRecord[_TinyCfg, _Result1D](cfg=None, result=result),
            tmp_path / "nocfg",
            spec=spec,
        )
