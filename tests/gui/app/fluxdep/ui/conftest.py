"""Headless Qt fixtures for fluxdep-gui UI tests."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.twotone.detect import MergeParams, TwoToneDetectorParams
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    save_fluxdep_session,
)


@pytest.fixture(autouse=True, name="_drain_qt_events")
def fixture_drain_qt_events(qapp):
    """Drain pending Qt events before and after every test (xdist segfault prevention).

    See tests/gui/conftest.py for the full rationale.
    """
    qapp.processEvents()
    qapp.processEvents()
    yield
    qapp.processEvents()
    qapp.processEvents()


@pytest.fixture
def evidence(tmp_path: Path) -> Path:
    """Write screenshots to the caller's evidence directory or the test temp dir."""
    return Path(os.environ.get("FLUXDEP_SESSION_EVIDENCE", str(tmp_path)))


@pytest.fixture
def aligned_twotone() -> FluxdepSpectrum:
    """Return a fresh aligned two-tone scan with one selected and one excluded point."""
    dev = np.linspace(0.0, 3.0, 7)
    freq = np.linspace(4.0, 4.8, 41)
    ii, jj = np.meshgrid(dev, freq, indexing="ij")
    signals = np.exp(-(((jj - 4.2 - ii * 0.1) / 0.045) ** 2)) * (1.0 + 1j)
    picker = np.ones(signals.shape, dtype=np.bool_)
    picker[0, :2] = False
    region = np.ones(signals.shape, dtype=np.bool_)
    region[4, 30:36] = False
    return FluxdepSpectrum(
        spec_type="TwoTone",
        device="coil",
        unit="mA",
        dev_values=dev,
        freqs_ghz=freq,
        signals=signals,
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(
            dev_values=np.array([1.0, 2.0]), freqs=np.array([4.2, 4.66])
        ),
        twotone=FluxdepTwoTonePick(
            params=TwoToneDetectorParams(merge=MergeParams(min_spacing_mhz=27.0)),
            mask=picker,
        ),
        region_mask=region,
    )


@pytest.fixture
def notebook_work(tmp_path: Path, aligned_twotone: FluxdepSpectrum) -> Path:
    """Save the aligned two-tone scan and a single-row scan in a temporary session."""
    freq = aligned_twotone.freqs_ghz
    limited = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="mA",
        dev_values=np.array([1.0]),
        freqs_ghz=freq,
        signals=np.full((1, freq.size), np.nan, dtype=np.complex128),
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(dev_values=np.array([]), freqs=np.array([])),
    )
    path = tmp_path / "Notebook.h5"
    save_fluxdep_session(
        str(path),
        FluxdepSession(
            spectrums={
                "/offline/a/R38/data.h5": aligned_twotone,
                "/offline/b/R38/data.h5": limited,
            },
        ),
    )
    return path
