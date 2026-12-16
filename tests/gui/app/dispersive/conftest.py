"""Shared fixtures for dispersive-fit-gui tests."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.datafile import LabberData
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorFlux,
    PredictorSource,
    save_predictor_file,
)
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

from ._entry_fakes import CoupledFluxonium, Fluxonium


@pytest.fixture(autouse=True, name="_drain_qt_events")
def isolate_non_ui_qt_events() -> None:
    """Keep non-UI Dispersive tests independent of QApplication."""


@pytest.fixture
def onetone_hdf5(tmp_path):
    """A small 2D one-tone spectrum hdf5 (canonical x=flux, y=freq[Hz], z=signals.T).

    Returns (filepath, dev_values, freqs_GHz, signals[flux, freq]). Mirrors how
    FluxDepExp.save lays out the axes so ``load_data`` + ``format_rawdata`` recover
    GHz frequencies and the (flux, freq) signal grid.
    """
    dev_values = np.linspace(-5.0, 5.0, 16).astype(np.float64)
    freqs_ghz = np.linspace(5.0, 6.0, 40).astype(np.float64)
    rng = np.random.RandomState(0)
    signals = (
        rng.randn(len(dev_values), len(freqs_ghz))
        + 1j * rng.randn(len(dev_values), len(freqs_ghz))
    ).astype(np.complex128)

    filepath = str(tmp_path / "R1_flux_1")
    # Native labber_io: axes are inner-first [inner=x, outer=y]; z is (Ny, Nx).
    # The migrated loader sets dev=axes[0] (x), freq=axes[1] (y), signals=z.T,
    # so we store dev as the inner axis, freq as the outer axis, and z=signals.T
    # with shape (Nfreq, Ndev) — z.T then yields device-major (Ndev, Nfreq).
    LabberData(
        ("Signal", "a.u.", signals.T),
        [
            ("Flux device value", "a.u.", dev_values),
            ("Frequency", "Hz", freqs_ghz * 1000000000.0),
        ],
    ).save(filepath)
    return filepath + ".hdf5", dev_values, freqs_ghz, signals


@pytest.fixture
def analysis_entry(tmp_path):
    """An entry with synthetic fluxonium kinds and the qubit alias."""
    models = {
        "qubit/fluxonium/test_plain": Fluxonium,
        "qubit/fluxonium/test_coupled": CoupledFluxonium,
    }
    before = {kind: component_registry.get(kind) for kind in component_registry.kinds()}
    try:
        for kind, model in models.items():
            component_registry.register(kind, model)
        entry = ResultEntry.create(
            "synthetic",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
        entry.parameters().add_component(
            "Q2", kind="qubit/fluxonium/test_plain", EJ=4.0, EC=1.0, EL=0.5
        )
        entry.parameters().add_component(
            "Q1",
            kind="qubit/fluxonium/test_coupled",
            EJ=6.0,
            EC=1.5,
            EL=0.7,
            ext={"best_ro_freq": 5351.0},
            g=0.04,
        )
        entry.aliases().save(EntryAliases(aliases={"qubit": "Q2"}))
        yield entry
    finally:
        for kind in models:
            component_registry.unregister(kind)
            if kind in before:
                component_registry.register(kind, before[kind])


@pytest.fixture
def predictor_path(tmp_path):
    """Save a standalone predictor with a nonzero offset and signed period."""
    root = tmp_path / "predictors"
    root.mkdir()
    path = root / "fit.json"
    save_predictor_file(
        path,
        PredictorFile(
            model="fluxonium",
            params=FluxoniumParams(EJ=4.0, EC=1.0, EL=0.5),
            flux=PredictorFlux(0.625, {"bias": -2.0}, {"bias": "V"}),
            source=PredictorSource(run_id="source-run", created_at=None),
        ),
    )
    return path
