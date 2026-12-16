"""Tests for dispersive LoadService — onetone hdf5 → OnetoneEntry (GHz)."""

from __future__ import annotations

import numpy as np
import pytest
from zcu_tools.datafile import LabberData
from zcu_tools.gui.app.dispersive.services.load import LoadService
from zcu_tools.gui.app.dispersive.state import DispersiveState, FluxoniumInputs
from zcu_tools.resources.predictor_file import PredictorFlux


def _inputs() -> FluxoniumInputs:
    return FluxoniumInputs(
        params=(4.0, 1.0, 0.5),
        flux=PredictorFlux(0.25, {"bias": 2.0}, {"bias": "native"}),
    )


def test_load_onetone_requires_fit_inputs(onetone_hdf5):
    path, *_ = onetone_hdf5
    st = DispersiveState()
    with pytest.raises(RuntimeError, match="fit inputs"):
        LoadService(st).load_onetone(path, "bias")


def test_load_onetone_writes_entry_in_ghz(onetone_hdf5):
    path, dev_values, freqs_ghz, signals = onetone_hdf5
    st = DispersiveState()
    st.set_fit_inputs(_inputs())

    name = LoadService(st).load_onetone(path, "bias")

    assert name == path
    assert st.onetone is not None
    raw = st.onetone.raw
    np.testing.assert_allclose(raw["freqs"], freqs_ghz)  # GHz, not Hz
    np.testing.assert_allclose(raw["dev_values"], dev_values)
    assert raw["signals"].shape == signals.shape


def test_load_onetone_reports_labber_projection_reason(tmp_path):
    path = LabberData(
        ("Signal", "a.u.", np.ones(3, dtype=np.complex128)),
        [("Device", "native", np.arange(3))],
    ).save(str(tmp_path / "trace"))
    state = DispersiveState()
    state.set_fit_inputs(_inputs())

    with pytest.raises(ValueError, match="Labber spectrum requires two axes") as caught:
        LoadService(state).load_onetone(path, "bias")

    assert path in str(caught.value)
    assert state.onetone is None


def test_load_onetone_derives_flux_from_recorded_predictor(onetone_hdf5):
    path, _dev_values, _freqs, _signals = onetone_hdf5
    st = DispersiveState()
    st.set_fit_inputs(_inputs())

    LoadService(st).load_onetone(path, "bias")

    assert st.onetone is not None
    raw = st.onetone.raw
    np.testing.assert_allclose(raw["fluxs"][[0, -1]], [-2.25, 2.75])
    assert st.onetone.device == "bias"


def test_labber_unknown_device_is_rejected_before_opening_source(
    onetone_hdf5, tmp_path
):
    path, *_ = onetone_hdf5
    state = DispersiveState()
    state.set_fit_inputs(_inputs())
    service = LoadService(state)
    service.load_onetone(path, " bias ")
    original = state.onetone
    assert original is not None
    versions = state.version.snapshot()
    with pytest.raises(ValueError, match="unknown.*bias"):
        service.load_onetone(str(tmp_path / "unreadable.hdf5"), "unknown")
    assert state.onetone is original
    assert state.version.snapshot() == versions


def test_labber_with_multiple_predictor_devices_reports_assumed_zero(onetone_hdf5):
    path, *_ = onetone_hdf5
    st = DispersiveState()
    st.set_fit_inputs(
        FluxoniumInputs(
            params=(4.0, 1.0, 0.5),
            flux=PredictorFlux(
                0.25, {"bias": 2.0, "coil": -4.0}, {"bias": "V", "coil": "A"}
            ),
        )
    )
    LoadService(st).load_onetone(path, "bias")

    assert st.onetone is not None
    np.testing.assert_allclose(st.onetone.raw["fluxs"][[0, -1]], [-2.25, 2.75])
    assert st.onetone.zero_devices == ("coil",)
