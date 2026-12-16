"""Integration tests for the public dispersive Controller pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.event_bus import (
    DispFitChangedPayload,
    EventBus,
    FitInputsLoadedPayload,
    OnetoneLoadedPayload,
    PreprocessChangedPayload,
)
from zcu_tools.gui.app.dispersive.state import DispersiveState
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.predictor_file import (
    PredictorFlux,
    load_predictor_file,
    save_predictor_file,
)

from tests.gui.app.analysis_project._native import native_spectrum_file


def test_load_predictor_from_any_path(predictor_path):
    state = DispersiveState()
    ctrl = Controller(state)

    ctrl.load_fit_inputs(str(predictor_path))

    assert state.predictor == str(predictor_path)
    assert state.fit_inputs is not None
    assert state.fit_inputs.params == (4.0, 1.0, 0.5)
    assert state.fit_inputs.flux.period == {"bias": -2.0}


def test_load_onetone_publishes_realpath_identity(
    predictor_path, onetone_hdf5, tmp_path
):
    source = Path(onetone_hdf5[0])
    alias = tmp_path / "alias.h5"
    alias.symlink_to(source)
    state = DispersiveState()
    bus = EventBus()
    loaded: list[OnetoneLoadedPayload] = []
    bus.subscribe(OnetoneLoadedPayload, loaded.append)
    ctrl = Controller(state, bus)
    ctrl.load_fit_inputs(str(predictor_path))

    assert ctrl.load_onetone(str(alias), "bias") == str(source.resolve())
    assert state.onetone is not None
    assert state.onetone.name == str(source.resolve())
    assert [event.name for event in loaded] == [str(source.resolve())]


def test_full_pipeline(predictor_path, onetone_hdf5, tmp_path):
    onetone_path, *_ = onetone_hdf5
    state = DispersiveState()
    bus = EventBus()
    events = []
    for ptype in (
        FitInputsLoadedPayload,
        OnetoneLoadedPayload,
        PreprocessChangedPayload,
        DispFitChangedPayload,
    ):
        bus.subscribe(ptype, lambda p: events.append(type(p).__name__))
    ctrl = Controller(state, bus)

    # 1. load fit inputs
    ctrl.load_fit_inputs(str(predictor_path))
    assert state.fit_inputs is not None
    assert "FitInputsLoadedPayload" in events

    # 2. load onetone
    ctrl.load_onetone(onetone_path, "bias")
    assert state.onetone is not None
    assert "OnetoneLoadedPayload" in events

    # 3. preprocess (real pipeline)
    result = ctrl.compute_preprocess()
    ctrl.record_preprocess(result)
    assert state.preprocess is not None
    assert "PreprocessChangedPayload" in events

    # 4. predict over the full preprocessed axis
    rf = ctrl.predict_dispersive(0.06, 5.3, return_dim=2)
    assert len(rf) == 2
    assert all(line.shape == result.sp_fluxs.shape for line in rf)

    # 5. accept the tuning — the manual g/bare_rf IS the final fit (no auto-fit)
    ctrl.set_manual_fit(0.06, 5.3, res_dim=4)
    assert state.disp_fit.has_result
    assert state.disp_fit.g == 0.06 and state.disp_fit.bare_rf == 5.3
    assert "DispFitChangedPayload" in events

    # 6. export publishes a dispersive artifact without opening an entry.
    output = tmp_path / "output.json"
    ctrl.export_params(str(output))
    saved = load_dispersive_file(output)
    assert saved.params.g == 0.06
    assert saved.params.bare_rf == 5.3


def test_switch_predictor_reprojects_loaded_labber_and_invalidates_fit(
    predictor_path, tmp_path, onetone_hdf5
):
    ctrl = Controller(DispersiveState())
    ctrl.load_fit_inputs(str(predictor_path))
    source, dev_values, *_ = onetone_hdf5
    ctrl.load_onetone(source, "bias")
    ctrl.preprocess()
    ctrl.set_manual_fit(0.068, 5.35)
    output = tmp_path / "fit.json"

    changed = tmp_path / "changed.json"
    save_predictor_file(
        changed,
        replace(
            load_predictor_file(predictor_path),
            flux=PredictorFlux(0.25, {"bias": 4.0}, {"bias": "A"}),
        ),
    )
    ctrl.load_fit_inputs(str(changed))

    assert ctrl.state.predictor == str(changed)
    loaded = ctrl.state.onetone
    assert loaded is not None
    assert loaded.name == source
    np.testing.assert_allclose(loaded.raw["fluxs"], 0.25 + dev_values / 4.0)
    with pytest.raises(RuntimeError, match="preprocessing"):
        ctrl.predict_flux_axis()
    with pytest.raises(RuntimeError, match="Accept"):
        ctrl.export_params(str(output))
    assert not output.exists()


def test_switch_to_equal_predictor_keeps_projection_preprocessing_and_fit(
    predictor_path, tmp_path, onetone_hdf5
):
    ctrl = Controller(DispersiveState())
    initial = replace(
        load_predictor_file(predictor_path),
        flux=PredictorFlux(
            0.25, {"bias": 0.002, "coil": 0.01}, {"bias": "A", "coil": "A"}
        ),
    )
    save_predictor_file(predictor_path, initial)
    source, *_ = onetone_hdf5
    ctrl.load_fit_inputs(str(predictor_path))
    ctrl.load_onetone(source, "bias")
    ctrl.preprocess()
    ctrl.set_manual_fit(0.068, 5.35)
    projection = ctrl.state.onetone
    previous_axis = ctrl.predict_flux_axis().copy()
    equivalent = tmp_path / "reordered.json"
    save_predictor_file(
        equivalent,
        replace(
            initial,
            flux=PredictorFlux(
                0.25, {"coil": 0.01, "bias": 0.002}, {"coil": "A", "bias": "A"}
            ),
        ),
    )

    ctrl.load_fit_inputs(str(equivalent))

    assert ctrl.state.predictor == str(equivalent)
    assert ctrl.state.onetone is projection
    np.testing.assert_array_equal(ctrl.predict_flux_axis(), previous_axis)
    output = tmp_path / "retained.json"
    ctrl.export_params(str(output))
    assert load_dispersive_file(output).params.require_g() == 0.068


def test_switch_predictor_reprojects_using_other_device_snapshot(
    predictor_path, tmp_path
):
    ctrl = Controller(DispersiveState())
    initial = replace(
        load_predictor_file(predictor_path),
        flux=PredictorFlux(
            0.25, {"bias": 0.002, "coil": 0.01}, {"bias": "A", "coil": "A"}
        ),
    )
    save_predictor_file(predictor_path, initial)
    source = native_spectrum_file(
        tmp_path / "native.h5", {"coil": {"value": 0.002, "value_unit": "A"}}
    )
    ctrl.load_fit_inputs(str(predictor_path))
    ctrl.load_onetone(
        str(source), "bias", selection=NativeSpectrumSelection("signal", "bias")
    )
    changed = tmp_path / "changed.json"
    save_predictor_file(
        changed,
        replace(
            initial,
            flux=PredictorFlux(
                0.25, {"bias": 0.002, "coil": -0.004}, {"bias": "A", "coil": "A"}
            ),
        ),
    )

    ctrl.load_fit_inputs(str(changed))

    loaded = ctrl.state.onetone
    assert loaded is not None
    np.testing.assert_allclose(loaded.raw["fluxs"], [0.25, 0.75])


@pytest.mark.parametrize(
    ("new_frame", "reason"),
    [
        (PredictorFlux(0.25, {"bias": 2.0}, {"bias": "V"}), "bias.*A.*V"),
        (PredictorFlux(0.25, {"coil": 2.0}, {"coil": "A"}), "bias.*coil"),
    ],
)
def test_switch_predictor_rejection_keeps_loaded_state(
    predictor_path, tmp_path, new_frame, reason
):
    ctrl = Controller(DispersiveState())
    initial = replace(
        load_predictor_file(predictor_path),
        flux=PredictorFlux(0.25, {"bias": 0.002}, {"bias": "A"}),
    )
    save_predictor_file(predictor_path, initial)
    source = native_spectrum_file(tmp_path / "native.h5", None)
    ctrl.load_fit_inputs(str(predictor_path))
    ctrl.load_onetone(
        str(source), "bias", selection=NativeSpectrumSelection("signal", "bias")
    )
    ctrl.set_manual_fit(0.068, 5.35)
    before = (
        ctrl.state.predictor,
        ctrl.state.fit_inputs,
        ctrl.state.onetone,
        ctrl.state.disp_fit,
    )
    changed = tmp_path / "changed.json"
    save_predictor_file(changed, replace(initial, flux=new_frame))

    with pytest.raises(ValueError, match=reason):
        ctrl.load_fit_inputs(str(changed))

    assert ctrl.state.predictor == before[0]
    assert ctrl.state.fit_inputs is before[1]
    assert ctrl.state.onetone is before[2]
    assert ctrl.state.disp_fit is before[3]


def test_predict_flux_axis_updates_when_preprocess_changes(
    predictor_path, onetone_hdf5
):
    onetone_path, *_ = onetone_hdf5
    state = DispersiveState()
    ctrl = Controller(state)
    ctrl.load_fit_inputs(str(predictor_path))
    ctrl.load_onetone(onetone_path, "bias")
    result = ctrl.preprocess()
    np.testing.assert_array_equal(ctrl.predict_flux_axis(), result.sp_fluxs)

    updated = replace(result, sp_fluxs=result.sp_fluxs + 0.25)
    ctrl.record_preprocess(updated)
    np.testing.assert_array_equal(ctrl.predict_flux_axis(), updated.sp_fluxs)
