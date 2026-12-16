"""Tests for public controls in the dispersive pipeline panel."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from numpy.typing import NDArray
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QPushButton
from zcu_tools.analysis.dispersive.models import PreprocessResult
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.state import (
    DispersiveState,
    FluxoniumInputs,
    OnetoneEntry,
)
from zcu_tools.gui.app.dispersive.ui.main_window import MainWindow
from zcu_tools.gui.app.dispersive.ui.pipeline_panel import PipelinePanelWidget
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.predictor_file import (
    PredictorFlux,
    load_predictor_file,
    save_predictor_file,
)

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver


def _inputs() -> FluxoniumInputs:
    return FluxoniumInputs(
        params=(4.0, 1.0, 0.5),
        flux=PredictorFlux(0.25, {"bias": 2.0}, {"bias": "native"}),
    )


def _onetone(n_flux=12, n_freq=30) -> OnetoneEntry:
    fluxs = np.linspace(0.0, 1.0, n_flux).astype(np.float64)
    freqs = np.linspace(5.0, 6.0, n_freq).astype(np.float64)
    signals = np.ones((n_flux, n_freq), dtype=np.complex128)
    return OnetoneEntry(
        name="r1",
        raw=SpectrumData(
            dev_values=fluxs.copy(), fluxs=fluxs.copy(), freqs=freqs, signals=signals
        ),
    )


def _preprocess(n_flux=12, n_freq=30, median_rf=5.4) -> PreprocessResult:
    fluxs = np.linspace(0.0, 1.0, n_flux).astype(np.float64)
    freqs = np.linspace(5.0, 6.0, n_freq).astype(np.float64)
    return PreprocessResult(
        sp_fluxs=fluxs,
        sp_freqs=freqs,
        norm_phases=np.random.RandomState(0).rand(n_flux, n_freq),
        edelays=np.zeros(n_flux),
        edelay=0.0,
        median_rf=median_rf,
        signature=("x",),
    )


@pytest.mark.parametrize("stage", range(5))
def test_actions_gated_on_initial_pipeline_progress(qapp, stage):
    state = DispersiveState()
    if stage >= 1:
        state.set_fit_inputs(_inputs())
    if stage >= 2:
        state.set_onetone(_onetone())
    if stage >= 3:
        state.set_preprocess(_preprocess())
    if stage >= 4:
        state.set_disp_result(g=0.06, bare_rf=5.3, res_dim=4)
    panel = PipelinePanelWidget(Controller(state))
    buttons = {button.text(): button for button in panel.findChildren(QPushButton)}
    assert buttons["Load one-tone…"].isEnabled() == (stage >= 1)
    assert buttons["Use these g / r_f"].isEnabled() == (stage >= 3)


class _SyntheticPipeline(Controller):
    def __init__(self) -> None:
        super().__init__(DispersiveState())
        self.release = Event()
        self.failure: str | None = None
        self.auto_tune_start: tuple[float, float] | None = None

    def compute_preprocess(self) -> PreprocessResult:
        if not self.release.wait(timeout=10):
            raise TimeoutError("test did not release preprocessing")
        if self.failure is not None:
            raise ValueError(self.failure)
        return _preprocess()

    def predict_sample_points(
        self, fluxs: NDArray[np.float64], g: float, bare_rf: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.full_like(fluxs, 5.25), np.full_like(fluxs, 5.75)

    def predict_dispersive(
        self, g: float, bare_rf: float, *, return_dim: int = 2
    ) -> tuple[NDArray[np.float64], ...]:
        fluxs = self.predict_flux_axis()
        return np.full_like(fluxs, 5.25), np.full_like(fluxs, 5.75)

    def predict_flux_axis(self) -> NDArray[np.float64]:
        return _preprocess().sp_fluxs

    def auto_tune(
        self,
        sample_fluxs: NDArray[np.float64],
        g0: float,
        bare_rf0: float,
        g_bounds: tuple[float, float],
        rf_bounds: tuple[float, float],
    ) -> tuple[float, float]:
        self.auto_tune_start = (g0, bare_rf0)
        return 0.0532712345, 5.42345678


@pytest.fixture
def pipeline_panel(qapp):
    ctrl = _SyntheticPipeline()
    panel = PipelinePanelWidget(ctrl)
    panel.resize(1100, 900)
    panel.show()
    qapp.processEvents()
    try:
        yield ctrl, panel
    finally:
        ctrl.release.set()
        assert panel.quiesce_background_work()
        panel.dispose()
        panel.close()
        panel.deleteLater()
        qapp.processEvents()


@pytest.fixture
def pipeline(pipeline_panel, tmp_path):
    ctrl, panel = pipeline_panel
    evidence = Path(os.environ.get("DISPERSIVE_PIPELINE_EVIDENCE", str(tmp_path)))
    return ctrl, ComponentDriver(panel), evidence


def _choose_predictor(ui: ComponentDriver, path: Path) -> None:
    ui.enter_text(object_name="dispersive.predictor_path", value=str(path))


def _load_spectrum(ui: ComponentDriver, path: str) -> None:
    ui.click("Load one-tone…")
    dialog = ui.dialog("Load one-tone spectrum")
    dialog.enter_text(object_name="load.file", value=path)
    assert dialog.observe("OK").enabled
    dialog.click("OK")


def _await_preprocess(ui: ComponentDriver) -> None:
    qt_until(lambda: ui.observe("Use these g / r_f").enabled, label="preprocess done")
    assert ui.tabs("Preprocess").current == "Preprocess"
    assert ui.plots().axes[-1].title == "Normalized phases"


def test_load_and_changed_predictor_preprocess_automatically(
    pipeline, predictor_path, onetone_hdf5, tmp_path
):
    ctrl, ui, evidence = pipeline
    _choose_predictor(ui, predictor_path)
    ui.select_tab("Tune")
    _load_spectrum(ui, onetone_hdf5[0])
    assert not ui.observe("Load one-tone…").enabled
    assert not ui.observe(object_name="dispersive.predictor_path").enabled
    assert not ui.observe(object_name="dispersive.output_path").enabled
    assert not ui.observe("Use these g / r_f").enabled
    assert any(widget.kind == "QProgressBar" for widget in ui.visible().widgets)
    ui.screenshot(evidence / "01-preprocessing.png")

    ctrl.release.set()
    _await_preprocess(ui)
    ui.screenshot(evidence / "02-preprocessed.png")

    ctrl.release.clear()
    ui.select_tab("Tune")
    predictor = load_predictor_file(predictor_path)
    same = tmp_path / "same.json"
    save_predictor_file(same, predictor)
    _choose_predictor(ui, same)
    assert ui.text_input(object_name="dispersive.predictor_path").text == str(same)
    assert ui.observe("Use these g / r_f").enabled
    assert ui.tabs("Tune").current == "Tune"
    ui.screenshot(evidence / "03-same-predictor.png")

    changed = tmp_path / "changed.json"
    save_predictor_file(
        changed, replace(predictor, flux=replace(predictor.flux, offset=0.5))
    )
    _choose_predictor(ui, changed)
    assert not ui.observe("Load one-tone…").enabled
    ui.screenshot(evidence / "04-changed-predictor.png")
    ctrl.release.set()
    _await_preprocess(ui)
    ui.screenshot(evidence / "05-reprocessed.png")


def test_failed_preprocess_disables_tuning_and_reload_retries(
    pipeline, predictor_path, onetone_hdf5
):
    ctrl, ui, evidence = pipeline
    _choose_predictor(ui, predictor_path)
    ctrl.failure = "synthetic phase fit failed"
    _load_spectrum(ui, onetone_hdf5[0])
    assert not ui.observe("Load one-tone…").enabled
    ctrl.release.set()
    qt_until(lambda: ui.observe("Load one-tone…").enabled, label="failed preprocess")
    assert not ui.observe("Use these g / r_f").enabled
    assert not ui.observe(object_name="couplingSlider").enabled
    assert not ui.observe(object_name="resonatorSlider").enabled
    assert (
        "synthetic phase fit failed"
        in ui.observe(object_name="dispersive.preprocess_error").text
    )
    ui.screenshot(evidence / "06-preprocess-failed.png")

    ctrl.failure = None
    _load_spectrum(ui, onetone_hdf5[0])
    _await_preprocess(ui)
    assert not ui.observe(object_name="dispersive.preprocess_error").visible
    ui.screenshot(evidence / "07-retry-succeeded.png")


def test_close_drains_automatic_preprocessing(qapp, predictor_path, onetone_hdf5):
    ctrl = _SyntheticPipeline()
    window = MainWindow(ctrl)
    window.show()
    qapp.processEvents()
    ui = ComponentDriver(window)
    try:
        _choose_predictor(ui, predictor_path)
        _load_spectrum(ui, onetone_hdf5[0])
        assert not ui.observe("Load one-tone…").enabled
        # Releasing on the next owner turn requires close to pump the Qt loop.
        QTimer.singleShot(0, ctrl.release.set)
        ui.close_window()
        assert not ui.visible().widgets
        assert not window.force_exit_pending()
    finally:
        ctrl.release.set()
        window.close()
        window.deleteLater()
        qapp.processEvents()


@pytest.fixture
def ready_pipeline(pipeline, pipeline_panel, qapp, predictor_path, onetone_hdf5):
    ctrl, ui, _ = pipeline
    _choose_predictor(ui, predictor_path)
    ctrl.release.set()
    _load_spectrum(ui, onetone_hdf5[0])
    _await_preprocess(ui)
    # Qt's offscreen plugin may not reactivate the host when a modal closes.
    _, panel = pipeline_panel
    qapp.setActiveWindow(panel)
    qapp.processEvents()
    ui.select_tab("Tune")
    return pipeline


_G_FIELD = "dispersive.g_mhz"
_RF_FIELD = "dispersive.bare_rf_mhz"


def _accept_and_export(ui: ComponentDriver, output: Path) -> tuple[float, float | None]:
    ui.click("Use these g / r_f")
    qt_until(lambda: ui.observe("Use these g / r_f").enabled, label="tune done")
    ui.enter_text(object_name="dispersive.output_path", value=str(output))
    ui.click("Export")
    params = load_dispersive_file(output).params
    return params.require_g(), params.bare_rf


def test_typed_frequencies_sync_with_sliders_and_export_without_rounding(
    ready_pipeline, tmp_path
):
    _, ui, evidence = ready_pipeline
    ui.enter_text(object_name=_G_FIELD, value="52.35")
    # Walk the real tab order; driver mouse events do not assign Qt focus.
    for _ in range(20):
        if ui.text_input(object_name=_RF_FIELD).focused:
            break
        ui.press_key(Qt.Key.Key_Tab)
    assert ui.text_input(object_name=_RF_FIELD).focused
    ui.enter_text(object_name=_RF_FIELD, value="5432.13", commit=False)
    ui.press_key(Qt.Key.Key_Tab)  # commit via focus loss, not Enter
    assert not ui.text_input(object_name=_RF_FIELD).focused
    (before_sample,) = ui.plots().axes
    ui.click("Add sample flux")
    (with_sample,) = ui.plots().axes
    assert with_sample.visible_curves == before_sample.visible_curves + 1
    assert ui.observe("Auto tune").enabled
    assert _accept_and_export(ui, tmp_path / "precise.json") == pytest.approx(
        (0.05235, 5.43213), rel=1e-13
    )
    assert {"Ground state", "Excited state"} <= set(ui.legends().texts)
    ui.screenshot(evidence / "08-fractional-export.png")

    # A keyboard step starts at the nearest visual tick and commits the next one.
    ui.press_key(Qt.Key.Key_Right, object_name="couplingSlider")
    assert float(ui.text_input(object_name=_G_FIELD).text) == 53

    ui.enter_text(object_name=_G_FIELD, value="250.75")
    ui.enter_text(object_name=_RF_FIELD, value="6500.25")
    assert _accept_and_export(
        ui, tmp_path / "out-of-slider-range.json"
    ) == pytest.approx((0.25075, 6.50025), rel=1e-13)
    ui.screenshot(evidence / "09-beyond-slider-range.png")

    for field, invalid_values in (
        (_G_FIELD, ("not-a-number", "inf", "-1")),
        (_RF_FIELD, ("nan", "0")),
    ):
        for invalid in invalid_values:
            ui.enter_text(object_name=field, value=invalid)
            assert "Enter" in ui.observe(object_name=field).tooltip
    assert _accept_and_export(ui, tmp_path / "after-rejection.json") == pytest.approx(
        (0.25075, 6.50025), rel=1e-13
    )
    ui.screenshot(evidence / "10-rejected-inputs.png")

    ui.press_key(Qt.Key.Key_Left, object_name="resonatorSlider")
    assert float(ui.text_input(object_name=_RF_FIELD).text) == pytest.approx(
        5996.6666667
    )
    assert "Enter" not in ui.observe(object_name=_RF_FIELD).tooltip
    ui.screenshot(evidence / "11-slider-corrected.png")


def _run_auto_tune(ui: ComponentDriver, g: str, rf: str) -> None:
    ui.enter_text(object_name=_G_FIELD, value=g)
    ui.enter_text(object_name=_RF_FIELD, value=rf)
    ui.click("Add sample flux")
    ui.click("Auto tune")
    qt_until(lambda: ui.observe("Auto tune").enabled, label="auto tune done")


@pytest.mark.parametrize(
    ("g", "rf", "expected_seed"),
    [("52.35", "5432.13", (0.05235, 5.43213)), ("250.75", "4250.5", (0.2, 5.0))],
)
def test_auto_tune_passes_a_bounded_start_to_the_optimizer(
    ready_pipeline, g, rf, expected_seed
):
    ctrl, ui, _ = ready_pipeline
    _run_auto_tune(ui, g, rf)
    # The initial guess is not shown by the UI; observe it at the optimizer seam.
    assert ctrl.auto_tune_start == pytest.approx(expected_seed, rel=1e-13)


def test_auto_tune_preserves_result_precision_in_fields_and_export(
    ready_pipeline, tmp_path
):
    _, ui, evidence = ready_pipeline
    _run_auto_tune(ui, "250.75", "4250.5")
    assert float(ui.text_input(object_name=_G_FIELD).text) == pytest.approx(53.2712345)
    assert float(ui.text_input(object_name=_RF_FIELD).text) == pytest.approx(5423.45678)
    ui.screenshot(evidence / "12-auto-tuned.png")
    assert _accept_and_export(ui, tmp_path / "auto-tuned.json") == (
        0.0532712345,
        5.42345678,
    )
    ui.screenshot(evidence / "13-auto-exported.png")
