"""Controller — the dispersive-fit-gui façade.

Holds State, EventBus and the domain services, and accepts commands from the
Qt MainWindow. Services read and write State without Qt; the Controller calls
a service and then emits the corresponding event so the view can react.

The pipeline loads a predictor and one-tone spectrum, preprocesses the spectrum,
records accepted tuning, and exports it to a chosen path with optional global
writeback. ``predict_dispersive`` is a read for the
tuning figure (no State write, no event).
"""

from __future__ import annotations

from os.path import expanduser
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.dispersive.models import PreprocessResult
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.dispersive.core import export_dispersive_fit
from zcu_tools.gui.app.dispersive.event_bus import (
    DispFitChangedPayload,
    EventBus,
    FitInputsLoadedPayload,
    OnetoneLoadedPayload,
    PreprocessChangedPayload,
)
from zcu_tools.gui.app.dispersive.services.load import LoadService
from zcu_tools.gui.app.dispersive.services.predict import PredictService
from zcu_tools.gui.app.dispersive.services.preprocess import PreprocessService
from zcu_tools.gui.app.dispersive.state import (
    DispersiveState,
)
from zcu_tools.gui.controller_base import BaseController
from zcu_tools.resources.entry import snapshot


class Controller(BaseController[DispersiveState, EventBus]):
    """Command façade over the dispersive pipeline services."""

    def __init__(
        self,
        state: DispersiveState,
        bus: EventBus | None = None,
    ) -> None:
        super().__init__(state, bus if bus is not None else EventBus())
        self._load = LoadService(state)
        self._preprocess = PreprocessService(state)
        # PredictService is bound to one (params, flux-axis); rebuilt lazily when
        # the preprocessing result or fit inputs change (see _predictor).
        self._predict: PredictService | None = None
        self._predict_key: tuple[tuple[float, float, float], int] | None = None

    # --- load ------------------------------------------------------------

    def load_fit_inputs(self, predictor: str) -> None:
        """Select a predictor from any path; publish only changed fit inputs."""
        if self._load.load_fit_inputs(predictor):
            self._invalidate_predictor()
            self._emit(FitInputsLoadedPayload(has_inputs=True))

    def load_onetone(
        self,
        filepath: str,
        device: str,
        *,
        transpose_axes: bool = False,
        selection: NativeSpectrumSelection | None = None,
    ) -> str:
        """Load a source for a predictor device and return its absolute realpath.

        Native inputs need variable/axis selection; transpose applies to Labber.
        Invalid choices raise ValueError without changing the pipeline or emitting
        a load event. I/O errors propagate.
        """
        name = self._load.load_onetone(
            filepath, device, transpose_axes=transpose_axes, selection=selection
        )
        self._invalidate_predictor()
        self._emit(OnetoneLoadedPayload(name=name))
        return name

    # --- preprocess ------------------------------------------------------

    def compute_preprocess(self) -> PreprocessResult:
        """Run preprocessing — pure, off-main-safe (no State write, no event)."""
        return self._preprocess.compute()

    def record_preprocess(self, result: PreprocessResult) -> None:
        """Write a computed preprocessing result onto State (MAIN THREAD only)."""
        self._preprocess.record(result)
        self._invalidate_predictor()
        self._emit(PreprocessChangedPayload())

    def preprocess(self) -> PreprocessResult:
        """Compute and record preprocessing inline on the State owner thread."""
        result = self._preprocess.preprocess()
        self._invalidate_predictor()
        self._emit(PreprocessChangedPayload())
        return result

    # --- predict (live tuning, synchronous read) -------------------------

    def predict_dispersive(
        self,
        g: float,
        bare_rf: float,
        *,
        return_dim: int = 2,
    ) -> tuple[NDArray[np.float64], ...]:
        """LRU-cached dispersive prediction over the full preprocessed flux axis."""
        return self._predictor().predict(g, bare_rf, return_dim=return_dim)

    def predict_flux_axis(self) -> NDArray[np.float64]:
        """The preprocessed flux axis a ``predict_dispersive`` call runs over."""
        return self._predictor().flux_axis()

    def predict_sample_points(
        self,
        fluxs: NDArray[np.float64],
        g: float,
        bare_rf: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Ground/excited resonator frequencies (GHz) at arbitrary sample fluxs.

        The live single-point path for the draggable sample-flux lines (read-only,
        synchronous, cheap). Fast-fails if no fit inputs are loaded.
        """
        from zcu_tools.analysis.dispersive.predict import predict_dispersive_at

        inputs = self._state.fit_inputs
        if inputs is None:
            raise RuntimeError("no fluxonium fit inputs (load a predictor first)")
        rf_0, rf_1 = predict_dispersive_at(inputs.params, fluxs, g, bare_rf)
        return rf_0, rf_1

    def auto_tune(
        self,
        sample_fluxs: NDArray[np.float64],
        g0: float,
        bare_rf0: float,
        g_bounds: tuple[float, float],
        rf_bounds: tuple[float, float],
    ) -> tuple[float, float]:
        """Optimise (g, bare_rf) to best match the sample-flux lines (read-only).

        Snapshots the fit params + preprocessing off State, then runs the scipy
        optimiser. Pure and State-free, so the (slow, iterative) call is safe on a
        worker thread; the caller records the result on the main thread. Fast-fails
        if inputs / preprocessing are missing or there are no sample fluxes.
        """
        from zcu_tools.analysis.dispersive.autotune import auto_tune

        inputs = self._state.fit_inputs
        pp = self._state.preprocess
        if inputs is None:
            raise RuntimeError("no fluxonium fit inputs (load a predictor first)")
        if pp is None:
            raise RuntimeError("no preprocessing result (run preprocessing first)")
        return auto_tune(
            inputs.params,
            pp.sp_fluxs,
            pp.sp_freqs,
            pp.norm_phases,
            sample_fluxs,
            g0,
            bare_rf0,
            g_bounds,
            rf_bounds,
        )

    # --- result (the user's tuning is the final fit) --------------------

    def set_manual_fit(self, g: float, bare_rf: float, *, res_dim: int = 4) -> None:
        """Record the accepted g / bare_rf (+ its sim resolution) as the result."""
        self._state.set_disp_result(g, bare_rf, res_dim=res_dim)
        self._emit(DispFitChangedPayload(has_result=True))

    # --- export ----------------------------------------------------------

    def export_params(
        self, output_path: str, target: ExportTarget | None = None
    ) -> str:
        """Write accepted GHz values to the output path and optional global target.

        Return an English summary of the output and declared fields. A blank
        path, missing accepted result or export failure raises without a summary.
        """
        fit = self._state.disp_fit
        if fit.g is None or fit.bare_rf is None:
            raise RuntimeError(
                "No dispersive fit result to export. Accept g / r_f first."
            )
        if not output_path.strip():
            raise ValueError("Choose an output path.")
        path = Path(expanduser(output_path.strip()))
        export_dispersive_fit(path, fit.g, fit.bare_rf, target=target)
        message = f"Wrote {path} (g={fit.g:g} GHz, bare_rf={fit.bare_rf:g} GHz)."
        if target is None:
            return message
        model = snapshot(target.entry.parameters()).components[target.component]
        fields = type(model).model_fields
        updated = [field for field in ("g", "bare_rf") if field in fields]
        undeclared = [field for field in ("g", "bare_rf") if field not in fields]
        message += f" Component {target.component!r} global:"
        if updated:
            message += f" Updated {', '.join(updated)}."
        if undeclared:
            message += f" Not declared: {', '.join(undeclared)}."
        return message

    # --- predictor lifecycle (cache bound to params + flux axis) ---------

    def _predictor(self) -> PredictService:
        """The PredictService for the current (params, flux-axis), built on demand.

        Rebuilt whenever the fluxonium params or the preprocessed flux axis change,
        so a stale cache can never serve a prediction for an old spectrum.
        """
        inputs = self._state.fit_inputs
        pp = self._state.preprocess
        if inputs is None:
            raise RuntimeError("no fluxonium fit inputs (load a predictor first)")
        if pp is None:
            raise RuntimeError("no preprocessing result (run preprocessing first)")
        key = (inputs.params, id(pp))
        if self._predict is None or self._predict_key != key:
            self._predict = PredictService(inputs.params, pp.sp_fluxs)
            self._predict_key = key
        return self._predict

    def _invalidate_predictor(self) -> None:
        self._predict = None
        self._predict_key = None
