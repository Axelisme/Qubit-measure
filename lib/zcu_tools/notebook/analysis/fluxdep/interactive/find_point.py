from __future__ import annotations

import math
from dataclasses import replace

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display
from matplotlib.backend_bases import MouseEvent
from matplotlib.colors import Normalize
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import (
    BRUSH_WIDTH_MAX,
    BRUSH_WIDTH_MIN,
    BrushPoint,
    BrushStroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoTonePickView,
    fill_twotone_state,
    make_twotone_state,
    project_twotone_pick,
    set_twotone_settings,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
)
from zcu_tools.plotting.fluxdep.twotone import TwoTonePickDisplay

_DEFAULT_PARAMS = TwoToneDetectorParams()


def _nfa_editor(label: str, nfa: float, tests: float) -> widgets.BoundedFloatText:
    exponent = -math.log10(nfa)
    return widgets.BoundedFloatText(
        description=f"{label} NFA = 10^-x",
        value=exponent,
        min=-math.log10(tests) if tests else exponent,
        max=-math.log10(math.ulp(0.0)),
        disabled=tests == 0,
        style={"description_width": "initial"},
    )


def _color_limits(source: SourceDetection) -> tuple[float, float]:
    bottom, top = TwoTonePickDisplay.default_value_range(source)
    if bottom >= top:
        # Nonpositive prominence leaves no gray band below the height threshold.
        bottom = float(np.nextafter(np.float32(top), np.float32(-np.inf)))
    return bottom, top


class InteractiveFindPoints:
    """Display the shared TwoTone detector and its selection in a Notebook.

    Give complex IQ samples in device-major order, native device coordinates,
    and an evenly spaced frequency axis in GHz. The selection starts full.
    Params go to the detector; brush_width is a normalized radius in [0, 0.1].
    Each NFA control edits the exponent x in NFA = 10**(-x) and is disabled
    if its source has no cells to test. Degenerate data can yield empty
    selections without raising. Invalid spectrum shape, detector params or
    radius raise ValueError. Without an active widget backend (e.g.
    ``%matplotlib widget``), raise RuntimeError.
    """

    def __init__(
        self,
        signals: NDArray[np.complex128],
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        params: TwoToneDetectorParams = _DEFAULT_PARAMS,
        brush_width: float = 0.05,
    ) -> None:
        self._inputs = TwoToneInputs(FluxPickInputs(signals, dev_values, freqs))
        self._state = make_twotone_state(self._inputs, params, width=brush_width)
        self._view = project_twotone_pick(self._inputs, self._state)
        self._finished = False

        with plt.ioff():
            self._figure, self._axes = plt.subplots()
        canvas = self._figure.canvas
        if not isinstance(canvas, widgets.Widget):
            plt.close(self._figure)
            raise RuntimeError("InteractiveFindPoints requires %matplotlib widget")
        self._init_plot(self._view)
        self._controls = self._init_controls()
        self._press_id = canvas.mpl_connect("button_press_event", self._on_press)
        self._panel = widgets.VBox([self._controls, canvas])
        display(self._panel)

    def _init_controls(self) -> widgets.VBox:
        params = self._state.params
        detection = self._view.detection
        self._source1_nfa = _nfa_editor(
            "Source 1", params.source1.nfa, detection.source1.tests
        )
        self._source2_nfa = _nfa_editor(
            "Source 2", params.source2.peaks.nfa, detection.source2.tests
        )
        self._source1_nfa.observe(self._on_source1_nfa, names="value")
        self._source2_nfa.observe(self._on_source2_nfa, names="value")

        self._operation = widgets.Dropdown(
            options=[("Select", "select"), ("Erase", "erase")],
            value=self._state.mode,
            description="Operation:",
        )
        self._width = widgets.FloatSlider(
            value=self._state.width,
            min=BRUSH_WIDTH_MIN,
            max=BRUSH_WIDTH_MAX,
            step=1e-4,
            description="Brush Width:",
        )
        self._perform = widgets.Button(description="Perform on All")
        self._finish = widgets.Button(description="Finish", button_style="success")
        self._perform.on_click(self._on_perform_all)
        self._finish.on_click(self._on_finish)
        nfas = widgets.HBox(
            [self._source1_nfa, self._source2_nfa],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        brush = widgets.HBox(
            [self._operation, self._width, self._perform, self._finish],
            layout=widgets.Layout(flex_flow="row wrap"),
        )
        return widgets.VBox([nfas, brush])

    def _init_plot(self, view: TwoTonePickView) -> None:
        spectrum = self._inputs.spectrum
        bottom, top = _color_limits(view.detection.source1)
        self._background = self._axes.pcolormesh(
            spectrum.dev_values,
            spectrum.freqs,
            view.detection.z_magnitude.T,
            shading="nearest",
            cmap="gray_r",
            norm=Normalize(vmin=bottom, vmax=top, clip=True),
        )
        self._axes.set(xlabel="Device value", ylabel="Frequency (GHz)")
        self._points = (
            self._axes.scatter([], [], color="#f47230", s=2),
            self._axes.scatter([], [], color="#257de0", s=2),
        )
        self._draw_points(view)

    def _draw_points(self, view: TwoTonePickView) -> None:
        sources = view.detection.source1, view.detection.source2
        for artist, source in zip(self._points, sources, strict=True):
            points = source.points
            keep = view.state.mask[points.trace, points.freq_index]
            artist.set_offsets(
                np.column_stack((points.dev_values[keep], points.freqs[keep]))
            )

    def _update(self, state: TwoTonePickState) -> None:
        view = project_twotone_pick(self._inputs, state)
        self._state, self._view = state, view
        self._background.set_clim(*_color_limits(view.detection.source1))
        self._draw_points(view)
        self._figure.canvas.draw_idle()

    def _on_source1_nfa(self, _change: object) -> None:
        params = self._state.params
        tests = self._view.detection.source1.tests
        # Rounding the exponent back can overshoot the permitted upper NFA.
        nfa = min(10.0 ** (-self._source1_nfa.value), tests)
        source1 = replace(params.source1, nfa=nfa)
        self._update(
            set_twotone_settings(
                self._inputs, self._state, replace(params, source1=source1)
            )
        )

    def _on_source2_nfa(self, _change: object) -> None:
        params = self._state.params
        tests = self._view.detection.source2.tests
        nfa = min(10.0 ** (-self._source2_nfa.value), tests)
        source2 = replace(params.source2, peaks=replace(params.source2.peaks, nfa=nfa))
        self._update(
            set_twotone_settings(
                self._inputs, self._state, replace(params, source2=source2)
            )
        )

    def _on_press(self, event: MouseEvent) -> None:
        if event.inaxes is not self._axes or event.xdata is None or event.ydata is None:
            return
        stroke = BrushStroke(
            (BrushPoint(event.xdata, event.ydata),),
            self._width.value,
            "select" if self._operation.value == "select" else "erase",
        )
        self._update(stroke_twotone_state(self._inputs, self._state, stroke))

    def _on_perform_all(self, _button: widgets.Button) -> None:
        self._update(
            fill_twotone_state(
                self._inputs, self._state, select=self._operation.value == "select"
            )
        )

    def _on_finish(self, _button: widgets.Button) -> None:
        self.finish_interactive()
        clear_output(wait=False)

    def finish_interactive(self) -> None:
        """Close the picker and keep the selected points available."""
        if self._finished:
            return
        self._finished = True
        self._source1_nfa.unobserve(self._on_source1_nfa, names="value")
        self._source2_nfa.unobserve(self._on_source2_nfa, names="value")
        self._perform.on_click(self._on_perform_all, remove=True)
        self._finish.on_click(self._on_finish, remove=True)
        self._figure.canvas.mpl_disconnect(self._press_id)
        plt.close(self._figure)
        self._panel.close()
        for row in self._controls.children:
            for control in row.children:
                control.close()
            row.close()
        self._controls.close()

    def get_positions(
        self, *, finish: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return paired native device values and GHz, sorted by device.

        Close the picker unless finish=False. An empty selection returns two
        empty arrays.
        """
        if finish:
            self.finish_interactive()
        result = self._view.result
        return result.dev_values.copy(), result.freqs.copy()
