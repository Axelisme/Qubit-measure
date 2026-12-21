from __future__ import annotations

from dataclasses import replace
from functools import partial
from math import isfinite
from sys import float_info
from typing import Literal

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display
from matplotlib.backend_bases import MouseEvent
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import (
    BrushPoint,
    BrushStroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    exponent_to_nfa,
    fill_twotone_state,
    make_twotone_state,
    nfa_exponent_bounds,
    nfa_to_exponent,
    project_twotone_pick,
    set_twotone_settings,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone.detect import (
    TwoToneDetectorParams,
    TwoToneInputs,
)
from zcu_tools.plotting.fluxdep.twotone import TwoTonePickDisplay, TwoTonePickPlot

_MIN_BRUSH_WIDTH = 0.0001
_DEFAULT_PARAMS = TwoToneDetectorParams()
_DISPLAY = TwoTonePickDisplay(signal="z")


def _nfa_editor(label: str, nfa: float, tests: float) -> widgets.BoundedFloatText:
    exponent = nfa_to_exponent(nfa)
    minimum, maximum = nfa_exponent_bounds(tests)
    return widgets.BoundedFloatText(
        description=f"{label} NFA = 10^-x",
        value=exponent,
        min=minimum,
        max=maximum,
        disabled=tests == 0,
        style={"description_width": "initial"},
    )


class InteractiveFindPoints:
    """Display the shared TwoTone detector and its selection in a Notebook.

    Give complex IQ samples in device-major order, native device coordinates,
    and an evenly spaced frequency axis in GHz. The selection starts full.
    Params go to the detector; brush_width is a finite normalized radius of
    at least 0.0001, relative to the full sample span on each axis.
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
        if not isfinite(brush_width) or brush_width < _MIN_BRUSH_WIDTH:
            raise ValueError("brush_width must be finite and at least 0.0001")
        self._brush_width = brush_width
        self._spans = (
            abs(float(dev_values[-1] - dev_values[0])),
            abs(float(freqs[-1] - freqs[0])),
        )
        self._state = make_twotone_state(self._inputs, params)
        self._view = project_twotone_pick(self._inputs, self._state)
        self._finished = False

        with plt.ioff():
            self._figure = plt.figure()
        canvas = self._figure.canvas
        if not isinstance(canvas, widgets.Widget):
            plt.close(self._figure)
            raise RuntimeError("InteractiveFindPoints requires %matplotlib widget")
        self._plot = TwoTonePickPlot(self._figure, self._inputs)
        self._show_selection()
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
        self._on_source1_nfa = partial(self._on_nfa, 1)
        self._on_source2_nfa = partial(self._on_nfa, 2)
        self._source1_nfa.observe(self._on_source1_nfa, names="value")
        self._source2_nfa.observe(self._on_source2_nfa, names="value")

        self._operation = widgets.Dropdown(
            options=[("Select", "select"), ("Erase", "erase")],
            value="erase",
            description="Operation:",
        )
        self._width = widgets.BoundedFloatText(
            value=self._brush_width,
            min=_MIN_BRUSH_WIDTH,
            max=float_info.max,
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

    def _update(self, state: TwoTonePickState) -> None:
        view = project_twotone_pick(self._inputs, state)
        self._state, self._view = state, view
        self._show_selection()
        self._figure.canvas.draw_idle()

    def _radius(self, width: float) -> tuple[float, float]:
        x_span, y_span = self._spans
        return min(width * x_span, float_info.max), min(width * y_span, float_info.max)

    def _show_selection(self) -> None:
        x_radius, y_radius = self._radius(self._brush_width)
        heading = (
            f"Radius {self._brush_width:g} = {x_radius:g} device / {y_radius:g} GHz"
        )
        self._plot.show_state(self._view, _DISPLAY, heading=heading)

    def _on_nfa(self, source: Literal[1, 2], _change: object) -> None:
        params = self._state.params
        detection = self._view.detection
        if source == 1:
            nfa = exponent_to_nfa(self._source1_nfa.value, detection.source1.tests)
            params = replace(params, source1=replace(params.source1, nfa=nfa))
        else:
            nfa = exponent_to_nfa(self._source2_nfa.value, detection.source2.tests)
            source2 = replace(
                params.source2, peaks=replace(params.source2.peaks, nfa=nfa)
            )
            params = replace(params, source2=source2)
        self._update(set_twotone_settings(self._inputs, self._state, params))

    def _on_press(self, event: MouseEvent) -> None:
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        stroke = BrushStroke(
            (BrushPoint(event.xdata, event.ydata),),
            self._radius(self._width.value),
            "select" if self._operation.value == "select" else "erase",
        )
        state = stroke_twotone_state(self._inputs, self._state, stroke)
        self._brush_width = self._width.value
        self._update(state)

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
