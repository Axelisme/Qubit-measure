from __future__ import annotations

from math import isfinite
from sys import float_info
from threading import Timer

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display
from matplotlib.patches import Ellipse
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep import (
    BrushPoint,
    cast2real_and_norm,
    downsample_points,
    points_in_normalized_stroke,
)
from zcu_tools.analysis.fluxdep.models import SpectrumResult


def _canvas_widget(canvas) -> widgets.Widget:
    if isinstance(canvas, widgets.Widget):
        return canvas
    output = widgets.Output()
    with output:
        display(canvas)
    return output


class InteractiveSelector:
    def __init__(
        self,
        spectrums: dict[str, SpectrumResult],
        selected: NDArray[np.bool_] | None = None,
        brush_width: float = 0.05,
    ) -> None:
        self.spectrums = spectrums

        self.s_fluxs = np.concatenate(
            [s["points"]["fluxs"] for s in spectrums.values()]
        )
        self.s_freqs = np.concatenate(
            [s["points"]["freqs"] for s in spectrums.values()]
        )

        self.selected = (
            selected if selected is not None else np.ones_like(self.s_fluxs, dtype=bool)
        )
        if self.selected.shape != self.s_fluxs.shape:
            raise ValueError("selected must have the same shape as the point cloud")
        self.filter_mask = np.ones(int(np.count_nonzero(self.selected)), dtype=bool)

        self.is_finished = False
        self.temp_circle = None
        self.temp_circle_timer = None

        plt.ioff()  # to avoid showing the plot immediately
        self.fig, self.ax = plt.subplots()
        self.fig.tight_layout()
        plt.ion()

        self.set_plot_limit()
        self.create_widgets(brush_width)
        self.init_background(spectrums)
        self.init_points(self.s_fluxs, self.s_freqs, self.selected)
        self.update_points()

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)

        display(
            widgets.HBox(
                [
                    _canvas_widget(self.fig.canvas),
                    widgets.VBox(
                        [
                            self.width_editor,
                            self.distance_editor,
                            self.operation_tb,
                            self.perform_all_bt,
                            self.finish_button,
                        ]
                    ),
                ]
            )
        )

    def create_widgets(self, brush_width) -> None:
        self.width_editor = widgets.BoundedFloatText(
            value=brush_width,
            min=0.0,
            max=float_info.max,
            step=1e-4,
            description="Brush Width:",
        )
        self.distance_editor = widgets.BoundedFloatText(
            value=0.0,
            min=0.0,
            max=float_info.max,
            step=1e-3,
            description="Min distance:",
        )
        self.distance_editor.observe(
            lambda _: self.apply_filter_and_redraw(), names="value"
        )

        self.operation_tb = widgets.Dropdown(
            options=["Select", "Erase"], value="Select", description="Operation:"
        )

        self.perform_all_bt = widgets.Button(
            description="Perform on All", button_style="warning"
        )
        self.perform_all_bt.on_click(self.on_perform_all)

        self.finish_button = widgets.Button(
            description="Finish", button_style="success"
        )
        self.finish_button.on_click(self.on_finish)

    def apply_filter_and_redraw(self) -> None:
        if self.is_finished:
            return

        sel_x = self.s_fluxs[self.selected] / (self.flux_bound[1] - self.flux_bound[0])
        sel_y = self.s_freqs[self.selected] / (self.freq_bound[1] - self.freq_bound[0])
        thresh = self.distance_editor.value

        self.filter_mask = downsample_points(sel_x, sel_y, thresh)
        self.update_points()
        self.fig.canvas.draw_idle()

    def on_perform_all(self, _) -> None:
        if self.is_finished:
            return

        mode = self.operation_tb.value
        if mode == "Select":
            self.selected[:] = True
        elif mode == "Erase":
            self.selected[:] = False

        self.apply_filter_and_redraw()

    def init_background(self, s_pects: dict[str, SpectrumResult]) -> None:
        for spect in s_pects.values():
            # Get corresponding data and range
            signals = spect["spectrum"]["signals"] ** 1.5  # improve contrast
            flux_mask = np.any(~np.isnan(signals), axis=1)
            freq_mask = np.any(~np.isnan(signals), axis=0)
            signals = signals[flux_mask, :][:, freq_mask]

            # Normalize data
            real_signals = cast2real_and_norm(signals)

            # Add heatmap trace
            sp_fluxs = spect["spectrum"]["fluxs"][flux_mask]
            sp_freqs = spect["spectrum"]["freqs"][freq_mask]
            self.ax.imshow(
                real_signals.T,
                aspect="auto",
                origin="lower",
                interpolation="none",
                extent=(sp_fluxs[0], sp_fluxs[-1], sp_freqs[0], sp_freqs[-1]),
            )

    def init_points(self, s_fluxs, s_freqs, selected) -> None:
        self.scatter = self.ax.scatter(
            s_fluxs, s_freqs, c=selected.astype(float), s=2, vmax=1, vmin=0
        )

    def set_plot_limit(self) -> None:
        spect_list = [s["spectrum"] for s in self.spectrums.values()]
        fluxs = np.concatenate([self.s_fluxs, *(s["fluxs"] for s in spect_list)])
        freqs = np.concatenate([self.s_freqs, *(s["freqs"] for s in spect_list)])
        self.flux_bound = (np.nanmin(fluxs), np.nanmax(fluxs))
        self.freq_bound = (np.nanmin(freqs), np.nanmax(freqs))

        # Set x and y axis range — explicit float() to satisfy mpl stubs which
        # do not accept np.float64 for set_xlim/set_ylim parameters.
        self.ax.set_xlim(float(self.flux_bound[0]), float(self.flux_bound[1]))
        self.ax.set_ylim(float(self.freq_bound[0]), float(self.freq_bound[1]))

    def get_cur_selected(self) -> NDArray[np.bool_]:
        cur_selected = np.zeros_like(self.selected, dtype=bool)
        cur_selected[np.where(self.selected)[0][self.filter_mask]] = True
        return cur_selected

    def update_points(self) -> None:
        selected = self.get_cur_selected()
        self.scatter.set_array(selected.astype(float))
        self.ax.set_title(
            f"Selected {np.count_nonzero(selected)}/{selected.size} points"
        )

    def toggle_near_mask(self, x, y, width):
        toggle_mask = points_in_normalized_stroke(
            self.s_fluxs,
            self.s_freqs,
            stroke=(BrushPoint(x, y),),
            width=width,
            x_bound=(float(self.flux_bound[0]), float(self.flux_bound[1])),
            y_bound=(float(self.freq_bound[0]), float(self.freq_bound[1])),
        )

        self.selected[toggle_mask] = self.operation_tb.value == "Select"

    def on_finish(self, _) -> None:
        self.finish_interactive()

        # also clear the output
        clear_output(wait=False)

    def finish_interactive(self) -> None:
        self.is_finished = True
        plt.close(self.fig)

    def get_positions(
        self, *, finish: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        if not self.is_finished and finish:
            self.finish_interactive()

        cur_selected = self.get_cur_selected()
        return (
            self.s_fluxs[cur_selected],
            self.s_freqs[cur_selected],
            cur_selected,
        )

    def on_press(self, event) -> None:
        if event.inaxes != self.ax or self.is_finished:
            return

        # Toggle points inside the normalized brush around the click.
        width = self.width_editor.value
        self.toggle_near_mask(event.xdata, event.ydata, width)

        # Show the brush footprint and cancel any pending marker cleanup.
        self.show_temp_circle(event.xdata, event.ydata, width)
        self.apply_filter_and_redraw()

    def show_temp_circle(self, x, y, width) -> None:
        """Show a one-second brush footprint marker."""
        # Replace the active marker/timer pair.
        if self.temp_circle is not None:
            self.temp_circle.remove()
            self.temp_circle = None
        if self.temp_circle_timer is not None:
            self.temp_circle_timer.cancel()
            self.temp_circle_timer = None

        # Scale the normalized brush radius to the data coordinate ranges.
        x_diameter = width * float(self.flux_bound[1] - self.flux_bound[0]) * 2
        y_diameter = width * float(self.freq_bound[1] - self.freq_bound[0]) * 2
        if not isfinite(x_diameter) or not isfinite(y_diameter):
            # The brush can still select points even if its outline cannot be drawn.
            self.temp_circle = None
            self.temp_circle_timer = None
            return

        # Use color to indicate the current operation.
        circle_color = "yellow" if self.operation_tb.value == "Select" else "black"

        # Ellipse compensates for unequal axis scales.
        self.temp_circle = Ellipse(
            (x, y),
            width=x_diameter,
            height=y_diameter,
            angle=0,
            fill=False,
            color=circle_color,
            linestyle="--",
            linewidth=1,
        )
        self.ax.add_patch(self.temp_circle)

        # Remove the feedback marker after one second.
        self.temp_circle_timer = Timer(1.0, self.remove_temp_circle)
        self.temp_circle_timer.start()

    def remove_temp_circle(self) -> None:
        """Remove the transient brush marker."""
        if self.temp_circle is not None:
            self.temp_circle.remove()
            self.temp_circle = None
            self.fig.canvas.draw_idle()
        self.temp_circle_timer = None
