"""Two-line interaction state for half/int flux selection."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import NonUniformImage
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.alignment import align_spectrum, alignment_map
from zcu_tools.analysis.fluxdep.line_state import (
    AlignSignal,
    FluxLineRole,
    FluxPickInputs,
    FluxPickState,
    fold_initial_lines,
    mirror_loss_at,
    move_line,
    require_distinct_lines,
)
from zcu_tools.analysis.fluxdep.processing import (
    cast2real_and_norm,
    onetone_background,
)

_LOSS_REFRESH_MS = 120

# Half and integer flux line colours. Every fluxdep view that marks these
# positions (pickers, previews, PNGs) uses them, so the lines read the same.
HALF_FLUX_COLOR = "red"
INTEGER_FLUX_COLOR = "blue"


class TwoLinePicker:
    """Matplotlib-backed state machine for half/int flux line selection."""

    # tolerated: Notebook/Qt callers use positional spectrum arrays, not FluxPickInputs.
    def __init__(  # noqa: PLR0913
        self,
        figure: Figure,
        signals: NDArray[np.complex128],
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        *,
        flux_half: float | None = None,
        flux_int: float | None = None,
        force_magnitude: bool = False,
        align_signal: AlignSignal = "iq",
        onetone: bool = False,
    ) -> None:
        """Draw the spectrum and the two lines into the empty figure.

        signals is shaped (device, frequency) over the dev_values and freqs
        axes. Monotonic axes may be nonuniform or descending; background cells
        follow nearest sample centers while limits retain the scan direction.
        flux_half / flux_int seed the lines (folded into the axis when
        None or outside it); force_magnitude starts in magnitude-only mode.
        onetone marks a OneTone resonator spectrum: the main image then shows
        ``onetone_background`` (dark dip on white,
        like the OneTone sample picker) and keeps it when the projection
        changes. Otherwise the main image shows the projection that
        magnitude-only mode selects. Mirror loss and auto_align compare what
        align_signal selects in alignment_map, whatever the main image shows.
        """
        self._figure = figure
        self._onetone = onetone
        self._inputs = FluxPickInputs(signals, dev_values, freqs)
        self._signals = self._inputs.signals
        self._dev_values = self._inputs.dev_values
        self._freqs = self._inputs.freqs
        half, integer = fold_initial_lines(self._dev_values, flux_half, flux_int)
        self._state = FluxPickState(
            flux_half=half,
            flux_int=integer,
            magnitude_only=force_magnitude,
            align_signal=align_signal,
        )
        self._compared = alignment_map(self._signals, align_signal, onetone=onetone)
        self._real_signals = cast2real_and_norm(
            self._signals, use_phase=not self._state.magnitude_only
        )
        self._min_flux_dist = self._inputs.min_distance
        self._picked: Line2D | None = None

        self._init_plots()

        self._loss_refresh_pending = False
        self._loss_timer = self._make_loss_timer()

    @property
    def flux_half(self) -> float:
        return self._state.flux_half

    @property
    def flux_int(self) -> float:
        return self._state.flux_int

    @property
    def magnitude_only(self) -> bool:
        return self._state.magnitude_only

    @property
    def align_signal(self) -> AlignSignal:
        return self._state.align_signal

    @property
    def selected_role(self) -> Literal["half", "integer"] | None:
        if self._picked is self._half_line:
            return "half"
        if self._picked is self._int_line:
            return "integer"
        return None

    def is_main_axes(self, axes: Any) -> bool:
        return axes is self._ax_main

    def positions(self) -> tuple[float, float]:
        """Selected ``(flux_half, flux_int)``."""

        return float(self.flux_half), float(self.flux_int)

    def period(self) -> float:
        return 2 * abs(self.flux_int - self.flux_half)

    def info_text(self) -> str:
        """Half / integer / period in device units, fixed point at axis resolution."""
        text = self._inputs.position_text
        return (
            f"half flux: {text(self.flux_half)}\n"
            f"integer flux: {text(self.flux_int)}\n"
            f"flux period: {text(self.period())}"
        )

    def _init_plots(self) -> None:
        self._ax_main = self._figure.add_subplot(2, 1, 1)
        self._ax_loss = self._figure.add_subplot(2, 1, 2)

        if self._onetone:
            shown = onetone_background(self._signals)
            background, vmin, vmax = shown.values, shown.vmin, shown.vmax
        else:
            background, vmin, vmax = self._real_signals, None, None
        self._main_im = self._make_background(
            self._ax_main, background, vmin=vmin, vmax=vmax
        )
        self._ax_main.set_xlim(self._dev_values[0], self._dev_values[-1])
        self._ax_main.set_ylim(self._freqs[0], self._freqs[-1])
        self._ax_main.set_xlabel("Device value")
        self._ax_main.set_ylabel("Frequency (GHz)")

        self._half_line = self._ax_main.axvline(
            x=self.flux_half, color=HALF_FLUX_COLOR, linestyle="--"
        )
        self._int_line = self._ax_main.axvline(
            x=self.flux_int, color=INTEGER_FLUX_COLOR, linestyle="--"
        )

        self._loss_im = self._make_background(self._ax_loss, self._real_signals)
        self._ax_loss.set_xlabel("Device value")
        self._ax_loss.set_ylabel("Frequency (GHz)")
        self._ax_loss.set_title("mirror loss: -")
        center_y = 0.5 * (self._freqs[0] + self._freqs[-1])
        self._loss_dot = self._ax_loss.plot(
            [self.flux_half], [center_y], "o", color=HALF_FLUX_COLOR
        )[0]

        self._figure.tight_layout()

    def _make_background(
        self,
        axes: Axes,
        values: NDArray[np.float64],
        *,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> NonUniformImage:
        image = NonUniformImage(axes, cmap="gray_r", interpolation="nearest")
        image.set_clip_path(axes.patch)
        image.set_clim(vmin=vmin, vmax=vmax)
        image.set_extent(self._extent())
        self._set_background_data(image, values)
        if vmin is None and vmax is None:
            image.autoscale()
        axes.add_image(image)
        axes.set_aspect("auto")
        return image

    def _set_background_data(
        self, image: NonUniformImage, values: NDArray[np.float64]
    ) -> None:
        dev, freqs = self._dev_values, self._freqs
        # NonUniformImage searches ascending centers; reverse data with each axis,
        # independently of the scan-order limits and the projection/loss values.
        if dev[-1] < dev[0]:
            dev, values = dev[::-1], values[::-1, :]
        if freqs[-1] < freqs[0]:
            freqs, values = freqs[::-1], values[:, ::-1]
        image.set_data(dev, freqs, values.T)

    def _extent(self) -> tuple[float, float, float, float]:
        dev = self._dev_values
        freqs = self._freqs
        dx = (dev[-1] - dev[0]) / (len(dev) - 1)
        dy = (freqs[-1] - freqs[0]) / (len(freqs) - 1)
        return (
            float(dev[0] - dx / 2),
            float(dev[-1] + dx / 2),
            float(freqs[0] - dy / 2),
            float(freqs[-1] + dy / 2),
        )

    def _apply_line_positions(self) -> None:
        self._half_line.set_xdata([self.flux_half])
        self._int_line.set_xdata([self.flux_int])

    def _update_loss_view(self, x: float, y: float) -> None:
        loss, mean_loss = mirror_loss_at(self._dev_values, self._compared, x)
        self._set_background_data(self._loss_im, loss)
        self._loss_im.autoscale()

        dev = self._dev_values
        freqs = self._freqs
        dx = 0.3 * abs(dev[-1] - dev[0])
        dy = 0.3 * abs(freqs[-1] - freqs[0])
        self._ax_loss.set_xlim(x - dx, x + dx)
        self._ax_loss.set_ylim(y - dy, y + dy)
        self._ax_loss.set_title(f"mirror loss: {mean_loss:.4f}")
        self._loss_dot.set_xdata([x])
        self._loss_dot.set_ydata([y])
        self._loss_dot.set_color(
            HALF_FLUX_COLOR if self._picked is self._half_line else INTEGER_FLUX_COLOR
        )

    def _make_loss_timer(self) -> Any:
        canvas = getattr(self._figure, "canvas", None)
        if canvas is None or not hasattr(canvas, "new_timer"):
            return None
        try:
            timer = canvas.new_timer(interval=_LOSS_REFRESH_MS)
        except (NotImplementedError, AttributeError):
            return None
        timer.single_shot = True
        timer.add_callback(self._on_loss_timer)
        return timer

    def _schedule_loss_refresh(self) -> None:
        if (
            self._picked is None
            or self._loss_timer is None
            or self._loss_refresh_pending
        ):
            return
        self._loss_refresh_pending = True
        self._loss_timer.start()

    def _on_loss_timer(self) -> None:
        self._loss_refresh_pending = False
        if self._picked is None:
            return
        x = self.flux_half if self._picked is self._half_line else self.flux_int
        y0, y1 = self._ax_loss.get_ylim()
        self._update_loss_view(x, 0.5 * (y0 + y1))
        self._figure.canvas.draw_idle()

    def on_press(self, xdata: float | None) -> None:
        if xdata is None:
            return
        if self._picked is not None:
            self.clear_selection()
            return

        half_dist = abs(xdata - self.flux_half)
        int_dist = abs(xdata - self.flux_int)
        thresh = 3 * self._min_flux_dist
        if half_dist < int_dist and half_dist < thresh:
            self.pick_half()
        elif int_dist <= half_dist and int_dist < thresh:
            self.pick_integer()

    def on_move(self, xdata: float | None) -> None:
        role = self.selected_role
        if role is None or xdata is None:
            return
        candidate = move_line(
            self._state, role, float(xdata), min_distance=self._min_flux_dist
        )
        try:
            self._set_lines(candidate.flux_half, candidate.flux_int)
        except ValueError:
            # Keep the last valid preview if the pointer lands exactly on the other line.
            return
        self._schedule_loss_refresh()

    def on_release(self, xdata: float | None, ydata: float | None) -> None:
        if self._picked is None or xdata is None or ydata is None:
            return
        x = self.flux_half if self._picked is self._half_line else self.flux_int
        self._update_loss_view(x, float(ydata))

    def show_loss(self, role: FluxLineRole, x: float, y: float) -> None:
        """Refresh the selected line's loss after a framework commit."""
        if role not in ("half", "integer"):
            raise ValueError(f"unknown flux-line role: {role!r}")
        previous = self._picked
        self._picked = self._half_line if role == "half" else self._int_line
        try:
            self._update_loss_view(x, y)
        finally:
            self._picked = previous

    def set_conjugate(self, *, on: bool) -> None:
        self._state = replace(self._state, conjugate=bool(on))

    def pick_half(self) -> None:
        self._picked = self._half_line

    def pick_integer(self) -> None:
        self._picked = self._int_line

    def clear_selection(self) -> None:
        self._picked = None

    def show_state(self, state: FluxPickState) -> None:
        """Reconcile artists with committed state, abandoning any local preview."""
        if self._loss_timer is not None:
            self._loss_timer.stop()
        self._loss_refresh_pending = False
        self.clear_selection()
        if state.magnitude_only != self._state.magnitude_only:
            self._project(magnitude_only=state.magnitude_only)
        if state.align_signal != self._state.align_signal:
            self._compared = alignment_map(
                self._signals, state.align_signal, onetone=self._onetone
            )
        self._state = state
        self._apply_line_positions()
        center_y = 0.5 * (self._freqs[0] + self._freqs[-1])
        self.show_loss("half", self.flux_half, center_y)

    def set_magnitude_only(self, *, on: bool) -> None:
        self.clear_selection()
        self._state = replace(self._state, magnitude_only=bool(on))
        self._project(magnitude_only=bool(on))

    def set_align_signal(self, align_signal: AlignSignal) -> None:
        """Select what alignment compares and redraw the half line's mirror loss."""
        self.show_state(replace(self._state, align_signal=align_signal))

    def _project(self, *, magnitude_only: bool) -> None:
        """Recompute the displayed projection; redraw it unless OneTone."""
        self._real_signals = cast2real_and_norm(
            self._signals, use_phase=not magnitude_only
        )
        if not self._onetone:
            self._set_background_data(self._main_im, self._real_signals)
            self._main_im.autoscale()

    def swap(self) -> None:
        """Exchange line positions and clear selection; reject coincident lines."""
        self._set_lines(self.flux_int, self.flux_half)
        self.clear_selection()

    def apply_positions(self, flux_half: float, flux_int: float) -> None:
        """Set finite, distinct device-axis positions and refresh line and loss artists.

        Raise ValueError without changing the picker if the positions are invalid.
        """
        self._set_lines(float(flux_half), float(flux_int))
        self.clear_selection()
        center_y = 0.5 * (self._freqs[0] + self._freqs[-1])
        self._update_loss_view(self.flux_half, center_y)

    def _set_lines(self, half: float, integer: float) -> None:
        require_distinct_lines(half, integer)
        self._state = replace(self._state, flux_half=half, flux_int=integer)
        self._apply_line_positions()

    def auto_align(self) -> tuple[str, ...]:
        """Move each line to its symmetric position; return why any line stayed.

        Both lines align as align_spectrum describes. Raise ValueError, moving
        neither, if the moved line would coincide with the one that stays.
        """
        found = align_spectrum(
            self._signals,
            self._dev_values,
            self._state,
            onetone=self._onetone,
            text=self._inputs.position_text,
        )
        moved = found.apply_to(self._state)
        if moved != self._state:
            self.apply_positions(moved.flux_half, moved.flux_int)
        return found.failures
