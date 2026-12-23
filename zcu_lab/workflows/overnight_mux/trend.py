"""Plot the recorded T1 and Echo lifetimes of each mux participant."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from math import isfinite, nan
from typing import TYPE_CHECKING

from matplotlib.dates import AutoDateLocator, DateFormatter
from matplotlib.figure import Figure
from zcu_tools.plotting.plots import Plots

if TYPE_CHECKING:
    from .workflow import OvernightMuxPoint, OvernightMuxQubit


def _trend_columns(
    qubits: Sequence[OvernightMuxQubit], member: str
) -> tuple[list[float | None], list[float | None], list[str | None]]:
    """Return lifetimes, errors, and missing-value reasons in round order."""
    if member == "t1":
        return (
            [qubit.t1_us for qubit in qubits],
            [qubit.t1_error_us for qubit in qubits],
            [qubit.t1_reason for qubit in qubits],
        )
    return (
        [qubit.t2_us for qubit in qubits],
        [qubit.t2_error_us for qubit in qubits],
        [qubit.t2_reason for qubit in qubits],
    )


def draw_overnight_mux_trend(
    plots: Plots, points: Sequence[OvernightMuxPoint], *, start_interval_s: float
) -> None:
    """Draw each qubit's accepted T1 and Echo as unconnected points.

    plots is the active env.plots, not finished/released. points is the
    workflow-ordered history, each with aware UTC actual_start and the same
    ordered participants. Lifetimes and their recorded fit errors are in
    microseconds. Missing errors leave points without bars; missing lifetimes
    leave only a vertical qubit diagnosis. Points, bars, and diagnoses share
    the qubit's legend color.
    start_interval_s is the finite positive plan interval in seconds; a single
    pair spans its actual start plus/minus that interval. UTC ticks show
    HH:MM:SS. Updates precede journal commit, do not fit data, and do not save
    a file. Invalid interval/timestamps raise ValueError; plotting errors
    propagate.
    """
    if not isfinite(start_interval_s) or start_interval_s <= 0:
        raise ValueError("Overnight mux trend interval must be finite and positive")
    times: list[datetime] = []
    for point in points:
        actual = point.actual_start
        if actual is None or actual.utcoffset() != timedelta(0):
            raise ValueError("Overnight mux trend requires aware UTC actual_start")
        times.append(actual)
    if "overnight_mux_trend" not in plots:
        plots.subplots(nrows=2, ncols=1, sharex=True, num="overnight_mux_trend")

    figure = plots["overnight_mux_trend"]

    @plots.on_plot_thread
    def draw(_payload: None) -> tuple[Figure]:
        figure.clear()
        axes = figure.subplots(2, 1, sharex=True, squeeze=False)[:, 0]
        for axis, member in zip(axes, ("t1", "t2"), strict=True):
            for index, first in enumerate(points[0].qubits if points else ()):
                qubits = [point.qubits[index] for point in points]
                values, errors, reasons = _trend_columns(qubits, member)
                markers, _, _ = axis.errorbar(
                    times,
                    [nan if value is None else value for value in values],
                    yerr=[nan if error is None else error for error in errors],
                    fmt="o",
                    capsize=3,
                ).lines
                markers.set_label(first.name)
                for time, value, reason in zip(times, values, reasons, strict=True):
                    if value is None:
                        axis.text(
                            time,
                            0.02,
                            f"{first.name}: {reason or 'missing'}",
                            color=markers.get_color(),
                            transform=axis.get_xaxis_transform(),
                            rotation=90,
                            va="bottom",
                        )
            axis.set_ylabel("T1 (µs)" if member == "t1" else "T2 Echo (µs)")
            if points:
                axis.legend(loc="upper left", bbox_to_anchor=(1, 1))
        if times:
            # All-rejected traces contain only NaN, so Matplotlib otherwise
            # discards their dates and falls back to the epoch instead.
            interval = (
                timedelta(seconds=start_interval_s)
                if len(points) == 1
                else (max(times) - min(times)) * 0.05
            )
            axes[-1].set_xlim(min(times) - interval, max(times) + interval)
        axes[-1].xaxis.set_major_locator(AutoDateLocator(tz="UTC"))
        axes[-1].xaxis.set_major_formatter(DateFormatter("%H:%M:%S", tz="UTC"))
        axes[-1].set_xlabel("Actual start (UTC)")

        return (figure,)

    draw(None)
    figure.show()
