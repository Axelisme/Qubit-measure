"""Search for readout settings with high g/e IQ separation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import sqrt
from typing import Any, ClassVar

import numpy as np
from matplotlib.artist import Artist
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from numpy.typing import NDArray
from zcu_tools.analysis.readout_search import ReadoutSearch
from zcu_tools.experiment import Experiment, RunSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    Readout,
    Reset,
    TimelineBuilder,
)
from zcu_tools.program.v2.read_axes import product_sums

from zcu_lab.v2.support.auto_search import (
    AutoSearchAnalysis,
    AutoSearchAxes,
    AutoSearchView,
    SearchConfirmation,
    auto_search_notes,
    draw_auto_search,
    initial_point,
    recorded_search_view,
    search_space,
)
from zcu_lab.v2.support.readout_tuning import resized_pulse_length

from .._stats import ReadoutStats
from . import data


def _snr(sums: NDArray[np.float64]) -> NDArray[np.float64]:
    value = snr_as_signal(sums, ge_axis=-2)
    return np.where(np.isfinite(value) & (value > 0), value, np.nan)


def _ln_sigma(reps: int) -> float:
    """Scale the per-point ln(SNR) noise bound from 500 shots per state."""
    return 0.086 * sqrt(500 / reps)


def _history_view(
    cfg: data.AutoOptCfg,
    result: data.AutoOptResult,
    *,
    batch: NDArray[np.float64] | None = None,
    measuring: NDArray[np.float64] | None = None,
) -> AutoSearchView:
    view = recorded_search_view(
        result,
        kind="ge_snr",
        space=search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa),
        scores=_snr(result.stats.readout.sums),
        confirmation=SearchConfirmation(
            None if result.confirm_stats is None else result.confirm_stats.readout.sums,
            _snr,
            _ln_sigma(cfg.confirm_reps),
        ),
        max_iterations=cfg.max_iterations,
    )
    return replace(
        view,
        batch=batch,
        measuring=measuring,
        finished=view.finished and measuring is None,
    )


def search_view(
    source: RunRecord[data.AutoOptCfg, data.AutoOptResult],
) -> AutoSearchView:
    """Return the final or stopped view from one RunRecord without taking data.

    Read the search bounds and reps from the saved cfg, and recover the linear
    SNR, endpoint, confirmation and model history from the result. Raise
    ValueError if the cfg is unavailable or a stored decision row is malformed.
    """
    if source.cfg is None:
        raise ValueError("Readout search analysis requires the saved configuration")
    return _history_view(source.cfg, source.result)


def _figure(plots: Plots, name: str) -> Callable[[AutoSearchView], None]:
    # Keep the dedicated colorbar and footer in place in both live and saved figures.
    layout = PlaceHolderLayoutEngine(adjust_compatible=True, colorbar_gridspec=False)
    fig, _ = plots.subplots(2, 2, num=name, figsize=(12, 9), dpi=150, layout=layout)
    top_left, top_right, bottom_left, bottom_right = fig.axes
    axes = AutoSearchAxes(
        top_left,
        bottom_left,
        bottom_right,
        top_right,
        fig.add_axes((0.9, 0.19, 0.015, 0.68)),
    )
    fig.subplots_adjust(
        left=0.075, right=0.85, bottom=0.14, top=0.87, wspace=0.28, hspace=0.36
    )
    score = "g/e IQ separation SNR"
    top_left.set(xlabel="Readout frequency (MHz)", ylabel="Readout gain (a.u.)")
    bottom_left.set(xlabel="Readout frequency (MHz)", ylabel="Readout length (µs)")
    bottom_right.set(xlabel="Readout gain (a.u.)", ylabel="Readout length (µs)")
    top_right.set(xlabel="Iteration (0 = coarse look)", ylabel=score)
    axes.colorbar.set_ylabel(score)
    fig.suptitle("Readout search", y=0.98)
    note = fig.text(0.5, 0.935, "", ha="center", fontsize=10)

    @plots.on_plot_thread
    def update(view: AutoSearchView) -> tuple[Artist, ...]:
        for previous in list(fig.legends):
            previous.remove()
        note.set_text(" · ".join(auto_search_notes(view)))
        handles = draw_auto_search(axes, view)
        if handles:
            fig.legend(
                handles=handles, loc="lower center", ncol=2, fontsize=10, frameon=False
            )
        return (fig,)

    return update


def _measure_length(
    cfg: data.AutoOptCfg,
    context: RunContext,
    points: NDArray[np.float64],
    *,
    reps: int,
    acquire_kwargs: dict[str, Any],
) -> NDArray[np.float64] | None:
    """Measure a frequency × gain grid at one ADC-window length, or one confirmation."""
    builder = TimelineBuilder(context.soccfg, reps=reps, relax_delay=cfg.relax_delay)
    nfreq, ngain = points.shape[:2]
    if (nfreq, ngain) == (1, 1):
        freq, gain = float(points[0, 0, 0]), float(points[0, 0, 1])
        buffer_shape = (2, 10)
    else:
        # The coarse frequency midpoint may be off-center, or coincide with a bound.
        freq = builder.add_table_sweep("freq", points[:, 0, 0].tolist())
        gain = builder.add_table_sweep("gain", points[0, :, 1].tolist())
        buffer_shape = (nfreq, ngain, 2, 10)
    window = float(points[0, 0, 2])
    builder.add_loop("ge", 2)
    if cfg.reset is not None:
        builder.emit(Reset("reset", cfg.reset))
    with builder.branch(by="ge", align_timeline=False) as cases, cases.case(1):
        builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
    builder.emit(
        Readout(
            "readout",
            cfg.readout,
            freq=freq,
            gain=gain,
            ro_length=window,
            length=resized_pulse_length(cfg.readout, window),
        )
    )
    program = builder.build()
    buffer = SignalBuffer(buffer_shape, dtype=np.float64)
    stopped = False

    def mark_stopped() -> None:
        nonlocal stopped
        stopped = True

    with Schedule(scope=context.scope) as sched:
        run_acquire_reduced(
            sched,
            program,
            context.soc,
            out=buffer,
            reducer=product_sums(program, ReadoutStats.axes),
            rounds=1,
            options=RunOptions(on_stop=mark_stopped),
            **acquire_kwargs,
        )
    return None if stopped else buffer.array


class AutoOptExp(Experiment[data.AutoOptResult, data.AutoOptCfg]):
    """Optimize frequency, signed gain and ADC window for g/e SNR."""

    RUN_SPEC: ClassVar[RunSpec[data.AutoOptResult, data.AutoOptCfg]] = (
        data.RO_AUTO_RUN_SPEC
    )

    def run(
        self,
        cfg: data.AutoOptCfg,
        *,
        context: RunContext,
        acquire_kwargs: dict[str, Any] | None = None,
    ) -> data.AutoOptResult:
        """Run each length as a hardware grid and measure the endpoint independently.

        Pass cfg for the pulse settings, bounds and shot counts, and context
        for the board, plots and cooperative stop scope. If cfg's initial
        coordinates are blank, the coarse look chooses the starting point.
        Prepare g/e with optional reset and the configured π pulse. Resize the
        RF pulse with the ADC window, preserving their original length difference.
        Forward native acquire_kwargs to run_acquire_reduced. Do not pass the
        reserved keys program, soc, reducer, rounds, options, progress,
        round_hook, or cancel_flag. Build and acquire failures propagate. On
        Stop, discard the interrupted length and keep finished programs and
        search decisions, even when only the acquisition child was stopped.
        """
        # 1. Set up the search and empty record for this run.
        space = search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa)
        search = ReadoutSearch(
            space,
            initial=initial_point(space, cfg.init_freq, cfg.init_gain, cfg.init_length),
            sigma=_ln_sigma(cfg.reps),
            max_iterations=cfg.max_iterations,
        )
        options = acquire_kwargs if acquire_kwargs is not None else {}
        result = data.AutoOptResult(
            freqs=np.empty(0),
            gains=np.empty(0),
            lengths=np.empty(0),
            iterations=np.empty(0, dtype=np.int64),
            stats=ReadoutStats(np.empty((0, 2, 10))),
            coarse=np.full(6, np.nan),
            rounds=np.empty((0, 24)),
        )
        # 2. Measure g/e grids and advance only after a full batch.
        update = _figure(context.plots, "measurement")
        while not search.result.finished and not context.scope.stop.is_set():
            result, stopped = _run_batch(cfg, context, search, result, update, options)
            if stopped:
                break

        # 3. Measure the endpoint independently and publish the resulting view.
        if (endpoint := search.result.endpoint) is not None:
            point = np.array(endpoint)
            result = _with_confirmation(cfg, context, result, point, update, options)
        update(_history_view(cfg, result))
        context.plots["measurement"].show()
        return result

    def analyze(
        self,
        source: RunRecord[data.AutoOptCfg, data.AutoOptResult],
        options: None,
        *,
        plots: Plots,
    ) -> AutoSearchAnalysis:
        """Draw the saved search on plots and return its operator-facing summary.

        Pass None for options. The source must include its Run cfg, otherwise
        raise ValueError. Return the endpoint (MHz, signed gain, µs), confirmed
        linear SNR and standard error if valid, counts and short labels. This
        does not take measurements or rerun the search.
        """
        # 1. Restore the saved view and draw its four panels.
        del options
        view = search_view(source)
        _figure(plots, "fit")(view)

        # 2. Report the endpoint, independent confirmation and search counts.
        score, se = view.confirmed if view.confirmed is not None else (None, None)
        return AutoSearchAnalysis(
            view.endpoint,
            score,
            se,
            len(view.rounds),
            len(view.points),
            auto_search_notes(view),
        )


def _run_batch(
    cfg: data.AutoOptCfg,
    context: RunContext,
    search: ReadoutSearch,
    result: data.AutoOptResult,
    update: Callable[[AutoSearchView], None],
    options: dict[str, Any],
) -> tuple[data.AutoOptResult, bool]:
    """Return the recorded batch data and whether acquisition was stopped."""
    batch = search.next_points()
    if batch is None:
        raise RuntimeError("Cannot measure a batch after the search finishes")
    before = search.result
    iteration = 0 if before.coarse is None else len(before.rounds) + 1
    start = len(result.points)
    for grid in batch.reshape(3, 3, -1, 3):
        if context.scope.stop.is_set():
            return result, True
        measuring = grid.reshape(-1, 3)
        update(_history_view(cfg, result, batch=batch, measuring=measuring))
        context.plots["measurement"].show()
        sums = _measure_length(
            cfg, context, grid, reps=cfg.reps, acquire_kwargs=options
        )
        if sums is None:
            return result, True
        result = replace(
            result,
            freqs=np.concatenate((result.freqs, measuring[:, 0])),
            gains=np.concatenate((result.gains, measuring[:, 1])),
            lengths=np.concatenate((result.lengths, measuring[:, 2])),
            iterations=np.concatenate(
                (result.iterations, np.full(len(measuring), iteration, dtype=np.int64))
            ),
            stats=ReadoutStats(
                np.concatenate((result.stats.sums, sums.reshape(-1, 2, 10)))
            ),
        )
    search.tell(np.log(_snr(result.stats.readout.sums[start:])))
    snapshot = search.result
    if snapshot.coarse is None:
        raise RuntimeError("A completed batch must have a coarse decision")
    return (
        replace(
            result,
            coarse=snapshot.coarse.as_row(),
            rounds=np.array([row.as_row() for row in snapshot.rounds]).reshape(-1, 24),
        ),
        False,
    )


def _with_confirmation(
    cfg: data.AutoOptCfg,
    context: RunContext,
    result: data.AutoOptResult,
    point: NDArray[np.float64],
    update: Callable[[AutoSearchView], None],
    options: dict[str, Any],
) -> data.AutoOptResult:
    pending = replace(
        result,
        confirm_freq=float(point[0]),
        confirm_gain=float(point[1]),
        confirm_length=float(point[2]),
        confirm_stats=ReadoutStats(np.full((2, 10), np.nan)),
    )
    if context.scope.stop.is_set():
        return pending
    update(_history_view(cfg, pending, measuring=point.reshape(1, 3)))
    sums = _measure_length(
        cfg,
        context,
        point.reshape(1, 1, 3),
        reps=cfg.confirm_reps,
        acquire_kwargs=options,
    )
    return (
        pending if sums is None else replace(pending, confirm_stats=ReadoutStats(sums))
    )
