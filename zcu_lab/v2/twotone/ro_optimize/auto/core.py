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
from zcu_tools.analysis.readout_search import CoarseLook, ReadoutSearch, SearchRound
from zcu_tools.experiment import Experiment, GroupedAxesSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.experiment.v2.utils.snr import snr_as_signal
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    IQ,
    Pulse,
    Readout,
    Reset,
    TimelineBuilder,
    shot_sums,
)

from zcu_lab.v2.support.auto_search import (
    AutoSearchAnalysis,
    AutoSearchAxes,
    AutoSearchView,
    auto_search_notes,
    draw_auto_search,
    initial_point,
    search_space,
)
from zcu_lab.v2.support.readout_tuning import resized_pulse_length

from .data import (
    DEFAULT_REPS,
    RO_AUTO_GROUPED_AXES_SPEC,
)
from .data import (
    AutoOptCfg as AutoOptCfg,
)
from .data import (
    AutoOptResult as AutoOptResult,
)


def _snr(sums: NDArray[np.float64]) -> NDArray[np.float64]:
    value = snr_as_signal(sums, ge_axis=-2)
    return np.where(np.isfinite(value) & (value > 0), value, np.nan)


def _ln_sigma(reps: int) -> float:
    return 0.086 * sqrt(DEFAULT_REPS / reps)


def _history_view(
    cfg: AutoOptCfg,
    result: AutoOptResult,
    *,
    batch: NDArray[np.float64] | None = None,
    measuring: NDArray[np.float64] | None = None,
) -> AutoSearchView:
    coarse = (
        None if np.isnan(result.coarse).all() else CoarseLook.from_row(result.coarse)
    )
    endpoint = None
    confirmed = None
    finished = coarse is not None and coarse.switched and coarse.best_window is None
    if result.confirm_point is not None and result.confirm_ge_sums is not None:
        f, g, t = result.confirm_point
        endpoint = (float(f), float(g), float(t))
        finished = not np.isnan(result.confirm_ge_sums).all()
        if finished:
            score = float(_snr(result.confirm_ge_sums))
            if np.isfinite(score):
                confirmed = (score, score * _ln_sigma(cfg.confirm_reps))
    return AutoSearchView(
        kind="ge_snr",
        space=search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa),
        points=result.points,
        iterations=result.iterations,
        scores=_snr(result.ge_sums),
        coarse=coarse,
        rounds=tuple(SearchRound.from_row(row) for row in result.rounds),
        endpoint=endpoint,
        confirmed=confirmed,
        batch=batch,
        measuring=measuring,
        finished=finished and measuring is None,
        max_iterations=cfg.max_iterations,
    )


def search_view(source: RunRecord[AutoOptCfg, AutoOptResult]) -> AutoSearchView:
    """Rebuild the final or stopped view from stored data; require the saved cfg."""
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
    fig.suptitle("Readout search · Resonator · IQ separation", y=0.98)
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
    cfg: AutoOptCfg,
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
    with Schedule(buffer, scope=context.scope) as sched:
        sched.run_acquire_summed(
            program,
            context.soc,
            reducer=shot_sums(program, [IQ("readout", order=3)]),
            rounds=1,
            **acquire_kwargs,
        )
        if sched.outcome.is_partial:
            return None
    return buffer.array


class AutoOptExp(Experiment[AutoOptResult, AutoOptCfg]):
    """Optimize frequency, signed gain and ADC window for g/e SNR."""

    AXES_SPEC: ClassVar[GroupedAxesSpec[AutoOptResult, AutoOptCfg]] = (
        RO_AUTO_GROUPED_AXES_SPEC
    )

    def run(
        self,
        cfg: AutoOptCfg,
        *,
        context: RunContext,
        acquire_kwargs: dict[str, Any] | None = None,
    ) -> AutoOptResult:
        """Run each length as a hardware grid and measure the endpoint independently.

        Pass the three initial form fields to the coarse look as the initial point.
        If all three are blank, the coarse look chooses the starting point.
        Prepare g/e with optional reset and the configured π pulse. Resize the
        RF pulse with the ADC window, preserving their original length difference.
        Forward acquire_kwargs to summed acquisition. Propagate build or acquire
        failures. On Stop, keep complete lengths and completed search decisions.
        """
        space = search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa)
        search = ReadoutSearch(
            space,
            initial=initial_point(space, cfg.init_freq, cfg.init_gain, cfg.init_length),
            sigma=_ln_sigma(cfg.reps),
            max_iterations=cfg.max_iterations,
        )
        options = acquire_kwargs if acquire_kwargs is not None else {}
        result = AutoOptResult(
            np.empty((0, 3)),
            np.empty(0, dtype=np.int64),
            np.empty((0, 2, 10)),
            None,
            None,
            np.full(6, np.nan),
            np.empty((0, 24)),
        )
        update = _figure(context.plots, "measurement")
        while not search.result.finished and not context.scope.stop.is_set():
            result = _run_batch(cfg, context, search, result, update, options)
        if (endpoint := search.result.endpoint) is not None:
            point = np.array(endpoint)
            result = _with_confirmation(cfg, context, result, point, update, options)
        update(_history_view(cfg, result))
        context.plots["measurement"].show()
        return result

    def analyze(
        self,
        source: RunRecord[AutoOptCfg, AutoOptResult],
        options: None,
        *,
        plots: Plots,
    ) -> AutoSearchAnalysis:
        """Plot the recorded search without replaying it; require its stored cfg."""
        del options
        view = search_view(source)
        _figure(plots, "fit")(view)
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
    cfg: AutoOptCfg,
    context: RunContext,
    search: ReadoutSearch,
    result: AutoOptResult,
    update: Callable[[AutoSearchView], None],
    options: dict[str, Any],
) -> AutoOptResult:
    batch = search.next_points()
    if batch is None:
        raise RuntimeError("Cannot measure a batch after the search finishes")
    before = search.result
    iteration = 0 if before.coarse is None else len(before.rounds) + 1
    start = len(result.points)
    for grid in batch.reshape(3, 3, -1, 3):
        if context.scope.stop.is_set():
            return result
        measuring = grid.reshape(-1, 3)
        update(_history_view(cfg, result, batch=batch, measuring=measuring))
        context.plots["measurement"].show()
        sums = _measure_length(
            cfg, context, grid, reps=cfg.reps, acquire_kwargs=options
        )
        if sums is None:
            return result
        result = AutoOptResult(
            points=np.concatenate((result.points, measuring)),
            iterations=np.concatenate(
                (result.iterations, np.full(len(measuring), iteration, dtype=np.int64))
            ),
            ge_sums=np.concatenate((result.ge_sums, sums.reshape(-1, 2, 10))),
            confirm_point=None,
            confirm_ge_sums=None,
            coarse=result.coarse,
            rounds=result.rounds,
        )
    search.tell(np.log(_snr(result.ge_sums[start:])))
    snapshot = search.result
    if snapshot.coarse is None:
        raise RuntimeError("A completed batch must have a coarse decision")
    return AutoOptResult(
        result.points,
        result.iterations,
        result.ge_sums,
        None,
        None,
        snapshot.coarse.as_row(),
        np.array([row.as_row() for row in snapshot.rounds]).reshape(-1, 24),
    )


def _with_confirmation(
    cfg: AutoOptCfg,
    context: RunContext,
    result: AutoOptResult,
    point: NDArray[np.float64],
    update: Callable[[AutoSearchView], None],
    options: dict[str, Any],
) -> AutoOptResult:
    pending = replace(
        result, confirm_point=point, confirm_ge_sums=np.full((2, 10), np.nan)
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
    return pending if sums is None else replace(pending, confirm_ge_sums=sums)
