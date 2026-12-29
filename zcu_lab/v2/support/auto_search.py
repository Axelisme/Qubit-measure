"""Shared presentation and search bounds for the two readout auto experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, e, log, log10
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator
from zcu_tools.analysis.readout_search import (
    CoarseLook,
    Point,
    ReadoutSearchSpace,
    RoundOutcome,
    RoundStopReason,
    SearchRound,
    nominal_box_half_widths,
    round_stop_reason,
)

from zcu_lab.v2.support.readout_tuning import ReadoutAxis, format_bound_note

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from numpy.typing import NDArray
    from zcu_tools.program.v2 import RangeCfg

ScoreKind = Literal["chain_r2", "ge_snr"]
"""Select consecutive-read r² or g/e separation SNR wording."""


def search_space(
    freq: RangeCfg, gain: RangeCfg, length: RangeCfg, kappa: float
) -> ReadoutSearchSpace:
    """Convert MHz, signed gain, and µs endpoints to search order.

    Sort frequency and length by value and gain by magnitude. Pass resonator
    linewidth in MHz. ReadoutSearchSpace raises ValueError for invalid bounds
    (including equal ends) or linewidth. Call from cfg validation before Run.
    """
    gain_lo, gain_hi = sorted((gain.start, gain.stop), key=abs)
    return ReadoutSearchSpace(
        freq=(min(freq.start, freq.stop), max(freq.start, freq.stop)),
        gain=(gain_lo, gain_hi),
        length=(min(length.start, length.stop), max(length.start, length.stop)),
        kappa=kappa,
    )


def initial_point(
    space: ReadoutSearchSpace,
    freq: float | None,
    gain: float | None,
    length: float | None,
) -> Point | None:
    """Return the start in MHz, signed gain and µs, or None when all are blank.

    Raise ValueError if only some values are set or any lies outside its range.
    Call from cfg validation before Run.
    """
    if freq is None and gain is None and length is None:
        return None
    if freq is None or gain is None or length is None:
        raise ValueError("Fill in all three initial values or leave all three blank.")
    point = (freq, gain, length)
    for name, value, bounds in zip(
        ("Frequency", "Gain", "Length"),
        point,
        (space.freq, space.gain, space.length),
        strict=True,
    ):
        lower, upper = sorted(bounds)
        if not lower <= value <= upper:
            raise ValueError(
                f"Initial {name.lower()} {value:.10g} is outside the "
                f"{name.lower()} range {lower:.10g}–{upper:.10g}"
            )
    return point


@dataclass(frozen=True)
class AutoSearchView:
    """One moment of a readout search, for plotting and reporting.

    kind selects the score label. space gives the form bounds and linewidth.
    points has shape (n, 3) in MHz, signed gain, and µs. iterations has shape
    (n,), with 0 for the coarse look and positive numbers for local rounds.
    scores has shape (n,), with positive linear scores or nan for invalid
    measurements. These three arrays exclude the separate confirmation.
    Include every design point, even with an invalid score, for each round
    whose model can be drawn. A partial active round's unmeasured points
    belong in batch only.
    coarse is absent until the coarse look completes. rounds contains the
    completed local rounds in order. endpoint is the search's endpoint in MHz,
    signed gain and µs, once the search concludes with one. confirmed holds its
    positive linear score and standard error after a valid confirmation. If
    finished is True and endpoint is present but confirmed is None, confirmation
    was invalid.

    batch has shape (b, 3) and contains the entire active coarse or round
    design, including lengths not yet measured. Use None outside those batches.
    measuring has shape (m, 3) and contains only the running program's points
    at one length, or the single endpoint during confirmation. Use None when
    not measuring. finished is False during measurement and after a user stop;
    False with measuring=None means stopped. max_iterations is the requested
    local round cap.
    """

    kind: ScoreKind
    space: ReadoutSearchSpace
    points: NDArray[np.float64]
    iterations: NDArray[np.int64]
    scores: NDArray[np.float64]
    coarse: CoarseLook | None
    rounds: tuple[SearchRound, ...]
    endpoint: Point | None
    confirmed: tuple[float, float] | None
    batch: NDArray[np.float64] | None
    measuring: NDArray[np.float64] | None
    finished: bool
    max_iterations: int


class SearchSettings(Protocol):
    """Search bounds (MHz, signed gain, µs), linewidth (MHz) and local round cap."""

    freq: RangeCfg
    gain: RangeCfg
    length: RangeCfg
    kappa: float
    max_iterations: int


class RecordedSearch(Protocol):
    """The common history fields of the two auto results.

    iterations are (n,) with 0 for coarse points. coarse is a CoarseLook
    row (6,), all NaN until complete. rounds are SearchRound rows (k, 24)
    in completed-round order. confirm_point is the endpoint (3,) in MHz,
    signed gain and µs, or None.
    """

    @property
    def iterations(self) -> NDArray[np.int64]: ...
    @property
    def coarse(self) -> NDArray[np.float64]: ...
    @property
    def rounds(self) -> NDArray[np.float64]: ...
    @property
    def confirm_point(self) -> NDArray[np.float64] | None: ...


@dataclass(frozen=True)
class SearchConfirmation:
    """Endpoint sums, the experiment's scorer, and ln-score standard error.

    sums is None without an endpoint, all NaN until acquisition completes,
    or the acquired sums. score_sums returns the scalar positive linear score
    or NaN for an invalid score. ln_sigma is the standard error of the log
    score at the configured confirmation count.
    """

    sums: NDArray[np.float64] | None
    score_sums: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    ln_sigma: float


def recorded_search_view(
    record: RecordedSearch,
    *,
    cfg: SearchSettings,
    kind: ScoreKind,
    points: NDArray[np.float64],
    scores: NDArray[np.float64],
    confirmation: SearchConfirmation,
) -> AutoSearchView:
    """Decode a saved search or a live prefix without replaying it.

    Supply the original Run configuration and score kind. Pass points
    as (n, 3) rows of MHz, signed gain and µs, and linear scores as (n,)
    in the same order (NaN for invalid points). The confirmation sums
    and endpoint must both be present or both absent. Invalid bounds or
    malformed decision rows raise ValueError. Return a view with batch and
    measuring unset; a live caller can add its active program separately.
    """
    coarse = (
        None if np.isnan(record.coarse).all() else CoarseLook.from_row(record.coarse)
    )
    endpoint = None
    confirmed = None
    finished = coarse is not None and coarse.switched and coarse.best_window is None
    if record.confirm_point is not None and confirmation.sums is not None:
        freq, gain, length = record.confirm_point
        endpoint = (float(freq), float(gain), float(length))
        finished = not np.isnan(confirmation.sums).all()
        if finished:
            score = float(confirmation.score_sums(confirmation.sums))
            if np.isfinite(score):
                confirmed = (score, score * confirmation.ln_sigma)
    return AutoSearchView(
        kind=kind,
        space=search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa),
        points=points,
        iterations=record.iterations,
        scores=scores,
        coarse=coarse,
        rounds=tuple(SearchRound.from_row(row) for row in record.rounds),
        endpoint=endpoint,
        confirmed=confirmed,
        batch=None,
        measuring=None,
        finished=finished,
        max_iterations=cfg.max_iterations,
    )


@dataclass(frozen=True)
class AutoSearchAxes:
    """Five caller-owned axes for one figure, with no data shared between them.

    freq_gain is the upper-left projection, freq_length the lower-left,
    gain_length the lower-right and iterations the upper-right score history.
    colorbar is the dedicated right-side axes for the shared score scale.
    """

    freq_gain: Axes
    freq_length: Axes
    gain_length: Axes
    iterations: Axes
    colorbar: Axes


@dataclass(frozen=True)
class AutoSearchAnalysis:
    """Shared analysis result for the frontends and recipe report.

    endpoint is the search's endpoint (MHz, signed gain, µs), or None if it
    found no endpoint or stopped before one. confirmed_score is its linear
    score, and confirmed_se is one standard error in score units. Both are
    None without a valid confirmation. iterations counts completed
    local rounds and points counts all search measurements, including invalid
    points but excluding confirmation. notes holds the ordered short labels.
    """

    endpoint: Point | None
    confirmed_score: float | None
    confirmed_se: float | None
    iterations: int
    points: int
    notes: tuple[str, ...]


def auto_search_notes(view: AutoSearchView) -> tuple[str, ...]:
    """Return short labels in bound, termination, no-endpoint order.

    Gain bounds follow the plot's magnitude order, including for negative gain.
    """
    notes = _bound_notes(view.space, view.endpoint) if view.endpoint is not None else []
    if termination := _termination_note(view):
        notes.append(termination)
    if not view.finished and view.measuring is None:
        if view.coarse is None:
            stopped_at = 0
        elif view.endpoint is not None:
            stopped_at = len(view.rounds)
        else:
            stopped_at = len(view.rounds) + 1
        notes.append(f"Stopped by user at iteration {stopped_at}")
    if (
        view.finished
        and view.coarse is not None
        and view.coarse.best_window is None
        and view.coarse.switched
    ):
        notes.append(
            {
                "chain_r2": "No endpoint: r² = 0 in every coarse window",
                "ge_snr": "No endpoint: SNR invalid in every coarse window",
            }[view.kind]
        )
    return tuple(notes)


def _bound_notes(space: ReadoutSearchSpace, endpoint: Point) -> list[str]:
    notes = []
    axes: tuple[ReadoutAxis, ...] = ("Frequency", "Gain", "Length")
    for name, value, (lo, hi) in zip(
        axes, endpoint, (space.freq, space.gain, space.length), strict=True
    ):
        # Transforming or loading a boundary point can shift its last few bits.
        tolerance = 1e-9 * abs(hi - lo)
        if abs(value - hi) <= tolerance:
            notes.append(format_bound_note(name, "upper"))
        elif abs(value - lo) <= tolerance:
            notes.append(format_bound_note(name, "lower"))
    return notes


def _termination_note(view: AutoSearchView) -> str | None:
    if view.endpoint is None or not view.rounds:
        return None
    last = view.rounds[-1]
    reason = round_stop_reason(view.coarse, last, view.max_iterations)
    if reason == RoundStopReason.TOO_FEW_POINTS:
        return f"Too few points at iteration {last.iteration}"
    if reason == RoundStopReason.MAX_ITERATIONS:
        return "Max iterations reached"
    return None


def auto_search_summary(view: AutoSearchView) -> str:
    """Format search counts, the confirmed score ± standard error, and short labels.

    Separate the sections with a middle dot. Count all measured search points,
    including invalid points, but not the independent confirmation.
    """
    points = len(view.points)
    if not view.rounds and view.endpoint is None and not np.any(view.iterations > 0):
        counts = f"Coarse look only, {points} points"
    else:
        counts = (
            f"{len(view.rounds)} of {view.max_iterations} iterations, {points} points"
        )
    parts = [counts]
    if view.confirmed is not None:
        name = {"chain_r2": "r²", "ge_snr": "SNR"}[view.kind]
        score, se = view.confirmed
        parts.append(f"{name} {score:.3g} ± {se:.1g}")
    elif view.finished and view.endpoint is not None:
        parts.append("confirmation invalid")
    return " · ".join((*parts, *auto_search_notes(view)))


def auto_search_summary_lines(
    view: AutoSearchView, *, reps: int, confirm_reps: int
) -> tuple[str, str]:
    """Return the search summary and a settings line with counts from the saved cfg.

    reps and confirm_reps are blocks per point for r², or shots per state for SNR.
    These are configured counts, not the number of completed acquisitions.
    """
    return (
        auto_search_summary(view),
        f"Reps: {reps} · Confirm reps: {confirm_reps}",
    )


def draw_auto_search(axes: AutoSearchAxes, view: AutoSearchView) -> list[Artist]:
    """Redraw one moment on the five dedicated axes, preserving their axis labels.

    Pass the complete measured design for each model in view.points. Draw
    the active program and measured points of the selected batch, the last
    accepted model, the path through box centers, the finished endpoint,
    score history and shared colorbar. The gray row in score history marks
    invalid measurements and does not represent a score. Without any valid
    scores, the score axis and colorbar have no score ticks, and the colorbar
    label is hidden. A later redraw with a score scale restores the label.
    Returns legend handles for the visible elements. The caller creates the
    figure and sets its title, axis labels and legend position. On a presented
    figure, call from the plot owner thread. Does not display, refresh, or
    create axes.
    """
    for ax in (
        axes.freq_gain,
        axes.freq_length,
        axes.gain_length,
        axes.iterations,
        axes.colorbar,
    ):
        xlabel, ylabel = ax.get_xlabel(), ax.get_ylabel()
        ax.clear()
        ax.set(xlabel=xlabel, ylabel=ylabel)

    frame = _projection_frame(view)
    model = next(
        (
            rnd
            for rnd in reversed(view.rounds)
            if rnd.outcome not in (RoundOutcome.REJECTED, RoundOutcome.TOO_FEW)
        ),
        None,
    )
    panels = (
        (axes.freq_gain, (0, 1, 2)),
        (axes.freq_length, (0, 2, 1)),
        (axes.gain_length, (1, 2, 0)),
    )
    slices = []
    for ax, (x, y, hidden) in panels:
        ax.set(xscale="log" if x == 1 else "linear", yscale="log")
        ax.set_xlim(_projection_ticks(ax.xaxis, view.space, x, frame.extent))
        ax.set_ylim(_projection_ticks(ax.yaxis, view.space, y, frame.extent))
        ax.grid(False)
        slices.append(
            _model_slice(ax, view, model, frame.slice_at, (x, y, hidden))
            if model is not None and frame.slice_at is not None
            else None
        )

    norm, has_under = _score_norm(
        view.scores[view.iterations == frame.iteration], slices
    )
    for (ax, dimensions), surface in zip(panels, slices, strict=True):
        _draw_projection(ax, view, dimensions, frame, surface, norm)
    history = _history_model_scores(view)
    _draw_iterations(axes.iterations, view, frame.iteration, norm, history)
    history_scores = np.concatenate(
        (
            view.scores[np.isfinite(view.scores)],
            [score for _, score in history],
            [] if view.confirmed is None else [view.confirmed[0]],
        )
    )
    _draw_colorbar(axes.colorbar, norm, history_scores, has_under=has_under)
    return _legend_handles(view, frame, has_model=norm is not None and any(slices))


@dataclass(frozen=True)
class _ProjectionFrame:
    """Selected batch, slice, path and zoom extent in physical coordinates."""

    iteration: int
    slice_at: Point | None
    path: tuple[Point, ...]
    extent: NDArray[np.float64] | None


def _projection_frame(view: AutoSearchView) -> _ProjectionFrame:
    path = [rnd.center for rnd in view.rounds if rnd.outcome != RoundOutcome.TOO_FEW]
    iteration = len(view.rounds)
    slice_at = view.rounds[-1].center if view.rounds else None
    if view.finished and view.endpoint is not None:
        slice_at = view.endpoint
        path.append(view.endpoint)
    elif view.batch is not None and view.coarse is not None:
        iteration += 1
        slice_at = _batch_center(view.batch)
        path.append(slice_at)
    if iteration == 0:
        return _ProjectionFrame(iteration, slice_at, tuple(path), None)

    batch = (
        view.batch
        if view.batch is not None
        else view.points[view.iterations == iteration]
    )
    visible_nodes = list(path)
    # A confirmation star can be outside the last box after a rejected trial.
    if view.measuring is not None and view.endpoint is not None:
        visible_nodes.append(view.endpoint)
    extent = np.concatenate((batch, np.asarray(visible_nodes).reshape(-1, 3)))
    return _ProjectionFrame(iteration, slice_at, tuple(path), extent)


def _batch_center(points: NDArray[np.float64]) -> Point:
    """Recover the live box center from its complete design before it has a round record.

    The design includes both ends of each axis. Frequency is linear; gain
    magnitude and length are logarithmic, so their centers are geometric means.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    return (
        float(lo[0] + (hi[0] - lo[0]) / 2),
        float(np.copysign(np.exp((log(abs(lo[1])) + log(abs(hi[1]))) / 2), lo[1])),
        float(np.exp((log(lo[2]) + log(hi[2])) / 2)),
    )


@dataclass(frozen=True)
class _ModelSlice:
    """Mesh edges and linear scores of the model area visible in one projection."""

    x_edges: NDArray[np.float64]
    y_edges: NDArray[np.float64]
    scores: NDArray[np.float64]


def _score_norm(
    batch_scores: NDArray[np.float64], slices: Sequence[_ModelSlice | None]
) -> tuple[LogNorm | None, bool]:
    """Return the projections' shared scale and whether it clips any of their scores."""
    shown = np.concatenate(
        (batch_scores, *(s.scores.ravel() for s in slices if s is not None))
    )
    valid = shown[np.isfinite(shown) & (shown > 0)]
    if not valid.size:
        return None, False
    bottom, top = float(valid.min()), float(valid.max())
    lower = top / e if bottom == top else max(bottom, top / e)
    return LogNorm(lower, top, clip=True), bottom < lower


def _draw_projection(
    ax: Axes,
    view: AutoSearchView,
    dimensions: tuple[int, int, int],
    frame: _ProjectionFrame,
    surface: _ModelSlice | None,
    norm: LogNorm | None,
) -> None:
    x, y, hidden = dimensions
    batch = view.iterations == frame.iteration
    points = view.points[batch]
    if points.size:
        alpha = _slice_opacity(points[:, hidden], frame.slice_at, hidden, view.space)
        _draw_measured(ax, _plot_columns(points, x, y), view.scores[batch], alpha, norm)
    if view.measuring is not None and view.measuring.size:
        ax.add_line(
            _star_marker(
                *_plot_columns(view.measuring, x, y), "Being measured now", size=10
            )
        )
    if frame.slice_at is not None:
        if surface is not None and norm is not None:
            ax.pcolormesh(
                surface.x_edges,
                surface.y_edges,
                surface.scores,
                cmap="viridis",
                norm=norm,
                alpha=0.6,
                shading="flat",
                rasterized=True,
                zorder=1,
            )
        axis, fmt = (
            ("Frequency", "{:.3f} MHz"),
            ("Gain", "{:.3g} a.u."),
            ("Length", "{:.3g} µs"),
        )[hidden]
        ax.set_title(f"{axis} = {fmt.format(frame.slice_at[hidden])}", fontsize=10)
    if len(frame.path) > 1:
        ax.plot(
            *_plot_columns(np.asarray(frame.path), x, y),
            color="black",
            lw=1.3,
            zorder=4,
        )
    if view.finished and view.endpoint is not None:
        xx, yy = _plot_columns(np.array([view.endpoint]), x, y)
        ax.add_line(_star_marker(xx, yy, _endpoint_label(view), size=16))


def _plot_columns(
    points: NDArray[np.float64], x: int, y: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project points to axes that display gain in magnitude with signed ticks."""
    return abs(points[:, x]) if x == 1 else points[:, x], abs(
        points[:, y]
    ) if y == 1 else points[:, y]


def _draw_measured(
    ax: Axes,
    columns: tuple[NDArray[np.float64], NDArray[np.float64]],
    scores: NDArray[np.float64],
    alpha: NDArray[np.float64],
    norm: LogNorm | None,
) -> None:
    colors = np.tile(to_rgba("0.6"), (len(scores), 1))
    if norm is not None:
        valid = np.isfinite(scores)
        colors[valid] = colormaps["viridis"](norm(scores[valid]))
    colors[:, 3] = alpha
    order = np.argsort(alpha, kind="stable")
    x, y = columns
    ax.scatter(x[order], y[order], s=26, c=colors[order], edgecolors="none", zorder=2)


def _slice_opacity(
    values: NDArray[np.float64],
    slice_at: Point | None,
    dimension: int,
    space: ReadoutSearchSpace,
) -> NDArray[np.float64]:
    if slice_at is None:
        return np.ones_like(values)
    # Fade by one full-size search box half-width in the omitted coordinate.
    half_width = nominal_box_half_widths(space)[dimension]
    if dimension == 0:
        distance = (values - slice_at[0]) / half_width
    else:
        distance = (np.log(abs(values)) - log(abs(slice_at[dimension]))) / half_width
    return np.maximum(0.08, np.exp(-0.5 * distance**2))


def _projection_ticks(
    axis: Axis,
    space: ReadoutSearchSpace,
    dimension: int,
    extent: NDArray[np.float64] | None,
) -> tuple[float, float]:
    """Set ticks and return limits padded in linear frequency or logarithmic magnitude.

    The coarse look shows the form bounds with 3% padding. Local rounds zoom
    around the whole design and path, padding by 15% up to the form bounds.
    At a form bound, leave another 3% of the visible span beyond the bound
    so the frame does not clip the markers there. Ticks stay inside the form.
    """
    start, stop = (space.freq, space.gain, space.length)[dimension]
    logarithmic = dimension != 0
    form_lo, form_hi = (
        (log(abs(start)), log(abs(stop))) if logarithmic else (start, stop)
    )
    if extent is None:
        lo, hi = form_lo, form_hi
        padding = 0.03 * (hi - lo)
        limits = lo - padding, hi + padding
    else:
        values = (
            np.log(abs(extent[:, dimension])) if logarithmic else extent[:, dimension]
        )
        pad = 0.15 * float(np.ptp(values))
        lo = max(form_lo, float(values.min()) - pad)
        hi = min(form_hi, float(values.max()) + pad)
        outer_padding = 0.03 * (hi - lo)
        limits = (
            lo - outer_padding if lo == form_lo else lo,
            hi + outer_padding if hi == form_hi else hi,
        )

    if logarithmic:
        lower, upper = np.exp(limits)
        ticks = np.unique(
            np.clip(np.exp(np.linspace(lo, hi, 5)), abs(start), abs(stop))
        )
        axis.set_ticks(ticks, _decimal_labels(-ticks if start < 0 else ticks))
        axis.set_minor_locator(NullLocator())
        return float(lower), float(upper)

    ticks = np.unique(np.linspace(lo, hi, 5))
    decimals = max(1 if extent is None else 2, ceil(-log10((hi - lo) / 4)))
    axis.set_ticks(ticks, [f"{tick:.{decimals}f}" for tick in ticks])
    return limits


def _decimal_labels(values: NDArray[np.float64]) -> list[str]:
    """Use decimal ticks, retaining enough significant digits to distinguish them."""
    for digits in range(2, 16):
        labels = [
            np.format_float_positional(
                value, precision=digits, unique=False, fractional=False, trim="-"
            )
            for value in values
        ]
        if len(set(labels)) == len(labels):
            return labels
    return [np.format_float_positional(value, trim="-") for value in values]


def _model_slice(
    ax: Axes,
    view: AutoSearchView,
    model: SearchRound,
    slice_at: Point,
    dimensions: tuple[int, int, int],
) -> _ModelSlice | None:
    """Sample the accepted model only where its box intersects the viewport."""
    x, y, hidden = dimensions
    # The complete measured design contains each box edge, even at invalid scores.
    box = view.points[view.iterations == model.iteration]
    low, high = box.min(axis=0), box.max(axis=0)
    edges, centers = [], []
    for dimension, (left, right) in zip(
        (x, y), (ax.get_xlim(), ax.get_ylim()), strict=True
    ):
        lo, hi = low[dimension], high[dimension]
        if dimension == 1:
            lo, hi = sorted((abs(lo), abs(hi)))
        lo, hi = max(lo, left), min(hi, right)
        if hi <= lo:
            return None
        if dimension == 0:
            edge = np.linspace(lo, hi, 201)
            center = (edge[:-1] + edge[1:]) / 2
        else:
            edge = np.geomspace(lo, hi, 201)
            center = np.sqrt(edge[:-1] * edge[1:])
        edges.append(edge)
        centers.append(center)
    a, b = np.meshgrid(*centers)
    points = np.empty((a.size, 3))
    points[:, x], points[:, y] = a.ravel(), b.ravel()
    if 1 in (x, y) and view.space.gain[0] < 0:
        points[:, 1] *= -1
    points[:, hidden] = np.clip(slice_at[hidden], low[hidden], high[hidden])
    score = np.exp(model.predict(view.space, points)).reshape(a.shape)
    return _ModelSlice(edges[0], edges[1], score)


def _history_model_scores(view: AutoSearchView) -> list[tuple[int, float]]:
    """Evaluate the history line at each fitted round's start point."""
    return [
        (
            rnd.iteration,
            float(np.exp(rnd.predict(view.space, np.array([rnd.start]))[0])),
        )
        for rnd in view.rounds
        if rnd.outcome != RoundOutcome.TOO_FEW
    ]


def _draw_iterations(
    ax: Axes,
    view: AutoSearchView,
    projection_iteration: int,
    norm: LogNorm | None,
    model_scores: list[tuple[int, float]],
) -> None:
    valid = np.isfinite(view.scores)
    # Deterministic jitter spreads coincident scores without moving them between columns.
    x = view.iterations + np.random.default_rng(0).uniform(-0.2, 0.2, len(view.scores))
    last = max(projection_iteration, int(view.iterations.max(initial=0)))
    ticks = list(range(last + 1))
    labels = [str(k) for k in ticks]
    if model_scores:
        ax.plot(*zip(*model_scores, strict=True), color="0.35", lw=1, zorder=3)
    if valid.any() or model_scores or view.confirmed is not None:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        cmap = colormaps["viridis"]
        ax.scatter(
            x[valid],
            view.scores[valid],
            c=view.scores[valid] if norm is not None else [cmap(0)],
            cmap=cmap if norm is not None else None,
            norm=norm,
            s=18,
            edgecolors="none",
            zorder=2,
        )
    else:
        ax.set_yticks([])
        ax.set_ylim(-0.05, 0.95)
    if np.any(~valid):
        # This row is a display location only, not a measured score.
        floor = float(view.scores[valid].min()) * 0.7 if valid.any() else 0.0
        ax.scatter(
            x[~valid],
            np.full(np.count_nonzero(~valid), floor),
            color="0.6",
            s=18,
            edgecolors="none",
            zorder=2,
        )
    if view.confirmed is not None:
        score, se = view.confirmed
        ax.errorbar(
            last + 1,
            score,
            yerr=se,
            fmt="*",
            color="tab:red",
            ms=14,
            capsize=3,
            zorder=4,
        )
        ticks.append(last + 1)
        labels.append("Confirm")
    ax.set_title(_iteration_title(view, valid), fontsize=10)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.32, ticks[-1] + 0.36)
    ax.grid(False)


def _iteration_title(view: AutoSearchView, valid: NDArray[np.bool_]) -> str:
    """Report confirmation when finished, otherwise the best measured search point."""
    name = {"chain_r2": "r²", "ge_snr": "SNR"}[view.kind]
    if view.confirmed is not None:
        score, se = view.confirmed
        return f"Confirmed {name} = {score:.3g} ± {se:.1g}"
    if view.finished:
        return "Confirmation invalid" if view.endpoint is not None else ""
    if not valid.any():
        return ""
    best = int(np.nanargmax(view.scores))
    freq, gain, length = view.points[best]
    coordinates = f"{freq:.3f} MHz, {gain:.3g} a.u., {length:.3g} µs"
    return f"Best so far {name} = {view.scores[best]:.3f}\n{coordinates}"


def _draw_colorbar(
    ax: Axes,
    norm: LogNorm | None,
    history_scores: NDArray[np.float64],
    *,
    has_under: bool,
) -> None:
    # Paint on the dedicated axes without installing Colorbar's axes locators
    # and callbacks anew on every redraw.
    ax.yaxis.set_label_position("right")
    ax.yaxis.label.set_visible(norm is not None)
    ax.yaxis.tick_right()
    ax.set_xticks([])
    ax.grid(False)
    if norm is None:
        ax.set_frame_on(False)
        ax.set_yticks([])
        return
    assert norm.vmin is not None and norm.vmax is not None
    cmap = colormaps["viridis"]
    edges = np.unique(np.geomspace(norm.vmin, norm.vmax, cmap.N + 1))
    scores = np.exp((np.log(edges[:-1]) + np.log(edges[1:])) / 2).reshape(-1, 1)
    ax.pcolormesh([0, 1], edges, scores, cmap=cmap, norm=norm, shading="flat")
    ax.set(yscale="log", ylim=(norm.vmin, norm.vmax), xlim=(0, 1), frame_on=True)
    ticks = np.unique(np.geomspace(norm.vmin, norm.vmax, 5))
    ax.set_yticks(ticks, _decimal_labels(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    for extends, base, tip in (
        (has_under or np.any(history_scores < norm.vmin), 0.0, -0.05),
        (np.any(history_scores > norm.vmax), 1.0, 1.05),
    ):
        if extends:
            ax.add_patch(
                Polygon(
                    [(0, base), (0.5, tip), (1, base)],
                    transform=ax.transAxes,
                    facecolor=cmap(base),
                    edgecolor="black",
                    clip_on=False,
                )
            )


def _endpoint_label(view: AutoSearchView) -> str:
    return "Endpoint (confirmed)" if view.confirmed is not None else "Endpoint"


def _star_marker(
    x: Sequence[float] | NDArray[np.float64],
    y: Sequence[float] | NDArray[np.float64],
    label: str,
    *,
    size: float,
) -> Line2D:
    return Line2D(
        x,
        y,
        marker="*",
        ls="none",
        ms=size,
        color="tab:red",
        mec="white",
        mew=0.8,
        zorder=5,
        clip_on=False,
        label=label,
    )


def _legend_handles(
    view: AutoSearchView,
    frame: _ProjectionFrame,
    *,
    has_model: bool,
) -> list[Artist]:
    cmap = colormaps["viridis"]
    handles: list[Artist] = []
    batch = view.iterations == frame.iteration
    if np.any(batch):
        color = cmap(0.7) if np.any(np.isfinite(view.scores[batch])) else "0.6"
        batch_name = "Measured in this iteration" if frame.iteration else "Coarse look"
        if frame.slice_at is not None:
            batch_name += " (faded: far from slice)"
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc=color,
                mec="none",
                label=batch_name,
            )
        )
    if has_model and frame.slice_at is not None:
        handles.append(
            Patch(
                facecolor=cmap(0.85),
                alpha=0.6,
                label="Latest model",
            )
        )
    if len(frame.path) > 1:
        handles.append(Line2D([], [], color="black", lw=1.3, label="Search path"))
    if view.measuring is not None and view.measuring.size:
        handles.append(_star_marker([], [], "Being measured now", size=10))
    if view.finished and view.endpoint is not None:
        handles.append(_star_marker([], [], _endpoint_label(view), size=16))
    return handles
