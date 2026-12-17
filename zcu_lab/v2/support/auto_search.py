"""Shared presentation and search bounds for the two readout auto experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, e, log, log10
from typing import TYPE_CHECKING, Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FuncFormatter, NullFormatter
from zcu_tools.analysis.readout_search import Point, ReadoutSearchSpace, RoundOutcome

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from numpy.typing import NDArray
    from zcu_tools.analysis.readout_search import CoarseLook, SearchRound
    from zcu_tools.program.v2 import RangeCfg

ScoreKind = Literal["chain_r2", "ge_snr"]
"""Select consecutive-read r² or g/e separation SNR wording."""

_SCORE_NAMES = {"chain_r2": "r²", "ge_snr": "SNR"}
_NO_ENDPOINT = {
    "chain_r2": "No endpoint: r² = 0 in every coarse window",
    "ge_snr": "No endpoint: SNR invalid in every coarse window",
}
_AXIS_NAMES = ("Frequency", "Gain", "Length")
_SLICE_VALUE_FORMATS = ("{:.3f} MHz", "{:.3g} a.u.", "{:.3g} µs")
_CMAP = colormaps["viridis"]
_INVALID_COLOR = "0.6"
_POSITION_COLOR = "tab:red"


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


@dataclass(frozen=True)
class AutoSearchView:
    """One moment of a readout search, for plotting and reporting.

    kind selects the score label. space gives the form bounds and linewidth.
    points has shape (n, 3) in MHz, signed gain, and µs. iterations has shape
    (n,), with 0 for the coarse look and positive numbers for local rounds.
    scores has shape (n,), with positive linear scores or nan for invalid
    measurements. These three arrays exclude the separate confirmation.
    coarse is absent until the coarse look completes. rounds contains the
    completed local rounds in order. endpoint and confirmed (linear score,
    one standard error) are None unless confirmed. finished is False while
    measuring and after a user stop. max_iterations is the requested cap.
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
    finished: bool
    max_iterations: int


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

    endpoint is the confirmed point (MHz, signed gain, µs), confirmed_score
    is its linear score, and confirmed_se is one standard error in score units.
    These three fields are None without confirmation. iterations counts completed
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
    if (
        view.finished
        and view.coarse is not None
        and view.coarse.best_window is None
        and view.coarse.switched
    ):
        notes.append(_NO_ENDPOINT[view.kind])
    return tuple(notes)


def _bound_notes(space: ReadoutSearchSpace, endpoint: Point) -> list[str]:
    notes = []
    for name, value, (lo, hi) in zip(
        _AXIS_NAMES, endpoint, (space.freq, space.gain, space.length), strict=True
    ):
        # The search snaps its physical coordinates exactly to sampled bounds.
        if value == hi:
            notes.append(f"{name} at upper bound")
        elif value == lo:
            notes.append(f"{name} at lower bound")
    return notes


def _termination_note(view: AutoSearchView) -> str | None:
    if not view.finished or not view.rounds:
        return None
    last = view.rounds[-1]
    if last.outcome == RoundOutcome.TOO_FEW and not _restarted_after_first_round(view):
        return f"Too few points at iteration {last.iteration}"
    if last.iteration == view.max_iterations and last.outcome != RoundOutcome.STOP:
        return "Max iterations reached"
    return None


def _restarted_after_first_round(view: AutoSearchView) -> bool:
    """Identify the too-few first round eligible to restart at the coarse winner."""
    return (
        len(view.rounds) == 1
        and view.coarse is not None
        and not view.coarse.switched
        and view.coarse.best_window is not None
    )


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
        name = _SCORE_NAMES[view.kind]
        score, se = view.confirmed
        parts.append(f"{name} {score:.3g} ± {se:.1g}")
    return " · ".join((*parts, *auto_search_notes(view)))


def draw_auto_search(axes: AutoSearchAxes, view: AutoSearchView) -> list[Artist]:
    """Redraw one moment on the five dedicated axes, preserving their axis labels.

    Draw the latest round's projections, the last accepted model, the search
    path, score history and shared colorbar. The gray row in score history marks
    invalid measurements and does not represent a score. Without any valid
    scores, the score axis and colorbar have no score ticks. Returns legend
    handles for the visible elements. The caller creates the figure and sets
    its title, axis labels and legend position. On a presented figure, call
    from the plot owner thread. Does not display, refresh, or create axes.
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

    position = view.endpoint
    path = _search_path(view.rounds, position)
    model = next(
        (
            rnd
            for rnd in reversed(view.rounds)
            if rnd.outcome not in (RoundOutcome.REJECTED, RoundOutcome.TOO_FEW)
        ),
        None,
    )
    norm = _score_norm(view)
    for ax, x, y, hidden in (
        (axes.freq_gain, 0, 1, 2),
        (axes.freq_length, 0, 2, 1),
        (axes.gain_length, 1, 2, 0),
    ):
        _draw_projection(ax, view, (x, y, hidden), path, model, norm)
    _draw_iterations(axes.iterations, view, norm)
    _draw_colorbar(axes.colorbar, norm)
    return _legend_handles(
        view, position, has_path=len(path) > 1, has_model=model is not None
    )


def _search_path(
    rounds: tuple[SearchRound, ...], position: Point | None
) -> list[Point]:
    """Connect the initial point and starts of fitted rounds to the current location."""
    if position is None:
        return []
    path = [rounds[0].start] if rounds else []
    path.extend(rnd.start for rnd in rounds[1:] if rnd.outcome != RoundOutcome.TOO_FEW)
    path.append(position)
    return path


def _score_norm(view: AutoSearchView) -> LogNorm | None:
    """Resolve the top factor of e of the observed score range, including confirmation."""
    valid_scores = view.scores[np.isfinite(view.scores)]
    top = float(valid_scores.max(initial=0.0))
    if view.confirmed is not None:
        top = max(top, view.confirmed[0])
    return LogNorm(top / e, top, clip=True) if top > 0 else None


def _draw_projection(
    ax: Axes,
    view: AutoSearchView,
    dimensions: tuple[int, int, int],
    path: list[Point],
    model: SearchRound | None,
    norm: LogNorm | None,
) -> None:
    x, y, hidden = dimensions
    position = path[-1] if path else None
    batch = view.iterations == len(view.rounds)
    points = view.points[batch]
    scores = view.scores[batch]
    alpha = _slice_opacity(points[:, hidden], position, hidden, view.space)
    colors = np.tile(to_rgba(_INVALID_COLOR), (len(points), 1))
    if norm is not None:
        valid = np.isfinite(scores)
        colors[valid] = _CMAP(norm(scores[valid]))
    colors[:, 3] = alpha
    order = np.argsort(alpha, kind="stable")
    # Gain is plotted in magnitude, with signed tick labels set below.
    points[:, 1] = abs(points[:, 1])
    ax.scatter(
        points[order, x],
        points[order, y],
        s=26,
        c=colors[order],
        edgecolors="none",
        zorder=2,
    )
    if position is not None:
        if model is not None and norm is not None:
            _draw_model(ax, view, model, position, dimensions, norm)
        nodes = np.array(path)
        nodes[:, 1] = abs(nodes[:, 1])
        if len(path) > 1:
            ax.plot(nodes[:, x], nodes[:, y], color="black", lw=1.3, zorder=4)
        ax.add_line(
            _position_marker([nodes[-1, x]], [nodes[-1, y]], finished=view.finished)
        )
        slice_value = _SLICE_VALUE_FORMATS[hidden].format(position[hidden])
        ax.set_title(f"{_AXIS_NAMES[hidden]} = {slice_value}", fontsize=10)
    ax.set(xscale="log" if x == 1 else "linear", yscale="log")
    ax.set_xlim(_projection_ticks(ax.xaxis, view.space, x))
    ax.set_ylim(_projection_ticks(ax.yaxis, view.space, y))
    ax.grid(False)


def _slice_opacity(
    values: NDArray[np.float64],
    position: Point | None,
    dimension: int,
    space: ReadoutSearchSpace,
) -> NDArray[np.float64]:
    if position is None:
        return np.ones_like(values)
    # Fade by one full-size search box half-width in the omitted coordinate.
    if dimension == 0:
        distance = (values - position[0]) / (0.14 * space.kappa)
    else:
        half_width = 0.14 if dimension == 1 else log(2)
        distance = (np.log(abs(values)) - log(abs(position[dimension]))) / half_width
    return np.maximum(0.08, np.exp(-0.5 * distance**2))


def _projection_ticks(
    axis: Axis, space: ReadoutSearchSpace, dimension: int
) -> tuple[float, float]:
    """Set ticks at the form bounds and three interior values, returning padded limits."""
    lo, hi = (space.freq, space.gain, space.length)[dimension]
    if dimension == 0:
        ticks = np.linspace(lo, hi, 5)
        padding = 0.03 * (hi - lo)
        decimals = max(1, ceil(-log10((hi - lo) / 4)))
        axis.set_ticks(ticks, [f"{tick:.{decimals}f}" for tick in ticks])
        return lo - padding, hi + padding

    magnitude = abs(lo), abs(hi)
    ticks = np.geomspace(*magnitude, 5)
    padding = (magnitude[1] / magnitude[0]) ** 0.03
    axis.set_ticks(ticks, _decimal_labels(-ticks if lo < 0 else ticks))
    axis.set_minor_formatter(NullFormatter())
    return magnitude[0] / padding, magnitude[1] * padding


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


def _draw_model(
    ax: Axes,
    view: AutoSearchView,
    model: SearchRound,
    position: Point,
    dimensions: tuple[int, int, int],
    norm: LogNorm,
) -> None:
    x, y, hidden = dimensions
    # The complete measured design contains each box edge, even at invalid scores.
    box = view.points[view.iterations == model.iteration]
    low, high = box.min(axis=0), box.max(axis=0)
    edges, centers = [], []
    for dimension in (x, y):
        if dimension == 0:
            edge = np.linspace(low[dimension], high[dimension], 201)
            center = (edge[:-1] + edge[1:]) / 2
        else:
            lo, hi = sorted((abs(low[dimension]), abs(high[dimension])))
            edge = np.geomspace(lo, hi, 201)
            center = np.sqrt(edge[:-1] * edge[1:])
        edges.append(edge)
        centers.append(center)
    a, b = np.meshgrid(*centers)
    points = np.empty((a.size, 3))
    points[:, x], points[:, y] = a.ravel(), b.ravel()
    if 1 in (x, y) and view.space.gain[0] < 0:
        points[:, 1] *= -1
    points[:, hidden] = np.clip(position[hidden], low[hidden], high[hidden])
    score = np.exp(model.predict(view.space, points)).reshape(a.shape)
    ax.pcolormesh(
        *edges,
        score,
        cmap=_CMAP,
        norm=norm,
        alpha=0.6,
        shading="flat",
        rasterized=True,
        zorder=1,
    )


def _draw_iterations(ax: Axes, view: AutoSearchView, norm: LogNorm | None) -> None:
    valid = np.isfinite(view.scores)
    # Deterministic jitter spreads coincident scores without moving them between columns.
    x = view.iterations + np.random.default_rng(0).uniform(-0.2, 0.2, len(view.scores))
    last = max(len(view.rounds), int(view.iterations.max(initial=0)))
    ticks = list(range(last + 1))
    labels = [str(k) for k in ticks]
    model_scores = [
        (
            rnd.iteration,
            float(np.exp(rnd.predict(view.space, np.array([rnd.start]))[0])),
        )
        for rnd in view.rounds
        if rnd.outcome != RoundOutcome.TOO_FEW
    ]
    if model_scores:
        ax.plot(*zip(*model_scores, strict=True), color="0.35", lw=1, zorder=3)
    if norm is not None:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.scatter(
            x[valid],
            view.scores[valid],
            c=view.scores[valid],
            cmap=_CMAP,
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
            color=_INVALID_COLOR,
            s=18,
            edgecolors="none",
            zorder=2,
        )
    if view.confirmed is not None:
        score, se = view.confirmed
        name = _SCORE_NAMES[view.kind]
        ax.errorbar(
            last + 1,
            score,
            yerr=se,
            fmt="*",
            color=_POSITION_COLOR,
            ms=14,
            capsize=3,
            zorder=4,
        )
        ticks.append(last + 1)
        labels.append("Confirm")
        ax.set_title(f"Confirmed {name} = {score:.3g} ± {se:.1g}", fontsize=10)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.32, ticks[-1] + 0.36)
    ax.grid(False)


def _draw_colorbar(ax: Axes, norm: LogNorm | None) -> None:
    # Paint on the dedicated axes without installing Colorbar's axes locators
    # and callbacks anew on every redraw.
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_xticks([])
    ax.grid(False)
    if norm is None:
        ax.set_frame_on(False)
        ax.set_yticks([])
        return
    assert norm.vmin is not None and norm.vmax is not None
    edges = np.geomspace(norm.vmin, norm.vmax, _CMAP.N + 1)
    scores = np.sqrt(edges[:-1] * edges[1:]).reshape(-1, 1)
    ax.pcolormesh([0, 1], edges, scores, cmap=_CMAP, norm=norm, shading="flat")
    ax.set(yscale="log", ylim=(norm.vmin, norm.vmax), xlim=(0, 1), frame_on=True)
    ticks = np.geomspace(norm.vmin, norm.vmax, 5)
    ax.set_yticks(ticks, _decimal_labels(ticks))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.add_patch(
        Polygon(
            [(0, 0), (0.5, -0.05), (1, 0)],
            transform=ax.transAxes,
            facecolor=_CMAP(0),
            edgecolor="black",
            clip_on=False,
        )
    )


def _position_marker(x: list[float], y: list[float], *, finished: bool) -> Line2D:
    if finished:
        return Line2D(
            x,
            y,
            marker="*",
            ls="none",
            ms=16,
            color=_POSITION_COLOR,
            mec="white",
            mew=0.8,
            zorder=5,
            clip_on=False,
            label="Endpoint (confirmed)",
        )
    return Line2D(
        x,
        y,
        marker="o",
        ls="none",
        ms=11,
        mfc="none",
        mec=_POSITION_COLOR,
        mew=2,
        zorder=5,
        clip_on=False,
        label="Current point",
    )


def _legend_handles(
    view: AutoSearchView,
    position: Point | None,
    *,
    has_path: bool,
    has_model: bool,
) -> list[Artist]:
    handles: list[Artist] = []
    batch = view.iterations == len(view.rounds)
    if np.any(batch):
        color = (
            _CMAP(0.7) if np.any(np.isfinite(view.scores[batch])) else _INVALID_COLOR
        )
        batch_name = "This iteration" if view.rounds else "Coarse look"
        if position is not None:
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
    if has_model and position is not None:
        handles.append(
            Patch(
                facecolor=_CMAP(0.85),
                alpha=0.6,
                label="Current model (same colour scale)",
            )
        )
    if has_path and position is not None:
        handles.append(Line2D([], [], color="black", lw=1.3, label="Search path"))
    if position is not None:
        handles.append(_position_marker([], [], finished=view.finished))
    return handles
