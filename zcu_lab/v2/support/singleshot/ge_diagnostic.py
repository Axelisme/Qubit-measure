"""Draw the panels of a GE fit diagnostic on caller-owned axes."""

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.container import BarContainer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from numpy.typing import NDArray
from zcu_tools.experiment.utils.single_shot.ge import (
    GEFit,
    PreparationHistogram,
    PreparedIQ,
    RatioEstimate,
    plot_ge_iq_density,
)


def ge_fit_summary(fit: GEFit) -> str:
    """Return two figure-title lines: readout length / T1, then SNR and joint fit quality.

    Values carry their standard error, a user-fixed ratio stands alone, and
    anything the data cannot estimate reads "unavailable". Two ratios separated
    by a slash belong to the g and e preparations.
    """
    ratios = fit.preparation_length_ratios or (fit.joint_length_ratio,)
    labels = [_ratio_label(ratio) for ratio in ratios]
    if any(labels):
        values = " / ".join(label or "unavailable" for label in labels)
        length = rf"Readout length = {values} $T_1$"
    else:
        length = "Readout length: unavailable"

    error = fit.snr_standard_error
    snr = f"{fit.snr:.3g} ± " + ("unavailable" if error is None else f"{error:.3g}")
    joint = fit.fit_quality["joint"]
    if joint.r2 is not None:
        quality = f"R² {joint.r2:.3g}"
    elif joint.normalized_residual_rms is not None:
        quality = f"normalized RMS {joint.normalized_residual_rms:.3g}"
    else:
        quality = "R² unavailable"
    return f"{length}\nFitted SNR = {snr} · Joint {quality}"


def _ratio_label(ratio: RatioEstimate) -> str | None:
    if ratio.fixed:
        return f"{ratio.value:.3g}"
    if ratio.standard_error is None:
        return None
    return f"{ratio.value:.3g} ± {ratio.standard_error:.3g}"


def plot_ge_fit_centers(ax: Axes, signals: PreparedIQ, fit: GEFit) -> None:
    """Draw the unrotated IQ density of both preparations with the fitted centers.

    signals are the shots passed to the fit. Sets title, labels, legend and an
    axes locator that keeps the legend clear of the data at any figure size. Call
    once per axes, after creating the layout and before showing the figure.
    """
    plot_ge_iq_density(ax, signals[0], signals[1])
    ax.scatter([], [], marker="s", color="b", label="g prep")
    ax.scatter([], [], marker="s", color="r", label="e prep")
    centers = (fit.g_center, fit.e_center)
    center_size, center_stroke = 26, 1.5
    ax.scatter(
        [z.real for z in centers],
        [z.imag for z in centers],
        color=["navy", "darkred"],
        marker="x",
        s=center_size,
        linewidths=center_stroke,
        label="Fitted centers",
    )
    ax.set_xlabel("I (a.u.)", fontsize=10)
    ax.set_ylabel("Q (a.u.)", fontsize=10)
    ax.set_title("Raw IQ with fitted g/e centers", fontsize=10)
    ax.tick_params(labelsize=10)
    legend = ax.legend(
        loc="upper center",
        ncols=3,
        fontsize=10,
        handlelength=1,
        handletextpad=0.35,
        columnspacing=0.8,
        borderpad=0.25,
        frameon=False,
    )
    ax.grid(False)
    _reserve_raw_iq_legend_space(
        ax,
        legend,
        max(z.imag for z in centers),
        (math.sqrt(center_size) + center_stroke) / 2,
    )


def _reserve_raw_iq_legend_space(
    ax: Axes, legend: Legend, center_top: float, center_radius_pt: float
) -> None:
    i_min, i_max = ax.get_xlim()
    q_min, data_top = ax.get_ylim()
    i_span = i_max - i_min
    q_max = data_top + 0.14 * (data_top - q_min)
    ax.set_ylim(q_min, q_max)
    legend.set_in_layout(
        False
    )  # This artist belongs inside the axes, not in its margins.
    fig = ax.get_figure(root=False)
    assert fig is not None
    i_view, q_view = (i_min, i_max), (q_min, q_max)

    def reserve_space(_: object, renderer: RendererBase) -> Bbox:
        nonlocal i_view, q_view
        # A caller's explicit view (including zoom) takes precedence.
        position = ax.get_position(original=True)
        if ax.get_xlim() != i_view or ax.get_ylim() != q_view:
            return position
        # Measure the subplot slot before Matplotlib applies equal aspect.
        slot = position.transformed(fig.transSubfigure)
        box = legend.get_window_extent(renderer)
        px_per_pt = float(np.asarray(renderer.points_to_pixels(1.0)).item())
        pad = legend.borderaxespad * legend.prop.get_size_in_points() * px_per_pt
        above_data = box.height + pad + px_per_pt
        above_center = above_data + center_radius_pt * px_per_pt
        if slot.width < box.width or slot.height <= above_center:
            return position  # A physically smaller slot cannot fit the legend at this font size.

        # Adding Q headroom to a height-limited box changes pixels per unit in
        # both directions. Solve for the scale before expanding either limit.
        scale = min(
            slot.width / i_span,
            slot.height / (q_max - q_min),
            (slot.height - above_data) / (data_top - q_min),
        )
        if center_top > q_min:
            scale = min(scale, (slot.height - above_center) / (center_top - q_min))
        i_extra = 0.0
        if i_span * scale < box.width:
            padded_width = min(box.width + 2 * pad, slot.width)
            i_extra = (padded_width / scale - i_span) / 2
        upper_q = max(
            q_max, data_top + above_data / scale, center_top + above_center / scale
        )
        if i_view != (i_min - i_extra, i_max + i_extra):
            i_view = ax.set_xlim(i_min - i_extra, i_max + i_extra, emit=False)
        if q_view != (q_min, upper_q):
            q_view = ax.set_ylim(q_min, upper_q, emit=False)
        return position

    ax.set_axes_locator(reserve_space)


def plot_ge_fit_histograms(
    combined: Axes, ground: Axes, excited: Axes, fit: GEFit, *, logscale: bool
) -> None:
    """Draw the projected histograms and models: both preparations, then g and e alone.

    ground and excited also split the model into its g and e components and show
    where the data exceed it. Titles give assignment and populations. The dashed
    line is the threshold. Headroom above the bars holds each legend. The caller
    owns the figure title and layout.
    """
    histogram = fit.histogram
    edges = histogram.bins
    xs = 0.5 * (edges[:-1] + edges[1:])
    bars: list[BarContainer] = []
    for ax, prep, color, data in (
        (ground, "g", "b", histogram.ground),
        (excited, "e", "r", histogram.excited),
    ):
        bars.append(
            _plot_bars(combined, edges, data.observed, color, f"{prep} prep measured")
        )
        measured = _plot_bars(ax, edges, data.observed, color, "Measured")
        # A zero readout length has no decay, so the ideal total is the fit itself.
        decays = fit.joint_length_ratio.value != 0.0
        lines = _plot_model(ax, xs, data, prepared_ground=prep == "g", decays=decays)
        _legend_above(ax, [measured, *lines])
    (g_fit,) = combined.plot(
        xs, histogram.ground.fitted, "b-", label="g prep total fit"
    )
    (e_fit,) = combined.plot(
        xs, histogram.excited.fitted, "r-", label="e prep total fit"
    )
    g_bars, e_bars = bars
    # Each preparation's bars and fit share a legend column.
    _legend_above(combined, [g_bars, g_fit, e_bars, e_fit])

    combined.set_ylabel("Fraction per bin", fontsize=10)
    combined.set_title(
        f"Prepared assignment: {fit.fidelity:.1%}\nIdeal model: {fit.ideal_fidelity:.1%}",
        fontsize=10,
    )
    for ax, prep, (pg, pe) in (
        (ground, "g", fit.populations[0]),
        (excited, "e", fit.populations[1]),
    ):
        remainder = max(0.0, 1 - pg - pe)
        ax.set_title(
            f"{prep} prep · g {pg:.1%} · e {pe:.1%} · remainder {remainder:.1%}",
            fontsize=10,
        )

    observed = np.array([histogram.ground.observed, histogram.excited.observed])
    for ax in (combined, ground, excited):
        ax.axvline(fit.threshold, color="0.2", linestyle="--")
        # Reserve headroom for the legends: either state can be on the left, so
        # no corner stays empty.
        if logscale:
            low, high = observed.min() + 1e-4, 1.5 * observed.max()
            ax.set_yscale("log")
            ax.set_ylim(low, high * (high / low) ** 0.28)
        else:
            ax.set_ylim(0, 1.28 * ax.get_ylim()[1])
        ax.tick_params(labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=2))
        ax.set_xlabel("Projected I (a.u.)", fontsize=10)


def _plot_bars(
    ax: Axes,
    bins: NDArray[np.float64],
    fractions: NDArray[np.float64],
    color: str,
    label: str,
) -> BarContainer:
    _, _, bars = ax.hist(
        0.5 * (bins[:-1] + bins[1:]),
        bins=bins.tolist(),
        weights=fractions,
        color=color,
        alpha=0.5,
        edgecolor="none",
        linewidth=0,
    )
    assert isinstance(bars, BarContainer)
    # Name the container so the legend key represents all its bars.
    bars.set_label(label)
    return bars


def _plot_model(
    ax: Axes,
    xs: NDArray[np.float64],
    data: PreparationHistogram,
    *,
    prepared_ground: bool,
    decays: bool,
) -> list[Line2D]:
    """Draw one preparation's total fit, its components and the positive residual."""
    ground, excited = data.ground_component, data.excited_component
    lines = ax.plot(xs, data.fitted, "k-", label="Total fit")
    if decays:
        lines += ax.plot(xs, ground + excited, "k--", alpha=0.5, label="Ideal total")
    # The prepared state comes first as a solid line, the other one dashed.
    components = [(ground, "b", "g component"), (excited, "r", "e component")]
    if not prepared_ground:
        components.reverse()
    for (values, color, label), dash in zip(components, ("-", "--"), strict=True):
        lines += ax.plot(xs, values, f"{color}{dash}", alpha=0.4, label=label)
    residual = np.clip(data.observed - data.fitted, 0.0, None)
    lines += ax.plot(xs, residual, "g--", alpha=0.5, label="Positive residual")
    return lines


def _legend_above(ax: Axes, handles: list[BarContainer | Line2D]) -> None:
    ax.legend(
        handles=handles,
        loc="upper center",
        ncols=2 if len(handles) <= 4 else 3,
        fontsize=10,
        handlelength=1.2,
        columnspacing=0.9,
        labelspacing=0.2,
        borderpad=0.3,
        borderaxespad=0.35,
        handletextpad=0.4,
    )
