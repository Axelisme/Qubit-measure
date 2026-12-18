"""Readout-chain result-box precision and transition artists."""

from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredText
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain import FittedValue, ReadoutChainStatus
from zcu_tools.analysis.readout_chain_pulsed import PulsedChainFit


def _display(value: Decimal) -> str:
    return format(value, "f" if -4 <= value.adjusted() <= 5 or not value else "e")


def _significant_place(value: Decimal, digits: int) -> int:
    place = value.adjusted() - digits + 1
    rounded = value.quantize(Decimal(1).scaleb(place))
    # A carry can move the last significant digit to a coarser place.
    return rounded.adjusted() - digits + 1


def format_chain_scalar(value: float) -> str:
    """Display a finite result without an error to three significant digits."""
    number = Decimal(str(value))
    if not number:
        return "0"
    return _display(number.quantize(Decimal(1).scaleb(_significant_place(number, 3))))


def format_chain_value(estimate: float, stderr: float, unit: str = "") -> str:
    """Display a finite estimate and nonnegative finite standard error as value ± error.

    Pass quantities in the displayed unit, including percent if unit is "%".
    Round both to the last of the estimate's three significant digits. If the
    error dominates, take its three-digit place instead. Keep at least two
    significant digits of a nonzero estimate without adding digits to the
    error. Small errors can round to zero.
    Use scientific notation outside adjusted exponents −4 to 5. This is only
    display text; retain the original values for writeback and recipes.
    """
    value, error = Decimal(str(estimate)), Decimal(str(stderr))
    if error > abs(value):
        error_place = _significant_place(error, 3)
        value_place = (
            min(error_place, _significant_place(value, 2)) if value else error_place
        )
    else:
        value_place = error_place = _significant_place(value, 3) if value else 0
    rounded = value.quantize(Decimal(1).scaleb(value_place))
    display_value = _display(rounded if rounded else abs(rounded))
    display_error = _display(error.quantize(Decimal(1).scaleb(error_place)))
    suffix = f" {unit}" if unit else ""
    return f"{display_value} ± {display_error}{suffix}"


def chain_status_text(status: ReadoutChainStatus, *, converged: bool) -> str:
    """Describe the reported state count and append a suffix on nonconvergence."""
    text = {
        ReadoutChainStatus.TWO_STATE: "Two-state fit (f not detected)",
        ReadoutChainStatus.THREE_STATE: "Three-state fit (f detected)",
    }[status]
    return text if converged else f"{text}; not converged"


def chain_diagnostic_lines(
    status_text: str, j_per_dof: float, f_visibility: float | None
) -> list[str]:
    """Build the result-box diagnostics after the primary results.

    Pass the model status text, dimensionless residual per degree of freedom,
    and f distance in noise widths (None for two states).
    """
    lines = [f"Status: {status_text}", f"J/dof = {format_chain_scalar(j_per_dof)}"]
    if f_visibility is not None:
        lines.append(f"f visibility V = {format_chain_scalar(f_visibility)}")
    return lines


def draw_chain_transitions(
    ax: Axes,
    coordinates: NDArray[np.float64],
    probabilities: NDArray[np.float64],
    stderr: NDArray[np.float64],
    curve_coordinates: NDArray[np.float64],
    curve: NDArray[np.float64],
) -> list[ErrorbarContainer]:
    """Draw one initial state's probabilities with errors and a fitted curve.

    Probabilities and stderr are (points, states); curve is (grid points,
    states). Columns are g, e and optionally f. Pass matching 1-D coordinates.
    Return the errorbar artists in state order, labeled P(g), P(e), P(f) by
    default. The caller owns axis labels, limits, legend and presentation.
    """
    colors = ("tab:blue", "tab:red", "tab:green")
    handles = []
    for end in range(probabilities.shape[1]):
        color = colors[end]
        handles.append(
            ax.errorbar(
                coordinates,
                probabilities[:, end],
                yerr=stderr[:, end],
                fmt="o",
                ms=4.5,
                color=color,
                alpha=0.35,
                label=f"P({'gef'[end]})",
            )
        )
        ax.plot(curve_coordinates, curve[:, end], color=color, zorder=3)
    return handles


def draw_rabi_markers(ax: Axes, pi: FittedValue, pi2: FittedValue) -> list[Line2D]:
    """Mark π and π/2 with lines and ±1 standard-error bands.

    Pass estimates and standard errors in the axes' x unit. Return the two
    labeled lines for the legend. Leave x limits to Matplotlib autoscaling.
    """
    color = "0.25"
    handles = []
    for pulse, label, linestyle in ((pi, "π", "--"), (pi2, "π/2", ":")):
        handles.append(
            ax.axvline(pulse.estimate, color=color, ls=linestyle, label=label)
        )
        ax.axvspan(
            pulse.estimate - pulse.stderr,
            pulse.estimate + pulse.stderr,
            color=color,
            alpha=0.2,
        )
    return handles


def place_chain_result_box(ax: Axes, lines: Sequence[str]) -> AnchoredText:
    """Add formatted text lines in a box outside the axes at the top right.

    Draw one line per string and return the attached box so the caller can
    customize it. Use constrained layout to make room for the box.
    """
    note = AnchoredText(
        "\n".join(lines),
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        bbox_transform=ax.transAxes,
        prop={"size": 10},
        borderpad=0,
    )
    note.patch.set(facecolor="white", edgecolor="0.8")
    ax.add_artist(note)
    return note


def place_chain_legend(
    ax: Axes, handles: Sequence[Artist | tuple[Artist, ...]]
) -> Legend:
    """Add and return a legend outside the axes at the bottom right.

    Pass labeled handles in display order. Use constrained layout to make
    room for the legend. The caller decides which artists to include.
    """
    return ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(1.01, 0),
        borderaxespad=0,
    )


def draw_pulsed_chain_fit(
    ax: Axes,
    fit: PulsedChainFit,
    result_lines: Sequence[str],
    *,
    marker_handles: Sequence[Line2D] = (),
) -> None:
    """Optionally draw the g-origin fit and diagnostics on a constrained-layout axes.

    Set the experiment title and x label on ax. Pass the fit and formatted
    result lines, followed in the box by shared diagnostics. Include any
    already drawn Rabi marker lines in the legend via marker_handles.
    A core can instead compose its own layout with draw_chain_transitions,
    draw_rabi_markers, place_chain_result_box and place_chain_legend.
    """
    plot = fit.plot
    handles = draw_chain_transitions(
        ax,
        plot.axis,
        plot.probabilities,
        plot.stderr,
        plot.line_axis,
        plot.curve,
    )
    for end, artist in zip("gef", handles, strict=False):
        artist.set_label(f"g → {end}")
    ax.set(ylabel="Transition probability", ylim=(-0.05, 1.05))
    status = chain_status_text(fit.status, converged=fit.converged)
    diagnostics = chain_diagnostic_lines(status, fit.j_per_dof, fit.f_visibility)
    place_chain_result_box(ax, (*result_lines, *diagnostics))
    model = Line2D([], [], color="0.3", label="Model fit")
    place_chain_legend(ax, [*handles, model, *marker_handles])
