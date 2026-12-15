"""Adapt published fluxdep state to the shared fit and selection plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.models import (
    SpectrumResult,
    fit_model_energies,
    transitions_with_freqs,
)
from zcu_tools.gui.app.fluxdep.state import (
    FitState,
    SearchSpectrumBackground,
    SpectrumEntry,
    spectrum_result_from_entry,
)
from zcu_tools.plotting.fluxdep.fit import (
    FitDisplay as OverlayDisplay,
)
from zcu_tools.plotting.fluxdep.fit import (
    derive_auto_limits,
    plot_model_lines,
    plot_spectrum_backgrounds,
    render_fit_figure,
)
from zcu_tools.plotting.fluxdep.palette import DROPPED_COLOR, KEPT_COLOR


@dataclass(frozen=True)
class FitDisplay(OverlayDisplay):
    """Overlay controls plus State's root-change reasons for the GUI title.

    stale_reasons is empty while the fit is fresh.
    """

    stale_reasons: tuple[str, ...] = ()


def render_selection_result(
    figure: Figure,
    spectrums: dict[str, SpectrumEntry],
    selected: Mapping[str, NDArray[np.bool_]],
    *,
    fit: FitState | None = None,
) -> None:
    """Draw published sampled points and per-spectrum masks, never live drafts.

    figure is caller-owned and cleared. Backgrounds use native normalization;
    selected maps each nonempty spectrum name to its published kept-point mask.
    Excluded points are gray crosses, kept points dots of the shared Kept
    colour, in flux/GHz.
    fit optionally supplies stored EJ/EC/EL and transition choices for J6 model
    curves, including stale or params-only results. Filter points have no residual
    markings. Empty collections produce empty axes. No State, draft or file changes.
    """
    figure.clear()
    ax = figure.add_subplot(111)
    backgrounds = _spectrum_results(spectrums)
    plot_spectrum_backgrounds(ax, backgrounds)
    for name, kept in selected.items():
        points = backgrounds[name]["points"]
        ax.scatter(
            points["fluxs"][~kept],
            points["freqs"][~kept],
            color=DROPPED_COLOR,
            marker="x",
            zorder=2,
        )
        ax.scatter(
            points["fluxs"][kept],
            points["freqs"][kept],
            color=KEPT_COLOR,
            s=12,
            zorder=3,
        )
    if fit is not None and fit.params is not None:
        xlim, _ = derive_auto_limits(
            backgrounds, np.empty(0), np.empty(0), fit.r_f, fit.sample_f
        )
        t_fluxs = _fit_flux_grid(xlim)
        energies = fit_model_energies(fit.params, t_fluxs, [fit.transitions])
        plot_model_lines(
            ax,
            t_fluxs,
            energies,
            transitions_with_freqs(fit.transitions, fit.r_f, fit.sample_f),
        )
    ax.set_xlabel("Flux")
    ax.set_ylabel("Frequency (GHz)")
    figure.tight_layout()


def format_stale_reasons(reasons: Sequence[str]) -> str:
    """One outdated-fit line, "Outdated: a; b", shared by the Show title and GUI.

    reasons are State's root-change descriptions in graph order, joined
    verbatim; an empty sequence means the stored fit is fresh and returns an
    empty string. Only the prefix is ASCII, chosen because the figure's default
    font has no CJK glyphs; a reason carrying a spectrum name keeps that name.
    """
    if not reasons:
        return ""
    return "Outdated: " + "; ".join(reasons)


def _fit_flux_grid(xlim: tuple[float, float]) -> NDArray[np.float64]:
    """Return the GUI's 1000-point model grid, using a unit span if collapsed."""
    flux_lo, flux_hi = xlim
    if flux_hi <= flux_lo:
        flux_lo, flux_hi = 0.0, 1.0
    return np.linspace(flux_lo, flux_hi, 1000)


def fit_backgrounds(
    fit: FitState,
    spectrums: Mapping[str, SpectrumEntry | SearchSpectrumBackground],
) -> Mapping[str, SpectrumEntry | SearchSpectrumBackground]:
    """Return the single background/calibration basis for fit visualization.

    A recorded search always uses its detached capture; a missing recorded frame
    raises RuntimeError rather than mixing current sources with recorded points.
    Without recorded search attribution, return the supplied live sources for
    pre-search auto limits and params-only display. Does not mutate either input.
    """
    if fit.result is None:
        return spectrums
    if fit.render_frame is None:
        raise RuntimeError("recorded search is missing its render frame")
    return fit.render_frame.spectrums


def _spectrum_results(
    spectrums: Mapping[str, SpectrumEntry | SearchSpectrumBackground],
) -> dict[str, SpectrumResult]:
    return {
        name: (
            entry.spectrum
            if isinstance(entry, SearchSpectrumBackground)
            else spectrum_result_from_entry(entry)
        )
        for name, entry in spectrums.items()
    }


def derive_fit_auto_limits(
    fit: FitState,
    spectrums: Mapping[str, SpectrumEntry | SearchSpectrumBackground],
    s_fluxs: NDArray[np.float64],
    s_freqs: NDArray[np.float64],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return normalized-flux/GHz limits on the fit's single visualization basis.

    Recorded search uses captured backgrounds and original search points, even
    when stale. Otherwise use supplied live backgrounds and selected flux/GHz
    points, including before any result. Missing recorded frame raises RuntimeError.
    Frequency references use the published fit inputs. No inputs are mutated.
    """
    backgrounds = _spectrum_results(fit_backgrounds(fit, spectrums))
    if fit.result is not None:
        s_fluxs, s_freqs = fit.result_fluxs, fit.result_freqs
    return derive_auto_limits(backgrounds, s_fluxs, s_freqs, fit.r_f, fit.sample_f)


def render_fit_result(
    figure: Figure,
    fit: FitState,
    spectrums: Mapping[str, SpectrumEntry | SearchSpectrumBackground],
    s_fluxs: NDArray[np.float64],
    s_freqs: NDArray[np.float64],
    display: FitDisplay,
) -> None:
    """Simulate and draw the current fitted Show overlay into figure.

    fit must contain EJ/EC/EL params in GHz; missing params raise ValueError.
    spectra supply live background/calibration only without a recorded search;
    recorded searches always use their detached capture. s_fluxs/s_freqs are paired normalized
    flux/GHz fit points. Limits and display options follow render_fit_figure.
    The simulation spans the displayed flux range. Does not mutate fit or spectra;
    only replaces figure contents. Recorded original coordinates and kernel
    attribution replace the provided live point cloud when quality exists.
    display.stale_reasons adds an explicit outdated title without discarding data.
    Native simulation/render failures propagate.
    """
    if fit.params is None:
        raise ValueError("fit params are required for rendering")
    if fit.result is not None:
        s_fluxs, s_freqs = fit.result_fluxs, fit.result_freqs
    spectrums = fit_backgrounds(fit, spectrums)
    backgrounds = _spectrum_results(spectrums)
    auto_x, _ = derive_auto_limits(backgrounds, s_fluxs, s_freqs, fit.r_f, fit.sample_f)

    display_transitions = (
        display.plot_transitions
        if display.plot_transitions is not None
        else fit.transitions
    )
    t_fluxs = _fit_flux_grid(display.xlim if display.xlim is not None else auto_x)
    energies = fit_model_energies(
        fit.params, t_fluxs, [fit.transitions, display_transitions]
    )
    title = (
        f"EJ/EC/EL = ({fit.params[0]:.2f}, {fit.params[1]:.2f}, {fit.params[2]:.2f})"
    )
    if display.stale_reasons:
        title += "\n" + format_stale_reasons(display.stale_reasons)
    device_axis = next(
        (name for name, entry in spectrums.items() if entry.aligned), None
    )
    render_fit_figure(
        figure,
        backgrounds,
        t_fluxs,
        energies,
        fit.transitions,
        s_fluxs,
        s_freqs,
        r_f=fit.r_f,
        sample_f=fit.sample_f,
        device_axis=device_axis,
        title=title,
        attribution=fit.result,
        display=display,
    )
