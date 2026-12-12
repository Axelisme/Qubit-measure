"""Public figure contract for the fluxdep fit overlay."""

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.models import SpectrumResult, TransitionDict
from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    ParamBounds,
    SearchQuality,
    TransitionResidual,
)
from zcu_tools.plotting.fluxdep import fit


def _spectrum(
    fluxs: NDArray[np.float64],
    *,
    kind: str | None,
    offset: float = 0.0,
    period: float = 1.0,
) -> SpectrumResult:
    dev_values = (fluxs - offset) * period
    result = SpectrumResult(
        offset=offset,
        period=period,
        device="bias",
        unit="mA",
        spectrum={
            "dev_values": dev_values,
            "fluxs": fluxs,
            "freqs": np.array([1.0, 2.0, 3.0]),
            "signals": np.full((fluxs.size, 3), 2j),
        },
        points={"dev_values": np.empty(0), "fluxs": np.empty(0), "freqs": np.empty(0)},
    )
    if kind is not None:
        result["type"] = kind
    return result


def _attribution(
    fluxs: NDArray[np.float64], freqs: NDArray[np.float64]
) -> DatabaseSearchResult:
    return DatabaseSearchResult(
        params=(3.0, 0.8, 0.5),
        best_distance=0.25,
        best_scale=1.0,
        best_index=0,
        entry_results=np.array([[0.25, 1.0]]),
        entry_params=np.array([[3.0, 0.8, 0.5]]),
        fluxs=fluxs,
        freqs=freqs,
        predicted_freqs=np.array([2.0, 1.25, 1.5, 2.0]),
        bounds=ParamBounds(EJ=(2, 4), EC=(0.5, 1), EL=(0.1, 1)),
        transition_indices=np.array([1, 0, 0, 1]),
        residuals=np.array([0.0, 0.0, 0.0, 1.0]),
        outlier_mask=np.array([False, False, False, True]),
        quality=SearchQuality(
            mean=0.25,
            outliers=1,
            outlier_threshold=0.75,
            per_transition=(
                TransitionResidual("transitions 0-1", 2, 0.0, 0.0),
                TransitionResidual("transitions 0-2", 2, 0.5, 1.0),
            ),
        ),
    )


def test_render_fit_figure_draws_processed_spectra_attribution_and_device_axis() -> (
    None
):
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    t_fluxs = np.array([0.25, 0.5, 0.75])
    point_fluxs = np.array([0.3, 0.5, 0.65, 0.7])
    point_freqs = np.array([2.0, 1.25, 1.5, 3.0])

    fit.render_fit_figure(
        figure,
        {
            "one": _spectrum(t_fluxs, kind="OneTone"),
            "two": _spectrum(t_fluxs, kind="TwoTone", offset=0.25, period=4.0),
            "legacy": _spectrum(t_fluxs, kind=None),
        },
        t_fluxs,
        np.array([[0.0, 1.0, 2.0], [0.0, 1.25, 2.0], [0.0, 1.5, 2.0]]),
        {"transitions": [(0, 1), (0, 2)]},
        point_fluxs,
        point_freqs,
        device_axis="two",
        attribution=_attribution(point_fluxs, point_freqs),
    )
    canvas.draw()

    (ax,) = figure.axes
    meshes = [artist for artist in ax.collections if isinstance(artist, QuadMesh)]
    assert len(meshes) == 3
    # A constant nonzero magnitude survives OneTone smoothing; phase centering
    # in TwoTone removes it, including when the type attribute is absent.
    for mesh, expected in zip(meshes, [2.0, 0.0, 0.0], strict=True):
        cells = mesh.get_array()
        assert cells is not None
        np.testing.assert_allclose(cells, expected)
    first, second = ax.lines
    np.testing.assert_array_equal(first.get_xdata(), t_fluxs)
    np.testing.assert_array_equal(first.get_ydata(), [1.0, 1.25, 1.5])
    np.testing.assert_array_equal(second.get_ydata(), [2.0, 2.0, 2.0])
    first_color = to_rgba(first.get_color())
    second_color = to_rgba(second.get_color())
    assert first_color != second_color

    filled, hollow = (
        artist for artist in ax.collections if isinstance(artist, PathCollection)
    )
    np.testing.assert_allclose(
        np.asarray(filled.get_offsets()), [[0.3, 2.0], [0.5, 1.25], [0.65, 1.5]]
    )
    np.testing.assert_allclose(
        np.asarray(filled.get_facecolor())[:, :3],
        [second_color[:3], first_color[:3], first_color[:3]],
    )
    np.testing.assert_allclose(np.asarray(hollow.get_offsets()), [[0.7, 3.0]])
    assert not np.asarray(hollow.get_facecolor()).size
    np.testing.assert_allclose(np.asarray(hollow.get_edgecolor()), [second_color])

    (device_axis,) = ax.child_axes
    assert device_axis.get_xlabel() == "Device value"
    np.testing.assert_allclose(device_axis.get_xlim(), (0.0, 2.0))
    png = BytesIO()
    figure.savefig(png, format="png")
    assert png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


def _energies(t_fluxs):
    # (N, L) synthetic energies for energy2transition
    L = 4
    e = np.zeros((len(t_fluxs), L), dtype=np.float64)
    for lvl in range(L):
        e[:, lvl] = lvl + np.cos(2 * np.pi * t_fluxs)
    return e


def test_render_fit_figure_draws_all_layers():
    fig = Figure()
    t_fluxs = np.linspace(0.0, 0.5, 50).astype(np.float64)
    energies = _energies(t_fluxs)
    transitions = TransitionDict({"transitions": [(0, 1), (0, 2)]})
    s_fluxs = np.array([0.1, 0.2, 0.3])
    s_freqs = np.array([5.0, 5.1, 5.2])

    fit.render_fit_figure(
        fig,
        {"s1": _spectrum(t_fluxs, kind="TwoTone")},
        t_fluxs,
        energies,
        transitions,
        s_fluxs,
        s_freqs,
        r_f=5.5,
        sample_f=9.0,
        device_axis="s1",
        title="EJ/EC/EL test",
    )

    assert len(fig.axes) >= 1
    ax = fig.axes[0]
    # background pcolormesh + 2 sim lines + points scatter + 3 const-freq hlines
    assert len(ax.collections) >= 1  # pcolormesh + scatter
    assert len(ax.lines) >= 2  # at least the two transition lines
    assert ax.get_title() == "EJ/EC/EL test"


def test_render_fit_figure_clears_prior():
    fig = Figure()
    old_ax = fig.add_subplot(1, 1, 1)
    old_ax.plot([0, 1], [0, 1])  # stale content
    t_fluxs = np.linspace(0.0, 0.5, 20).astype(np.float64)
    fit.render_fit_figure(
        fig,
        {"s1": _spectrum(t_fluxs, kind="TwoTone")},
        t_fluxs,
        _energies(t_fluxs),
        TransitionDict({"transitions": [(0, 1)]}),
        np.array([0.1]),
        np.array([5.0]),
    )
    # cleared and rebuilt to a single axis (no dev-value secondary axis here)
    (ax,) = fig.axes
    assert ax is not old_ax


def test_render_fit_figure_without_dev_axis_ok():
    fig = Figure()
    t_fluxs = np.linspace(0.0, 0.5, 10).astype(np.float64)
    fit.render_fit_figure(
        fig,
        {"s1": _spectrum(t_fluxs, kind="TwoTone")},
        t_fluxs,
        _energies(t_fluxs),
        TransitionDict({"transitions": [(0, 1)]}),
        np.array([0.1]),
        np.array([5.0]),
    )
    assert not fig.axes[0].child_axes  # no secondary axis when alignment omitted


def _grid_spectrum(
    fluxs: NDArray[np.float64],
    freqs: NDArray[np.float64],
    *,
    nan_freq_rows: slice | None = None,
) -> SpectrumResult:
    signals = np.ones((fluxs.size, freqs.size), dtype=np.complex128)
    if nan_freq_rows is not None:
        signals[:, nan_freq_rows] = np.nan
    result = _spectrum(fluxs, kind="TwoTone")
    result["spectrum"]["freqs"] = freqs
    result["spectrum"]["signals"] = signals
    return result


def _background_order(spectrums: dict[str, SpectrumResult]) -> list[int]:
    """Painted order of background meshes, identified by their cell counts."""
    fig = Figure()
    t_fluxs = np.linspace(0.0, 0.5, 10)
    fit.render_fit_figure(
        fig,
        spectrums,
        t_fluxs,
        _energies(t_fluxs),
        TransitionDict({"transitions": [(0, 1)]}),
        np.array([0.1]),
        np.array([5.0]),
    )
    meshes = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    assert len({mesh.get_zorder() for mesh in meshes}) == 1
    sizes = []
    for mesh in meshes:
        cells = mesh.get_array()
        assert cells is not None
        sizes.append(cells.size)
    return sizes


def test_background_spectra_paint_from_low_to_high_resolution():
    # Resolution = sqrt(r_flux * r_freq), r = (points - 1) / range per axis.
    coarse = _grid_spectrum(  # sqrt(50 * 200) = 100
        np.linspace(0.0, 1.0, 51), np.linspace(4.0, 4.5, 101)
    )
    fine = _grid_spectrum(  # sqrt(200 * 2000) = 632
        np.linspace(0.2, 0.4, 41), np.linspace(4.2, 4.3, 201)
    )
    order = _background_order({"fine": fine, "coarse": coarse})
    assert order == [51 * 101, 41 * 201]


def test_background_resolution_ignores_all_nan_rows():
    # padded: 401 raw freq rows over 0.4 GHz (raw r = 1000), but only the first
    # 11 and last 10 hold data: r = 20 / 0.4 = 50, sqrt(50 * 50) = 50.
    # dense: 101 rows over 0.2 GHz, sqrt(50 * 500) = 158. Raw counts would put
    # padded on top; its usable resolution puts it below.
    padded = _grid_spectrum(
        np.linspace(0.0, 1.0, 51),
        np.linspace(4.0, 4.4, 401),
        nan_freq_rows=slice(11, 391),
    )
    dense = _grid_spectrum(np.linspace(0.0, 1.0, 51), np.linspace(4.0, 4.2, 101))
    order = _background_order({"dense": dense, "padded": padded})
    assert order == [51 * 21, 51 * 101]
