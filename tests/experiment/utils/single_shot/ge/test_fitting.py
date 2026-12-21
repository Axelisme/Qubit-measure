"""Paired histogram calibration through the shared fitting/plotting interface."""

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy.special import ndtri
from zcu_tools.analysis.fitting.singleshot import calc_population_pdf
from zcu_tools.experiment.utils.single_shot import ge
from zcu_tools.experiment.utils.single_shot.ge import (
    base as ge_owner,
)
from zcu_tools.experiment.utils.single_shot.ge import (
    singleshot_ge_analysis,
)
from zcu_tools.experiment.utils.single_shot.ge.base import (
    GEFitOptions,
    calc_fidelity,
    fitting_ge_and_plot,
    hist,
)
from zcu_tools.plotting.plots import NonPresentingHost, Plots


@pytest.mark.parametrize(
    "kwargs",
    [{"numbins": None}, {"length_ratio": "invalid"}, {"logscale": []}],
)
def test_fit_options_reject_invalid_types_at_construction(kwargs):
    with pytest.raises(ValidationError):
        GEFitOptions(**kwargs)


@pytest.mark.parametrize("relative_error", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_fit_options_reject_nonpositive_or_nonfinite_length_ratio_error(
    relative_error,
):
    with pytest.raises(ValidationError):
        GEFitOptions(length_ratio_max_relative_error=relative_error)


@pytest.mark.parametrize("swap_rows", [False, True])
@pytest.mark.parametrize("reflect_axis", [False, True])
def test_assignment_fidelity_scores_the_selected_histogram_edge(
    swap_rows, reflect_axis
):
    ground = np.array([0.8, 0.1, 0.1])
    excited = np.array([0.1, 0.1, 0.8])
    if swap_rows:
        ground, excited = excited, ground
    if reflect_axis:
        ground, excited = ground[::-1], excited[::-1]
    fidelity, threshold = calc_fidelity(ground, excited, np.array([0.0, 1.0, 2.0, 3.0]))
    # Either interior edge separates 80% of one preparation from 90% of the other.
    assert fidelity == pytest.approx(0.85)
    assert threshold in (1.0, 2.0)


@pytest.mark.parametrize("title", [None, "Prepared populations"])
def test_hist_returns_normalized_populations_and_draws_matching_bars(
    title: str | None,
) -> None:
    ground = np.array([-2.0, -2.0, -1.0, 0.0])
    excited = np.array([0.0, 1.0, 2.0, 2.0, 2.0])
    ax = Figure().subplots()
    ax.set_title("Existing title")

    ng, ne, bins = hist(ground, excited, numbins=4, ax=ax, title=title)

    np.testing.assert_allclose(bins, [-2.0, -1.0, 0.0, 1.0, 2.0])
    np.testing.assert_allclose(ng, [0.5, 0.25, 0.25, 0.0])
    np.testing.assert_allclose(ne, [0.0, 0.0, 0.2, 0.8])
    for actual, expected in zip(
        hist(ground, excited, numbins=4), (ng, ne, bins), strict=True
    ):
        np.testing.assert_allclose(actual, expected)

    bars = [
        container for container in ax.containers if isinstance(container, BarContainer)
    ]
    assert len(bars) == 2
    for container, heights, color in zip(
        bars, (ng, ne), ((0.0, 0.0, 1.0, 0.5), (1.0, 0.0, 0.0, 0.5)), strict=True
    ):
        assert len(container.patches) == 4
        np.testing.assert_allclose(
            [bar.get_x() for bar in container.patches], bins[:-1]
        )
        np.testing.assert_allclose([bar.get_width() for bar in container.patches], 1.0)
        np.testing.assert_allclose(
            [bar.get_height() for bar in container.patches], heights
        )
        for bar in container.patches:
            np.testing.assert_allclose(to_rgba(bar.get_facecolor()), color)
            assert bar.get_alpha() == 0.5
    assert ax.get_legend_handles_labels()[1] == ["g", "e"]
    assert ax.get_xlabel() == "I [ADC levels]"
    assert ax.get_title() == ("Existing title" if title is None else title)


@pytest.mark.parametrize(
    ("length_ratio", "align_t1", "logscale"),
    [(0.0, True, False), (0.4, True, True), (0.4, False, False)],
)
def test_histogram_calibration_retains_centers_populations_and_diagnostics(
    length_ratio, align_t1, logscale
):
    xs = np.linspace(-3.0, 3.0, 10001)
    quantiles = (np.arange(2000) + 0.5) / 2000
    ground_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 1.0, 0.0, 0.5, length_ratio)
    excited_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 0.0, 1.0, 0.5, length_ratio)
    ground = np.interp(quantiles, np.cumsum(ground_pdf) / ground_pdf.sum(), xs)
    excited = np.interp(quantiles, np.cumsum(excited_pdf) / excited_pdf.sum(), xs)
    quadratures = 0.1 * np.sin(np.arange(2000))
    signals = np.asarray([ground + 1j * quadratures, excited + 1j * quadratures])
    plots = Plots(NonPresentingHost())

    fidelity, populations, result = fitting_ge_and_plot(
        signals,
        lambda *_: {"theta": 0.0},
        options=GEFitOptions(
            numbins=80,
            length_ratio=length_ratio,
            init_p0_g=1.0,
            init_p0_e=0.0,
            avg_p=0.5,
            align_t1=align_t1,
            logscale=logscale,
        ),
        plots=plots,
    )
    figures = plots.finish(present=False)
    plots.release()

    assert 0.7 < fidelity <= 1.0
    np.testing.assert_allclose(populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
    assert result["g_center"].real == pytest.approx(-1.0, abs=0.03)
    assert result["e_center"].real == pytest.approx(1.0, abs=0.03)
    assert result["s"] == pytest.approx(0.25, abs=0.03)
    assert result["length_ratio_g"] == pytest.approx(length_ratio, abs=0.05)
    assert result["length_ratio_e"] == pytest.approx(length_ratio, abs=0.05)
    assert set(result["fit_quality"]) == {"joint", "ground", "excited"}
    assert set(figures) == {"fit"}
    figure = figures["fit"]
    assert len(figure.axes) == 4
    assert figure.axes[1].get_yscale() == ("log" if logscale else "linear")
    labels = {line.get_label() for line in figure.axes[1].lines}
    assert {"total", "ground", "excited", "other"} <= labels
    assert ("ideal total" in labels) == (length_ratio != 0.0)


def _histogram_legend_key_colors(
    ax: Axes, key_types: list[type[Patch] | type[Line2D]]
) -> list[tuple[float, float, float, float]]:
    legend = ax.get_legend()
    assert legend is not None
    assert len(legend.legend_handles) == len(key_types)
    sources, labels = ax.get_legend_handles_labels()
    source_by_label = dict(zip(labels, sources, strict=True))
    colors = []
    for key, expected_type, text in zip(
        legend.legend_handles, key_types, legend.get_texts(), strict=True
    ):
        assert isinstance(key, expected_type)
        source = source_by_label[text.get_text()]
        if isinstance(key, Patch):
            assert isinstance(source, BarContainer)
            color = to_rgba(key.get_facecolor())
            assert color == to_rgba(source.patches[0].get_facecolor())
        else:
            assert isinstance(key, Line2D) and isinstance(source, Line2D)
            color = to_rgba(key.get_color(), key.get_alpha())
            assert color == to_rgba(source.get_color(), source.get_alpha())
            assert key.get_linestyle() == source.get_linestyle()
        colors.append(color)
    return colors


@pytest.mark.parametrize(("length_ratio", "model_keys"), [(0.0, 4), (0.4, 5)])
def test_ge_diagnostic_legends_pair_measurements_with_their_models(
    length_ratio: float, model_keys: int
) -> None:
    xs = np.linspace(-3.0, 3.0, 6001)
    shots = np.arange(1500)
    quantiles = (shots + 0.5) / shots.size
    preparations = []
    for pg, pe in [(0.96, 0.04), (0.06, 0.94)]:
        pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, pg, pe, 0.5, length_ratio)
        preparations.append(np.interp(quantiles, np.cumsum(pdf) / pdf.sum(), xs))
    signals = np.asarray(preparations) + 0.1j * np.sin(shots)

    plots = Plots(NonPresentingHost())
    try:
        singleshot_ge_analysis(
            signals,
            angle=0.0,
            plots=plots,
            options=GEFitOptions(length_ratio=length_ratio, raw_iq_diagnostic=True),
        )
        _, ground, combined, excited = plots["fit"].axes
        g_panel, *_ = _histogram_legend_key_colors(
            ground, [Patch, *[Line2D] * model_keys]
        )
        e_panel, *_ = _histogram_legend_key_colors(
            excited, [Patch, *[Line2D] * model_keys]
        )
        g_bars, g_fit, e_bars, e_fit = _histogram_legend_key_colors(
            combined, [Patch, Line2D, Patch, Line2D]
        )
        assert g_bars == g_panel and e_bars == e_panel and g_bars != e_bars
        assert g_bars[:3] == g_fit[:3] and e_bars[:3] == e_fit[:3]
    finally:
        plots.finish(present=False)
        plots.release()


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
@pytest.mark.parametrize("length_ratio", [None, 0.0])
@pytest.mark.parametrize("draw", [False, True])
def test_ge_analysis_without_decay_tail_reports_only_fixed_length_ratio(
    selection, length_ratio, draw
):
    from scipy.special import ndtri

    noise = 0.25 * ndtri((np.arange(1000) + 0.5) / 1000)
    quadrature = 0.1j * np.sin(np.arange(1000))
    signals = np.asarray([-1 + noise + quadrature, 1 + noise + quadrature])
    plots = Plots(NonPresentingHost()) if draw else None
    try:
        fidelity, populations, result = singleshot_ge_analysis(
            signals,
            plots=plots,
            options=GEFitOptions(
                numbins=80,
                length_ratio=length_ratio,
                init_p0_g=1.0,
                init_p0_e=0.0,
                avg_p=0.5,
            ),
            **selection,
        )

        if length_ratio is None:
            assert result["length_ratio"] is None
        else:
            assert result["length_ratio"] == 0.0
        assert 0.9 < fidelity <= 1.0
        np.testing.assert_allclose(populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
        assert result["g_center"] == pytest.approx(-1.0, abs=0.03)
        assert result["e_center"] == pytest.approx(1.0, abs=0.03)
        assert result["s"] == pytest.approx(0.25, abs=0.03)
        if plots is not None:
            title = " ".join(text.get_text() for text in plots["fit"].texts)
            if length_ratio is None:
                assert "Readout length =" in title
                assert " ± " in title
            else:
                assert r"Readout length = 0 $T_1$" in title
    finally:
        if plots is not None:
            plots.finish(present=False)
            plots.release()


@pytest.mark.parametrize("align_t1", [False, True])
@pytest.mark.parametrize("max_relative_error", [1.0, 1e-12])
def test_visible_decay_tail_identifies_joint_length_ratio(align_t1, max_relative_error):
    xs = np.linspace(-3.0, 3.0, 10001)
    quantiles = (np.arange(2000) + 0.5) / 2000
    ground_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 1.0, 0.0, 0.5, 0.4)
    excited_pdf = calc_population_pdf(xs, -1.0, 1.0, 0.25, 0.0, 1.0, 0.5, 0.4)
    ground = np.interp(quantiles, np.cumsum(ground_pdf) / ground_pdf.sum(), xs)
    excited = np.interp(quantiles, np.cumsum(excited_pdf) / excited_pdf.sum(), xs)
    quadratures = 0.1 * np.sin(np.arange(2000))
    signals = np.asarray([ground + 1j * quadratures, excited + 1j * quadratures])
    plots = Plots(NonPresentingHost())
    try:
        fidelity, populations, result = fitting_ge_and_plot(
            signals,
            lambda *_: {"theta": 0.0},
            options=GEFitOptions(
                numbins=80,
                init_p0_g=1.0,
                init_p0_e=0.0,
                avg_p=0.5,
                align_t1=align_t1,
                length_ratio_max_relative_error=max_relative_error,
            ),
            plots=plots,
        )

        if max_relative_error == 1e-12:
            assert result["length_ratio"] is None
        else:
            assert result["length_ratio"] == pytest.approx(0.4, abs=0.05)
        assert 0.7 < fidelity <= 1.0
        np.testing.assert_allclose(populations, [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
        assert result["g_center"].real == pytest.approx(-1.0, abs=0.03)
        assert result["e_center"].real == pytest.approx(1.0, abs=0.03)
        assert result["s"] == pytest.approx(0.25, abs=0.03)
        title = " ".join(text.get_text() for text in plots["fit"].texts)
        assert "Readout length =" in title
        assert (" / " in title) == (not align_t1)
        assert title.count(" ± ") == (1 if align_t1 else 2)
    finally:
        plots.finish(present=False)
        plots.release()


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
def test_ge_analysis_custom_names_coexist_with_default_owned_figures(selection):
    from scipy.special import ndtri

    quantiles = (np.arange(1000) + 0.5) / 1000
    noise = 0.25 * ndtri(quantiles)
    quadrature = 0.1j * np.sin(np.arange(1000))
    signals = np.asarray([-1 + noise + quadrature, 1 + noise + quadrature])
    plots = Plots(NonPresentingHost())
    other_plots = Plots(NonPresentingHost())
    try:
        baseline = singleshot_ge_analysis(
            signals, plots=plots, options=GEFitOptions(length_ratio=0.0), **selection
        )
        assert 0.9 < baseline[0] <= 1.0
        np.testing.assert_allclose(baseline[1], [[1.0, 0.0], [0.0, 1.0]], atol=0.03)
        assert baseline[2]["g_center"] == pytest.approx(-1.0, abs=0.03)
        assert baseline[2]["e_center"] == pytest.approx(1.0, abs=0.03)
        original = plots["fit"]
        for name in ("fit_0", "fit_2"):
            fitted = singleshot_ge_analysis(
                signals,
                plots=plots,
                figure_name=name,
                options=GEFitOptions(length_ratio=0.0),
                **selection,
            )
            assert fitted[0] == pytest.approx(baseline[0])
            np.testing.assert_allclose(fitted[1], baseline[1])
            assert fitted[2]["g_center"] == pytest.approx(baseline[2]["g_center"])
            assert len(plots[name].axes) == 4
            with pytest.raises(ValueError, match="owned by another collection"):
                other_plots.adopt(name, plots[name])
        assert plots["fit"] is original
        assert set(plots.finish(present=False)) == {"fit", "fit_0", "fit_2"}
    finally:
        plots.finish(present=False)
        plots.release()
        other_plots.finish(present=False)
        other_plots.release()


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
@pytest.mark.parametrize("raw_iq_diagnostic", [False, True])
def test_ge_analysis_weighs_preparations_equally_when_shot_counts_differ(
    selection, raw_iq_diagnostic
):
    # Both clouds keep 10% of their shots at the other state's center.
    def cloud(center: float, shots: int) -> NDArray[np.complex128]:
        flipped = shots // 10
        centers = np.repeat([center, -center], [shots - flipped, flipped])
        noise = np.concatenate(
            [
                ndtri((np.arange(size) + 0.5) / size)
                for size in (shots - flipped, flipped)
            ]
        )
        return centers + 0.25 * noise + 0.1j * np.sin(np.arange(shots))

    ground, excited = cloud(-1.0, 6000), cloud(1.0, 1500)
    plots = Plots(NonPresentingHost())
    try:
        fidelity, populations, result = singleshot_ge_analysis(
            (ground, excited),
            plots=plots,
            options=GEFitOptions(
                numbins=80, length_ratio=0.0, raw_iq_diagnostic=raw_iq_diagnostic
            ),
            **selection,
        )
        assert len(plots["fit"].axes) == 4
    finally:
        plots.finish(present=False)
        plots.release()

    assert fidelity == pytest.approx(0.9, abs=0.01)
    np.testing.assert_allclose(populations, [[0.9, 0.1], [0.1, 0.9]], atol=0.02)
    assert result["g_center"] == pytest.approx(-1.0, abs=0.03)
    assert result["e_center"] == pytest.approx(1.0, abs=0.03)
    assert result["s"] == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
def test_ge_analysis_degenerate_iq_has_named_numerical_error_with_cause(selection):
    # Finite but indistinguishable preparations cannot supply a GE calibration.
    signals = np.ones((2, 32), dtype=np.complex128)
    plots = Plots(NonPresentingHost())
    try:
        with pytest.raises(
            (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
        ) as raised:
            singleshot_ge_analysis(
                signals,
                plots=plots,
                options=GEFitOptions(length_ratio=0.0),
                **selection,
            )
        assert hasattr(ge, "GENumericalError"), "GE must expose its numerical failure"
        assert isinstance(raised.value, ge.GENumericalError)
        assert isinstance(
            raised.value.__cause__,
            (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError),
        )
        assert raised.value.__cause__ is not raised.value
    finally:
        plots.finish(present=False)
        plots.release()


@pytest.mark.parametrize(
    "selection", [{"backend": "pca"}, {"backend": "center"}, {"angle": 0.0}]
)
def test_ge_analysis_fit_only_retains_calibration_and_quality(selection):
    from scipy.special import ndtri

    noise = 0.25 * ndtri((np.arange(1000) + 0.5) / 1000)
    quadrature = 0.1j * np.sin(np.arange(1000))
    signals = np.asarray([-1 + noise + quadrature, 1 + noise + quadrature])
    options = GEFitOptions(length_ratio=0.0)
    plots = Plots(NonPresentingHost())
    try:
        expected_fidelity, expected_populations, expected_fit = singleshot_ge_analysis(
            signals, plots=plots, options=options, **selection
        )
        fidelity, populations, fit = singleshot_ge_analysis(
            signals, plots=None, options=options, **selection
        )

        assert fidelity == expected_fidelity
        np.testing.assert_array_equal(populations, expected_populations)
        assert fit == expected_fit
        assert fit["g_center"].real == pytest.approx(-1.0, abs=0.03)
        assert fit["e_center"].real == pytest.approx(1.0, abs=0.03)
        assert set(fit["fit_quality"]) == {"joint", "ground", "excited"}
        assert len(plots["fit"].axes) == 4
    finally:
        plots.finish(present=False)
        plots.release()


def _known_joint_fit(
    monkeypatch: pytest.MonkeyPatch,
    covariance_block: NDArray[np.float64],
) -> NDArray[np.complex128]:
    covariance = np.zeros((7, 7))
    covariance[:3, :3] = covariance_block
    sg, se = 1.0, 6.0
    # singleshot_ge_analysis accepts no covariance. Supply a deterministic joint
    # solver result in physical coordinates to verify the SNR error projection.
    monkeypatch.setattr(
        ge_owner,
        "fit_singleshot",
        lambda *args, **kwargs: ((sg, se, 1.0, 1.0, 0.0, 0.5, 0.0), covariance),
    )
    noise = ndtri((np.arange(1000) + 0.5) / 1000)
    return np.asarray([sg + noise + 0.1j, se + noise - 0.1j])


def test_ge_diagnostic_sharpens_binned_raw_preparation_colors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    angle = 0.7
    signals = _known_joint_fit(monkeypatch, np.eye(3)) * np.exp(-1j * angle)
    ground_wins, excited_wins, tied = 2 + 5j, 4 - 10j, 3 + 2j
    ground_only, excited_only = 1 - 5j, 5 + 5j
    shots = np.array(
        [
            [ground_wins] * 6 + [excited_wins] * 4 + [tied, tied, ground_only],
            [ground_wins] * 4 + [excited_wins] * 6 + [tied, tied, excited_only],
        ]
    )
    plots = Plots(NonPresentingHost())
    try:
        singleshot_ge_analysis(
            np.concatenate((signals, shots), axis=1),
            angle=angle,
            options=GEFitOptions(raw_iq_diagnostic=True),
            plots=plots,
        )
        images = [img for ax in plots["fit"].axes for img in ax.get_images()]
        assert len(images) == 1, "GE diagnostic does not render binned IQ"
        image = images[0]
        rgba = np.asarray(image.get_array())
        i0, i1, q0, q1 = image.get_extent()

        def color_at(point: complex) -> NDArray[np.float64]:
            column = min(
                int((point.real - i0) / (i1 - i0) * rgba.shape[1]), rgba.shape[1] - 1
            )
            row = min(
                int((point.imag - q0) / (q1 - q0) * rgba.shape[0]), rgba.shape[0] - 1
            )
            return rgba[row, column]

        g_color, e_color, tie_color, pure_g, pure_e = map(
            color_at, (ground_wins, excited_wins, tied, ground_only, excited_only)
        )
        # With 6 and 4 shots, the red/blue weight ratio is 64:729.
        np.testing.assert_allclose(g_color[:3], (0.080706, 0, 0.919294), atol=1e-6)
        np.testing.assert_allclose(e_color[:3], (0.919294, 0, 0.080706), atol=1e-6)
        np.testing.assert_array_equal(tie_color[:3], (0.5, 0, 0.5))
        np.testing.assert_array_equal(pure_g[:3], (0, 0, 1))
        np.testing.assert_array_equal(pure_e[:3], (1, 0, 0))
        assert g_color[3] == e_color[3] > tie_color[3] > pure_g[3] == pure_e[3] > 0
        # Relative spacing of log1p counts 1, 4 and 10, independent of peak count.
        assert (tie_color[3] - pure_g[3]) / (g_color[3] - pure_g[3]) == pytest.approx(
            0.537493, abs=1e-6
        )
        assert color_at(1 - 9j)[3] == 0
        assert plots["fit"].axes[0].get_aspect() == 1.0
    finally:
        plots.finish(present=False)
        plots.release()


def test_ge_iq_density_refreshes_the_blank_image_and_rescales_to_current_shots():
    ax = Figure().subplots()
    ax.set_title("Live GE")
    missing = np.array([complex(np.nan)])
    image = ge.plot_ge_iq_density(ax, missing, missing)
    assert not np.asarray(image.get_array())[..., 3].any()

    ground = np.array([-5 + 3j, -3 + 2j])
    excited = np.array([4 - 4j, 5 - 3j])
    updated = ge.plot_ge_iq_density(ax, ground, excited, image=image)
    assert list(ax.get_images()) == [image] and updated is image
    rgba = np.asarray(image.get_array())
    np.testing.assert_array_equal(rgba[-1, 0], (0, 0, 1, 1))
    i0, i1 = ax.get_xlim()
    q0, q1 = ax.get_ylim()
    assert i0 <= -5 and i1 >= 5 and q0 <= -4 and q1 >= 3

    # A later, tighter frame replaces the old data limits, not just the pixels.
    smaller_ground = np.array([-2.5 + 1.5j, -1.5 + 1j])
    smaller_excited = np.array([2 - 2j, 2.5 - 1.5j])
    updated = ge.plot_ge_iq_density(ax, smaller_ground, smaller_excited, image=image)
    assert list(ax.get_images()) == [image] and updated is image
    i0, i1 = ax.get_xlim()
    q0, q1 = ax.get_ylim()
    assert -5 < i0 <= -2.5 and 2.5 <= i1 < 5
    assert -4 < q0 <= -2 and 1.5 <= q1 < 3
    assert ax.get_aspect() == 1.0
    assert ax.get_title() == "Live GE"


def test_ge_iq_density_blends_three_classes_with_sharpened_weights() -> None:
    ax = Figure().subplots()
    ground = np.array([-6 - 6j, 0j, 0j, 0j])
    excited = np.array([6 + 6j, 0j, 0j, 0j])
    other = np.array([5 - 5j, 0j])
    image = ge.plot_ge_iq_density(ax, ground, excited, other=other)
    rgba = np.asarray(image.get_array())

    np.testing.assert_array_equal(rgba[0, 0, :3], (0, 0, 1))
    np.testing.assert_array_equal(rgba[-1, -1, :3], (1, 0, 0))
    np.testing.assert_array_equal(rgba[7, 82, :3], (0.5, 0.5, 0.5))
    # Three g, three e and one Other: the green channel comes only from Other.
    np.testing.assert_allclose(rgba[45, 45], (0.5, 0.5 / (2 * 3**6 + 1), 0.5, 1))
    assert rgba[44, 44, 3] == 0


def test_fitted_snr_uses_joint_covariance_and_preserves_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signals = _known_joint_fit(
        monkeypatch,
        np.array([[0.25, 0.06, 0.02], [0.06, 0.16, -0.01], [0.02, -0.01, 0.04]]),
    )
    plots = Plots(NonPresentingHost())
    try:
        baseline = singleshot_ge_analysis(signals, angle=0.0, plots=plots)
        assert "Fitted SNR" not in " ".join(t.get_text() for t in plots["fit"].texts)
        fit_only = singleshot_ge_analysis(
            signals,
            angle=0.0,
            options=GEFitOptions(raw_iq_diagnostic=True),
        )
        annotated = singleshot_ge_analysis(
            signals,
            angle=0.0,
            options=GEFitOptions(raw_iq_diagnostic=True),
            plots=plots,
            figure_name="diagnostic",
        )

        for result in (fit_only, annotated):
            assert result[0] == baseline[0]
            np.testing.assert_array_equal(result[1], baseline[1])
            assert result[2] == baseline[2]
        assert len(plots["diagnostic"].axes) == 4
        title = next(
            (
                line
                for t in plots["diagnostic"].texts
                for line in t.get_text().splitlines()
                if line.startswith("Fitted SNR")
            ),
            "",
        )
        # J C J^T = 1.59. A diagonal-only estimate would display 1.19.
        assert "Fitted SNR = 5 ± 1.26" in title
    finally:
        plots.finish(present=False)
        plots.release()


@pytest.mark.parametrize(
    "covariance",
    [
        pytest.param(
            [[1.0, np.nan, 0.0], [np.nan, 1.0, 0.0], [0.0, 0.0, 1.0]],
            id="nonfinite-cross-term",
        ),
        pytest.param(np.diag([-0.1, 1.0, 1.0]), id="negative-diagonal"),
        pytest.param(np.zeros((3, 3)), id="zero-variance"),
        pytest.param(
            [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.01]],
            id="negative-projection",
        ),
        pytest.param(np.diag([1.0, 1.0, 1e308]), id="overflowing-projection"),
    ],
)
def test_fitted_snr_keeps_successful_figure_when_standard_error_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    covariance: NDArray[np.float64] | list[list[float]],
) -> None:
    signals = _known_joint_fit(monkeypatch, np.asarray(covariance))
    plots = Plots(NonPresentingHost())
    try:
        singleshot_ge_analysis(
            signals,
            angle=0.0,
            plots=plots,
            options=GEFitOptions(raw_iq_diagnostic=True),
        )
        assert len(plots["fit"].axes) == 4
        text = " ".join(t.get_text() for t in plots["fit"].texts)
        assert "Fitted SNR = 5 ± unavailable" in text
        assert "Readout length: unavailable" in text
    finally:
        plots.finish(present=False)
        plots.release()


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_ge_analysis_propagates_original_matplotlib_error(monkeypatch, error_type):
    from scipy.special import ndtri

    noise = 0.25 * ndtri((np.arange(1000) + 0.5) / 1000)
    quadrature = 0.1j * np.sin(np.arange(1000))
    signals = np.asarray([-1 + noise + quadrature, 1 + noise + quadrature])
    fault = error_type("external scatter failure")

    def fail_scatter(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(Axes, "scatter", fail_scatter)
    plots = Plots(NonPresentingHost())
    try:
        with pytest.raises(error_type) as raised:
            singleshot_ge_analysis(
                signals, plots=plots, options=GEFitOptions(length_ratio=0.0)
            )
        assert raised.value is fault
    finally:
        plots.finish(present=False)
        plots.release()
