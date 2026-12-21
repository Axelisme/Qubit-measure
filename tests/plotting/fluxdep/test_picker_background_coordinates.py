"""Picker backgrounds and masks keep samples at their native coordinates."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.onetone import OneToneInputs, OneTonePickState
from zcu_tools.analysis.fluxdep.processing import onetone_background
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickResult,
    TwoTonePickState,
    TwoTonePickView,
    make_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone.detect import (
    Source2Scan,
    SourceDetection,
    SourcePoints,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    TwoToneSignal,
)
from zcu_tools.plotting.fluxdep import twotone
from zcu_tools.plotting.fluxdep.onetone import make_onetone_pick_figure
from zcu_tools.plotting.fluxdep.twotone import (
    TwoTonePickDisplay,
    TwoTonePickPlot,
    make_twotone_pick_figure,
)


@pytest.fixture(params=["forward", "reverse", "nonuniform", "nonuniform-reverse"])
def spectrum(request: pytest.FixtureRequest) -> FluxPickInputs:
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ys = np.array([5.0, 6.0, 7.0])
    if "nonuniform" in request.param:
        xs = np.array([0.0, 0.2, 0.9, 2.0, 4.0])
        ys = np.array([5.0, 5.2, 7.0])
    signals = np.array(
        [[1, 4, 2], [7, 3, 9], [2, 8, 5], [8, 1, 6], [3, 9, 4]],
        dtype=np.complex128,
    )
    if "reverse" in request.param:
        xs, ys, signals = xs[::-1], ys[::-1], signals[::-1, ::-1]
    return FluxPickInputs(signals, xs, ys)


def _assert_sample_pixels(
    canvas: FigureCanvasAgg,
    axes: Axes,
    image: AxesImage,
    spectrum: FluxPickInputs,
    expected: NDArray[np.floating],
    opacity: float = 1.0,
) -> None:
    """Observe nearest-cell colours at samples and inside their neighbours' midpoints.

    Sampling an artist's public Agg raster avoids grid/marker overlays. Probes
    either side of a sample distinguish centered cells from endpoint extents,
    even when both render the same colour at the sample itself.
    """
    xs, ys = spectrum.dev_values, spectrum.freqs
    dx = np.min(np.abs(np.diff(xs)))
    dy = np.min(np.abs(np.diff(ys)))
    xlim, ylim = axes.get_xlim(), axes.get_ylim()
    try:
        axes.set_xlim(float(np.min(xs) - dx), float(np.max(xs) + dx))
        axes.set_ylim(float(np.min(ys) - dy), float(np.max(ys) + dy))
        canvas.draw()
        rgba, left, bottom, _ = image.make_image(canvas.get_renderer())
        assert rgba is not None
        for row, x in enumerate(xs):
            for column, y in enumerate(ys):
                colour = image.to_rgba(expected[row, column], alpha=opacity, bytes=True)
                for offset_x, offset_y in (
                    (0.0, 0.0),
                    (-0.4 * dx, -0.4 * dy),
                    (0.4 * dx, 0.4 * dy),
                ):
                    px, py = axes.transData.transform((x + offset_x, y + offset_y))
                    ix, iy = int(px - left), int(py - bottom)
                    assert 0 <= ix < rgba.shape[1] and 0 <= iy < rgba.shape[0], (
                        f"sample ({x}, {y}) neighbourhood lies outside the image"
                    )
                    actual = rgba[iy, ix]
                    assert actual[3] == colour[3]
                    if colour[3]:
                        np.testing.assert_allclose(actual[:3], colour[:3], atol=1)
    finally:
        axes.set_xlim(xlim)
        axes.set_ylim(ylim)


def test_onetone_background_cells_are_centered_on_native_samples(
    spectrum: FluxPickInputs,
) -> None:
    figure = make_onetone_pick_figure(
        OneToneInputs(spectrum), OneTonePickState(threshold=0.1, peak_indices=(1, 3))
    )
    axes = figure.axes[0]
    assert axes.xaxis_inverted() == (spectrum.dev_values[-1] < spectrum.dev_values[0])
    assert axes.yaxis_inverted() == (spectrum.freqs[-1] < spectrum.freqs[0])
    assert axes.get_ylim() == pytest.approx(
        (7.5, 4.5) if axes.yaxis_inverted() else (4.5, 7.5)
    )
    image = axes.get_images()[0]
    assert image.get_cmap().name == "gray_r"
    expected = onetone_background(spectrum.signals)
    assert image.get_clim() == pytest.approx((expected.vmin, expected.vmax))
    _assert_sample_pixels(
        FigureCanvasAgg(figure), axes, image, spectrum, expected.values
    )


@pytest.mark.parametrize("show_origin", [True, False])
def test_twotone_background_and_mask_follow_native_samples_on_updates(
    spectrum: FluxPickInputs, show_origin: bool
) -> None:
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    inputs = TwoToneInputs(spectrum)
    renderer = TwoTonePickPlot(figure, inputs)
    mask = np.indices(spectrum.signals.shape).sum(axis=0) % 2 == 0
    view = _twotone_view(spectrum, mask)
    for selected in (mask, ~mask):
        state = replace(view.state, mask=selected)
        renderer.show_state(
            replace(view, state=state),
            TwoTonePickDisplay(show_erased=True, show_origin=show_origin),
        )
        assert figure.canvas is canvas
        axes = figure.axes[0]
        assert axes.xaxis_inverted() == (
            spectrum.dev_values[-1] < spectrum.dev_values[0]
        )
        assert axes.yaxis_inverted() == (spectrum.freqs[-1] < spectrum.freqs[0])
        assert axes.get_xlim() == pytest.approx(
            (4.5, -0.5) if axes.xaxis_inverted() else (-0.5, 4.5)
        )
        assert axes.get_ylim() == pytest.approx(
            (7.5, 4.5) if axes.yaxis_inverted() else (4.5, 7.5)
        )
        background, overlay = axes.get_images()
        assert background.get_clim() == (4.0, 8.0)
        below, lower, middle, at_threshold, above = background.to_rgba(
            np.array([3.0, 4.0, 6.0, 8.0, 9.0]), bytes=True
        )
        np.testing.assert_array_equal(below, [255, 255, 255, 255])
        np.testing.assert_array_equal(lower, [200, 200, 200, 255])
        np.testing.assert_allclose(middle, [100, 100, 100, 255], atol=1)
        np.testing.assert_array_equal(at_threshold, [0, 0, 0, 255])
        np.testing.assert_array_equal(above, [0, 0, 0, 255])
        assert overlay.get_visible()
        expected = view.detection.signal.z_magnitude.copy()
        if not show_origin:
            expected[~selected] = np.nan
        _assert_sample_pixels(canvas, axes, background, spectrum, expected)
        _assert_sample_pixels(
            canvas,
            axes,
            overlay,
            spectrum,
            np.where(selected, np.nan, 1.0),
            opacity=0.15,
        )
        np.testing.assert_array_equal(state.mask, selected)


def _twotone_view(spectrum: FluxPickInputs, mask: NDArray[np.bool_]) -> TwoTonePickView:
    def point(row: int, column: int) -> SourcePoints:
        return SourcePoints(
            np.array([row], dtype=np.int64),
            np.array([column], dtype=np.int64),
            spectrum.dev_values[[row]],
            spectrum.freqs[[column]],
        )

    params = TwoToneDetectorParams()
    devs, freqs = spectrum.dev_values[[0, 1]], spectrum.freqs[[0, 1]]
    z = spectrum.signals.real.astype(np.float32)
    s = z + 8
    s[:, (0, -1)] = np.nan
    return TwoTonePickView(
        state=TwoTonePickState(mask),
        result=TwoTonePickResult(devs, freqs),
        detection=TwoToneDetection(
            params=params,
            signal=TwoToneSignal(5, 5, 5, z),
            scan=Source2Scan(2.0, 1, s),
            source1=SourceDetection(8.0, 8.0, 1.0, 30, point(0, 0)),
            source2=SourceDetection(14.0, 4.0, 2.0, 60, point(1, 1)),
            source1_candidates=point(0, 0),
            source2_candidates=point(1, 1),
            points=(devs, freqs),
        ),
        hidden_points=0,
        erased_cells=int(np.count_nonzero(~mask)),
    )


def test_twotone_threshold_below_noise_draws_a_binary_cutoff(
    spectrum: FluxPickInputs,
) -> None:
    figure = Figure()
    renderer = TwoTonePickPlot(figure, TwoToneInputs(spectrum))
    view = _twotone_view(spectrum, np.ones(spectrum.signals.shape, dtype=np.bool_))
    source = replace(view.detection.source1, threshold=0.0, prominence=-1.0)
    detection = replace(view.detection, source1=source)
    renderer.show_state(replace(view, detection=detection))
    image = figure.axes[0].get_images()[0]
    colors = image.to_rgba(np.array([-1.0, 0.0, 1.0]), bytes=True)
    np.testing.assert_array_equal(colors, [[255] * 4, [0, 0, 0, 255], [0, 0, 0, 255]])


def test_twotone_background_values_and_limits_match_the_rendered_mag() -> None:
    ramp = np.arange(105).reshape(5, 21)
    spectrum = FluxPickInputs(
        (ramp * (-3 + 4j)).astype(np.complex128),
        np.arange(5.0),
        4 + np.arange(21) / 1000,
    )
    inputs = TwoToneInputs(spectrum)
    view = _twotone_view(spectrum, np.ones(ramp.shape, dtype=np.bool_))
    figure = Figure()
    renderer = TwoTonePickPlot(figure, inputs)
    renderer.show_state(view, TwoTonePickDisplay(signal="mag"))
    image = figure.axes[0].get_images()[0]
    assert image.get_clim() == pytest.approx((5.2, 514.8))
    np.testing.assert_array_equal(image.get_array(), (5 * ramp).T)

    detection = view.detection
    magnitude = twotone.twotone_background(inputs, "mag")
    assert magnitude.dtype == np.float32
    np.testing.assert_array_equal(magnitude, 5 * ramp)
    np.testing.assert_array_equal(
        twotone.twotone_background(inputs, "z", signal=detection.signal),
        detection.signal.z_magnitude,
    )
    np.testing.assert_array_equal(
        twotone.twotone_background(inputs, "S", scan=detection.scan),
        detection.scan.score,
    )
    assert twotone.default_background_range(inputs, detection, "mag") == pytest.approx(
        (5.2, 514.8)
    )
    assert twotone.default_background_range(inputs, detection, "z") == (4.0, 8.0)
    assert twotone.default_background_range(inputs, detection, "S") == (12.0, 14.0)


@pytest.mark.parametrize(("kind", "stage"), [("z", "signal"), ("S", "scan")])
def test_twotone_background_rejects_missing_stage(
    spectrum: FluxPickInputs, kind: twotone.TwoToneBackground, stage: str
) -> None:
    with pytest.raises(ValueError, match=stage):
        twotone.twotone_background(TwoToneInputs(spectrum), kind)


def test_twotone_draws_z_with_finite_gray_limits_even_without_search_cells() -> None:
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(5, 10)) + 1j * rng.normal(size=(5, 10))
    inputs = TwoToneInputs(
        FluxPickInputs(signals, np.arange(5.0), 4.0 + np.arange(10.0) / 1000)
    )

    figure = make_twotone_pick_figure(inputs, make_twotone_state(inputs))

    background = figure.axes[0].get_images()[0]
    data = background.get_array()
    assert data is not None
    assert not np.ma.getmaskarray(data).any()
    assert background.get_clim() == (0.0, 1.0)


def test_twotone_signal_and_point_visibility_are_independent(
    spectrum: FluxPickInputs,
) -> None:
    figure = Figure()
    renderer = TwoTonePickPlot(figure, TwoToneInputs(spectrum))
    view = _twotone_view(spectrum, np.ones(spectrum.signals.shape, dtype=np.bool_))
    renderer.show_state(view)
    axes = figure.axes[0]
    source1, source2 = (
        next(artist for artist in axes.collections if artist.get_label() == label)
        for label in ("Source 1", "Source 2")
    )
    assert source1.get_visible() and source2.get_visible()
    assert not np.array_equal(source1.get_facecolor(), source2.get_facecolor())

    renderer.show_state(view, TwoTonePickDisplay(signal="S", show_source1=False))
    image = axes.get_images()[0]
    assert image.get_clim() == (12.0, 14.0)
    np.testing.assert_array_equal(
        image.to_rgba(np.array([np.nan]), bytes=True), [[255] * 4]
    )
    assert not source1.get_visible() and source2.get_visible()
    _assert_sample_pixels(
        FigureCanvasAgg(figure), axes, image, spectrum, view.detection.scan.score
    )

    renderer.show_state(
        view,
        TwoTonePickDisplay(value_range=(0.5, 6.0), show_points=False),
    )
    assert image.get_clim() == (0.5, 6.0)
    assert not source1.get_visible() and not source2.get_visible()
