"""The local Arb renderer hands Qt finished pixels and matching plot geometry."""

import numpy as np
import pytest
from zcu_tools.gui.session.ui._arb_preview_render import render_preview
from zcu_tools.resources.waveform_assets import (
    ArbWaveformData,
    prepare_preview_series,
)


@pytest.mark.parametrize(
    ("normalized", "range_", "levels"),
    [
        (False, (-0.05, 0.6090169944), (0.25, 0.5, 0.5590169944)),
        (True, (-0.05, 1.05), (0.4472135955, 0.894427191, 1.0)),
    ],
)
def test_frame_contains_i_q_abs_with_matching_plot_geometry(
    normalized: bool, range_: tuple[float, float], levels: tuple[float, ...]
) -> None:
    data = ArbWaveformData(np.full(2, 0.25), np.full(2, 0.5), np.array([0.0, 2.0]))
    series = prepare_preview_series(data, normalize=normalized)
    frame = render_preview("pulse", series, normalized=normalized)
    assert frame.xlim == (0.0, 2.0)
    assert frame.ylim == pytest.approx(range_)

    pixels = np.frombuffer(frame.rgba, dtype=np.uint8).reshape(
        frame.height, frame.width, 4
    )
    left, top, width, height = frame.plot_rect
    assert 0 < left < left + width < frame.width
    assert 0 < top < top + height < frame.height
    column = pixels[:, int(left + width / 2), :3]
    colored_rows = np.flatnonzero(np.ptp(column, axis=1) > 40)
    for level in levels:
        lower, upper = range_
        row = top + height * (upper - level) / (upper - lower)
        assert np.any(np.abs(colored_rows - row) < 2), f"No trace at amplitude {level}"

    before = bytes(column)
    render_preview("No waveform selected")
    assert bytes(column) == before


def test_frame_reflows_in_each_viewport_dimension_at_logical_font_size() -> None:
    data = ArbWaveformData(
        np.array([0.8, 0.0]), np.array([0.0, 0.6]), np.array([0.0, 1.0])
    )
    series = prepare_preview_series(data, normalize=False)
    narrow = render_preview("ramp", series, normalized=False, viewport=(933, 237))
    wide = render_preview("ramp", series, normalized=False, viewport=(1254, 237))
    tall = render_preview("ramp", series, normalized=False, viewport=(1254, 326))
    high_dpi = render_preview(
        "ramp", series, normalized=False, viewport=(933, 237), device_pixel_ratio=1.5
    )

    assert (narrow.width, narrow.height) == (933, 237)
    assert (wide.width, wide.height) == (1254, 237)
    assert (tall.width, tall.height) == (1254, 326)
    assert (high_dpi.width, high_dpi.height) == (1400, 356)
    assert len(high_dpi.rgba) == 4 * 1400 * 356
    assert wide.plot_rect[2] > narrow.plot_rect[2] + 160
    assert tall.plot_rect[3] > wide.plot_rect[3] + 45
    assert high_dpi.xlim == narrow.xlim == (0.0, 1.0)
    assert tuple(p / 1.5 for p in high_dpi.plot_rect) == pytest.approx(
        narrow.plot_rect, abs=3
    )
