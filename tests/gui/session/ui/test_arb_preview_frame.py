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
