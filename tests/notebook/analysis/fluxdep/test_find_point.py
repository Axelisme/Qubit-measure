"""The Notebook picker exposes the shared TwoTone result through its widgets."""

from collections.abc import Iterator
from dataclasses import replace

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pytest
from ipympl.backend_nbagg import Canvas
from matplotlib.backend_bases import MouseButton, MouseEvent
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import (
    PeakSourceParams,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)
from zcu_tools.notebook.analysis.fluxdep import InteractiveFindPoints
from zcu_tools.notebook.analysis.fluxdep.interactive import find_point


@pytest.fixture
def spectrum() -> FluxPickInputs:
    rng = np.random.default_rng(42)
    bins = np.arange(241, dtype=np.float64)
    devs = np.linspace(0.2, -0.2, 12)
    freqs = 4.0 + 0.001 * bins
    signals = rng.normal(size=(devs.size, bins.size)) + 1j * rng.normal(
        size=(devs.size, bins.size)
    )
    signals += (12.0 + 8.0j) * np.exp(-0.5 * ((bins - 120) / 1.5) ** 2)
    return FluxPickInputs(signals, devs, freqs)


@pytest.fixture
def displayed(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[widgets.VBox]]:
    published: list[widgets.VBox] = []
    # The Notebook display sink is not available in pytest; capture its public widget tree.
    monkeypatch.setattr(find_point, "display", published.append)
    backend = plt.get_backend()
    plt.switch_backend("module://ipympl.backend_nbagg")
    before = set(plt.get_fignums())
    try:
        yield published
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
        plt.switch_backend(backend)


def test_picker_starts_with_the_same_sorted_points_as_the_detector(
    spectrum: FluxPickInputs, displayed: list[widgets.VBox]
) -> None:
    expected_devs, expected_freqs = detect_twotone(TwoToneInputs(spectrum)).points
    assert expected_freqs.size > 0

    picker = InteractiveFindPoints(
        spectrum.signals, spectrum.dev_values, spectrum.freqs
    )

    devs, freqs = picker.get_positions()
    np.testing.assert_array_equal(devs, expected_devs)
    np.testing.assert_array_equal(freqs, expected_freqs)


def test_picker_rejects_a_zero_width(
    spectrum: FluxPickInputs, displayed: list[widgets.VBox]
) -> None:
    with pytest.raises(ValueError, match="brush_width"):
        InteractiveFindPoints(
            spectrum.signals, spectrum.dev_values, spectrum.freqs, brush_width=0
        )
    assert displayed == []


def _widget_tree(widget: widgets.Widget) -> Iterator[widgets.Widget]:
    yield widget
    if isinstance(widget, widgets.Box):
        for child in widget.children:
            yield from _widget_tree(child)


def test_picker_opens_without_search_cells_and_keeps_nfa_controls_disabled(
    spectrum: FluxPickInputs, displayed: list[widgets.VBox]
) -> None:
    picker = InteractiveFindPoints(
        spectrum.signals[:, :10], spectrum.dev_values, spectrum.freqs[:10]
    )

    editors = [
        w
        for w in _widget_tree(displayed[0])
        if isinstance(w, widgets.BoundedFloatText) and " NFA " in w.description
    ]
    assert len(editors) == 2
    assert all(editor.disabled for editor in editors)
    devs, freqs = picker.get_positions()
    assert devs.size == freqs.size == 0


def test_default_erase_click_removes_nearby_points_and_fill_can_restore_them(
    spectrum: FluxPickInputs, displayed: list[widgets.VBox]
) -> None:
    picker = InteractiveFindPoints(
        spectrum.signals, spectrum.dev_values, spectrum.freqs
    )
    before_devs, before_freqs = picker.get_positions(finish=False)
    canvas = next(w for w in _widget_tree(displayed[0]) if isinstance(w, Canvas))
    (axes,) = canvas.figure.axes
    canvas.draw()
    index = before_freqs.size // 2
    x, y = axes.transData.transform((before_devs[index], before_freqs[index]))
    event = MouseEvent("button_press_event", canvas, x, y, MouseButton.LEFT)
    canvas.callbacks.process("button_press_event", event)

    erased_devs, erased_freqs = picker.get_positions(finish=False)
    assert 0 < erased_freqs.size < before_freqs.size
    assert not np.any(
        (erased_devs == before_devs[index]) & (erased_freqs == before_freqs[index])
    )

    children = list(_widget_tree(displayed[0]))
    perform = next(
        w
        for w in children
        if isinstance(w, widgets.Button) and w.description == "Perform on All"
    )
    operation = next(w for w in children if isinstance(w, widgets.Dropdown))
    perform.click()
    assert picker.get_positions(finish=False)[0].size == 0
    operation.label = "Select"
    perform.click()
    done = next(
        w
        for w in children
        if isinstance(w, widgets.Button) and w.description == "Finish"
    )
    done.click()
    operation.label = "Erase"
    perform.click()
    final_devs, final_freqs = picker.get_positions()
    np.testing.assert_array_equal(final_devs, before_devs)
    np.testing.assert_array_equal(final_freqs, before_freqs)


def test_lowering_the_source1_exponent_visibly_relaxes_detection(
    spectrum: FluxPickInputs, displayed: list[widgets.VBox]
) -> None:
    params = TwoToneDetectorParams(source1=PeakSourceParams(nfa=0.1, prominence=0.5))
    picker = InteractiveFindPoints(
        spectrum.signals, spectrum.dev_values, spectrum.freqs, params=params
    )
    _, before_freqs = picker.get_positions(finish=False)
    source1 = next(
        (
            w
            for w in _widget_tree(displayed[0])
            if isinstance(w, (widgets.FloatText, widgets.BoundedFloatText))
            and w.description.startswith("Source 1")
        ),
        None,
    )
    assert source1 is not None, "The picker must expose a source-1 NFA control"
    assert source1.value == pytest.approx(1.0)
    source1.value = -2.0
    expected_params = replace(params, source1=replace(params.source1, nfa=100.0))
    expected = detect_twotone(TwoToneInputs(spectrum), expected_params)

    devs, freqs = picker.get_positions()
    assert freqs.size > before_freqs.size
    np.testing.assert_array_equal(devs, expected.points[0])
    np.testing.assert_array_equal(freqs, expected.points[1])
