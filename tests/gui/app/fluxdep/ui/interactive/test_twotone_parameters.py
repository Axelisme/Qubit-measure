from collections.abc import Callable, Iterator
from dataclasses import replace
from math import nan
from typing import Literal

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy.QtWidgets import QLabel, QLineEdit, QWidget
from zcu_tools.analysis.fluxdep.twotone.detect import (
    PeakSourceParams,
    Source2Scan,
    SourceDetection,
    SourcePoints,
    TwoToneDetectorParams,
    TwoToneSignal,
)
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_display import (
    DetectionTab,
    TwoToneDisplayPanel,
)
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_histogram import TwoToneHistogram
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_parameters import (
    TwoToneParameterFields,
)
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview import (
    TwoTonePreviewResults,
)
from zcu_tools.gui.lifetime import LifetimeScope

from tests.gui.app.fluxdep._window import picker_control


def _type(field: QLineEdit, text: str) -> None:
    field.setText(text)
    field.setModified(True)
    field.editingFinished.emit()


def _source(tests: float = 100) -> SourceDetection:
    points = SourcePoints(
        *(np.empty(0, dtype=t) for t in (np.int64, np.int64, float, float))
    )
    return SourceDetection(3.0, 2.0, 1.0, tests, points)


@pytest.fixture
def fields(
    qapp,
) -> Iterator[
    tuple[TwoToneParameterFields, list[TwoToneDetectorParams], list[ValueError]]
]:
    submitted: list[TwoToneDetectorParams] = []
    rejected: list[ValueError] = []
    scope = LifetimeScope()

    def execute(run: Callable[[], object]) -> None:
        run()

    form = TwoToneParameterFields(
        scope,
        submitted.append,
        rejected.append,
        40,
        lambda _: None,
        execute=execute,
    )
    yield form, submitted, rejected
    scope.close()
    for box in (form.signal, form.source1, form.source2, form.merge):
        box.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("source", ["source1", "source2"])
@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("nfa", "1", 0.1),
        ("threshold", "2", 1.831563888873418),
        ("threshold", "0", 100.0),
    ],
)
def test_nfa_and_threshold_convert_and_reset_prominence(
    fields,
    source: Literal["source1", "source2"],
    name: str,
    value: str,
    expected: float,
):
    form, submitted, rejected = fields
    defaults = TwoToneDetectorParams()
    if source == "source1":
        params = replace(defaults, source1=PeakSourceParams(nfa=1, prominence=7))
        box, preview = form.source1, TwoTonePreviewResults(source1=_source())
    else:
        params = replace(
            defaults,
            source2=replace(
                defaults.source2, peaks=PeakSourceParams(nfa=1, prominence=7)
            ),
        )
        box, preview = form.source2, TwoTonePreviewResults(source2=_source())
    form.project(params, source, preview)
    assert float(
        picker_control(box, f"{source}_threshold", QLineEdit).text()
    ) == pytest.approx(2.145966)
    _type(picker_control(box, f"{source}_{name}", QLineEdit), value)
    assert not rejected
    (changed,) = submitted
    edited = changed.source1 if source == "source1" else changed.source2.peaks
    assert edited.nfa == pytest.approx(expected)
    assert edited.prominence is None
    # Nothing but the edited source moved.
    assert replace(changed, **{source: getattr(params, source)}) == params
    form.project(changed, source, preview)
    prominence = picker_control(box, f"{source}_prominence", QLineEdit)
    assert float(prominence.text()) == 2.0


@pytest.mark.parametrize(
    ("name", "text", "reason"),
    [
        ("nfa", "-3", "Enter x in [-2.0,"),
        ("nfa", "324", "Enter x in [-2.0,"),
        ("threshold", "-1", "Enter a threshold in [0,"),
        ("threshold", "28", "Enter a threshold in [0,"),
    ],
)
def test_nfa_and_threshold_reject_values_outside_representable_range(
    fields, name: str, text: str, reason: str
):
    form, submitted, rejected = fields
    form.project(
        TwoToneDetectorParams(), "source1", TwoTonePreviewResults(source1=_source())
    )
    field = picker_control(form.source1, f"source1_{name}", QLineEdit)
    _type(field, text)
    assert field.text() == text
    assert reason in field.toolTip()
    assert reason in str(rejected[0])
    assert not submitted


@pytest.mark.parametrize("pending", [True, False])
def test_missing_or_zero_test_count_disables_threshold(fields, pending: bool):
    form, submitted, _ = fields
    no_tests = replace(_source(0), threshold=nan, noise_level=nan, prominence=nan)
    form.project(
        TwoToneDetectorParams(),
        "source1",
        TwoTonePreviewResults(source1=None if pending else no_tests),
    )
    threshold = picker_control(form.source1, "source1_threshold", QLineEdit)
    assert not threshold.isEnabled()
    assert threshold.text() == ""
    assert (
        picker_control(form.source1, "source1_nfa", QLineEdit).isEnabled()
        is not pending
    )
    _type(threshold, "4")
    assert not submitted


def test_form_shows_effective_widths_in_bins_and_mhz_without_writing_rounded_values(
    fields,
):
    form, submitted, _ = fields
    values = np.zeros((3, 5), dtype=np.float32)
    preview = TwoTonePreviewResults(
        signal=TwoToneSignal(5, 1, 2, values), scan=Source2Scan(2.0, 5, values)
    )
    params = TwoToneDetectorParams()
    form.project(params, "signal", preview)
    for key, mhz, bins in (
        ("sg_window", "200", "5 pts"),
        ("median_window", "40", "1 pts"),
    ):
        assert picker_control(form.signal, key + "_mhz", QLineEdit).text() == mhz
        assert picker_control(form.signal, key + "_points", QLabel).text() == bins
    form.project(params, "source2", preview)
    assert picker_control(form.source2, "smoothing_sigma_mhz", QLineEdit).text() == "80"
    precise = replace(
        params,
        signal=replace(
            params.signal, sg_window_mhz=240.000114, median_window_mhz=159.99987
        ),
        source2=replace(params.source2, max_slope_mhz_per_trace=659.99941),
    )
    form.project(precise, "signal", preview)
    _assert_unmodified(form.signal, "sg_window_mhz", "240")
    _assert_unmodified(form.signal, "median_window_mhz", "160")
    form.project(precise, "source2", preview)
    _assert_unmodified(form.source2, "max_slope_mhz_per_trace", "659.999")
    assert not submitted


def _assert_unmodified(box: QWidget, name: str, text: str) -> None:
    field = picker_control(box, name, QLineEdit)
    assert field.text() == text
    field.editingFinished.emit()


@pytest.fixture
def display(qapp) -> Iterator[TwoToneDisplayPanel]:
    scope = LifetimeScope()
    panel = TwoToneDisplayPanel(scope, lambda: None, lambda: None, lambda _n, _v: None)
    yield panel
    scope.close()
    for widget in (
        panel,
        panel.signal_background,
        panel.signal_histogram,
        panel.source1_histogram,
        panel.source2_histogram,
        panel.origin,
        panel.erased_area,
    ):
        widget.deleteLater()
    qapp.processEvents()


def test_gray_limits_are_independent_per_background_and_shared_by_signal_and_display(
    display: TwoToneDisplayPanel,
):
    values = np.arange(5, dtype=np.float32)
    upper = picker_control(display, "gray_upper", QLineEdit)
    ranges: tuple[tuple[Literal["z", "S", "mag"], float], ...] = (
        ("z", 13.0),
        ("S", 19.0),
        ("mag", 24.0),
    )
    for signal, limit in ranges:
        display.project(
            DetectionTab.DISPLAY, signal, values, _source() if signal != "mag" else None
        )
        assert display.options(DetectionTab.DISPLAY, hide_points=False).signal == signal
        _type(upper, str(limit))
        display.cycle_background()
    for signal, limits in (
        ("z", (2.0, 13.0)),
        ("S", (2.0, 19.0)),
        ("mag", (0.04, 24.0)),
    ):
        for tab in (DetectionTab.SIGNAL, DetectionTab.DISPLAY):
            options = display.options(tab, hide_points=False)
            assert options.signal == signal
            assert options.value_range == pytest.approx(limits)
        display.cycle_background()


@pytest.mark.parametrize(
    ("newer", "expected"),
    [("none", (3.0, 5.0)), ("cancel", (2.0, 13.0)), ("gray", (2.0, 14.0))],
)
def test_source_gray_reset_applies_only_if_still_current(
    display: TwoToneDisplayPanel,
    newer: Literal["none", "cancel", "gray"],
    expected: tuple[float, float],
):
    values = np.arange(5, dtype=np.float32)
    display.project(DetectionTab.SOURCE1, "z", values, _source())
    upper = picker_control(display, "gray_upper", QLineEdit)
    _type(upper, "13")
    display.reset_source_range("z")
    display.project(DetectionTab.SOURCE1, "z", None, None)
    assert display.options(DetectionTab.SOURCE1, hide_points=False).value_range == (
        2.0,
        13.0,
    )
    if newer == "cancel":
        display.cancel_pending_resets()
    elif newer == "gray":
        _type(upper, "14")
    display.project(
        DetectionTab.SOURCE1, "z", values, replace(_source(), threshold=5, prominence=4)
    )
    assert (
        display.options(DetectionTab.SOURCE1, hide_points=False).value_range == expected
    )


def test_histogram_preserves_typical_values_and_explicit_cuts_but_noise_cannot_drag(
    qapp,
):
    gray: list[tuple[int, float]] = []
    thresholds: list[float] = []
    scope = LifetimeScope()
    hist = TwoToneHistogram(
        scope,
        "histogram",
        lambda bound, value: gray.append((bound, value)),
        thresholds.append,
    )
    try:
        (axes,) = hist.figure.axes
        values = np.r_[np.linspace(0, 4, 200), 1000].astype(np.float32)
        hist.set_distribution(values, label="|z| (σ)")
        assert axes.get_xlim() == pytest.approx((0, 4))
        hist.set_distribution(values, label="|z| (σ)", threshold=3, noise=1)
        assert axes.get_xlim() == pytest.approx((0, 6))
        hist.set_limits((-2, 12))
        assert axes.get_xlim() == pytest.approx((-2.12, 12.12))
        hist.draw()
        for name, x in (
            ("button_press_event", 1),
            ("motion_notify_event", 2),
            ("button_release_event", 2),
        ):
            px, py = axes.transData.transform((x, 4))
            ev = MouseEvent(name, hist, px, py, button=MouseButton.LEFT)
            hist.callbacks.process(name, ev)
        assert not gray and not thresholds
    finally:
        scope.close()
        hist.deleteLater()
        qapp.processEvents()
