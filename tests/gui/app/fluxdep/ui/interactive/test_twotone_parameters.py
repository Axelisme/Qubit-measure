"""J3 parameter panel exercised with visible Qt inputs and synthetic spectra."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone_detect import (
    PeakSourceParams,
    Source2Params,
    TwoToneDetectorParams,
    TwoToneInputs,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver

_NFA = "fluxdep.picker.source1_nfa"
_THRESHOLD = "fluxdep.picker.source1_threshold"
_PROMINENCE = "fluxdep.picker.source1_prominence"
_SG_WINDOW = "fluxdep.picker.sg_window_mhz"
_MEDIAN_WINDOW = "fluxdep.picker.median_window_mhz"
_SLOPE_CAP = "fluxdep.picker.max_slope_mhz_per_trace"
_SOURCE2_SIGMA = "fluxdep.picker.smoothing_sigma_mhz"
_STATUS = "fluxdep.picker.status"
_FINISH = "fluxdep.picker.finish"
_MIN_SPACING = "fluxdep.picker.min_spacing_mhz"


@pytest.fixture
def picker(twotone_controller: Controller, qapp) -> Iterator[ComponentDriver]:
    yield from _show_picker(
        twotone_controller.interactive.begin_twotone_pick("two"), qapp
    )


@pytest.fixture
def short_picker(twotone_inputs: TwoToneInputs, qapp) -> Iterator[ComponentDriver]:
    base = twotone_inputs.spectrum
    inputs = TwoToneInputs(
        FluxPickInputs(base.signals[:5, :10], base.dev_values[:5], base.freqs[:10])
    )
    plugin = TwoTonePickPlugin(inputs)
    context = TwoTonePickContext(
        "short", plugin, plugin.open(ManualOwnerScheduler()), 0.9, 1.0
    )
    yield from _show_picker(context, qapp)


@pytest.fixture
def coarse_picker(qapp) -> Iterator[ComponentDriver]:
    devs = np.linspace(1.0, -1.0, 40)
    freqs = 4.0 + 0.04 * np.arange(25, dtype=np.float64)
    rng = np.random.default_rng(42)
    shape = (devs.size, freqs.size)
    signals = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    inputs = TwoToneInputs(FluxPickInputs(signals, devs, freqs))
    plugin = TwoTonePickPlugin(inputs)
    context = TwoTonePickContext(
        "coarse", plugin, plugin.open(ManualOwnerScheduler()), 0.9, 1.0
    )
    yield from _show_picker(context, qapp)


@pytest.fixture
def close_lines_picker(
    twotone_inputs: TwoToneInputs, qapp
) -> Iterator[ComponentDriver]:
    base = twotone_inputs.spectrum
    center = 4.835 + 0.3 * base.dev_values
    peak = np.exp(-0.5 * ((base.freqs[None, :] - center[:, None]) / 0.006) ** 2)
    inputs = TwoToneInputs(
        FluxPickInputs(base.signals + (11 + 8j) * peak, base.dev_values, base.freqs)
    )
    params = TwoToneDetectorParams(
        source2=Source2Params(peaks=PeakSourceParams(prominence=100.0))
    )
    plugin = TwoTonePickPlugin(inputs, params)
    context = TwoTonePickContext(
        "close-lines", plugin, plugin.open(ManualOwnerScheduler()), 0.9, 1.0
    )
    yield from _show_picker(context, qapp)


def _show_picker(context: TwoTonePickContext, qapp) -> Iterator[ComponentDriver]:
    widget = FindPointsWidget(context)
    widget.resize(1100, 700)
    widget.show()
    try:
        yield ComponentDriver(widget)
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def _number(picker: ComponentDriver, name: str) -> float:
    return float(picker.text_input(object_name=name).text)


def _ready(picker: ComponentDriver) -> None:
    qt_until(lambda: picker.observe(object_name=_FINISH).enabled, label="J3 projection")


def _point_summary(picker: ComponentDriver) -> str:
    return picker.observe(object_name=_STATUS).text.split(" · Erased cells:", 1)[0]


def test_source1_tab_still_shows_both_lines_after_increasing_min_spacing(
    close_lines_picker: ComponentDriver, tmp_path: Path
) -> None:
    picker = close_lines_picker
    _ready(picker)
    picker.screenshot(tmp_path / "01-before-spacing.png")
    before = _point_summary(picker)

    picker.enter_text(value="50", object_name=_MIN_SPACING)
    _ready(picker)
    picker.screenshot(tmp_path / "02-after-spacing.png")
    merged_count = int(_point_summary(picker).split(" · ")[0].removeprefix("Points: "))
    before_count = int(before.split(" · ")[0].removeprefix("Points: "))
    assert merged_count < before_count

    picker.select_tab("Source 1")
    _ready(picker)
    picker.screenshot(tmp_path / "03-source1-candidates.png")
    assert _point_summary(picker) == before


def test_source2_smoothing_width_accepts_implicit_default_and_reset(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(picker)
    picker.select_tab("Source 2")
    picker.screenshot(tmp_path / "01-default-sigma.png")
    assert picker.observe(object_name=_SOURCE2_SIGMA).fully_visible
    default = _number(picker, _SOURCE2_SIGMA)
    assert default == 10.0  # Two bins on the fixture's 5 MHz grid.

    picker.enter_text(value="17.5", object_name=_SOURCE2_SIGMA)
    _ready(picker)
    picker.screenshot(tmp_path / "02-explicit-sigma.png")
    assert _number(picker, _SOURCE2_SIGMA) == 17.5

    picker.enter_text(value="", object_name=_SOURCE2_SIGMA)
    _ready(picker)
    picker.screenshot(tmp_path / "03-implicit-sigma.png")
    assert _number(picker, _SOURCE2_SIGMA) == default

    picker.enter_text(value="12.5", object_name=_SOURCE2_SIGMA)
    _ready(picker)
    picker.screenshot(tmp_path / "04-before-reset.png")
    assert _number(picker, _SOURCE2_SIGMA) == 12.5

    picker.click("Reset source 2")
    _ready(picker)
    picker.screenshot(tmp_path / "05-reset-sigma.png")
    assert _number(picker, _SOURCE2_SIGMA) == default


def test_source1_nfa_threshold_rejection_and_window_points(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(picker)
    points_before = _point_summary(picker)
    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "01a-signal-defaults.png")
    assert _number(picker, _SG_WINDOW) == 25.0
    assert _number(picker, _MEDIAN_WINDOW) == 100.0
    assert picker.observe(object_name="fluxdep.picker.sg_window_points").text == "5 pts"
    assert (
        picker.observe(object_name="fluxdep.picker.median_window_points").text
        == "21 pts"
    )
    picker.select_tab("Source 2")
    picker.screenshot(tmp_path / "01b-source2-defaults.png")
    assert _number(picker, _SLOPE_CAP) == 670.0
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "01c-source1-defaults.png")

    picker.enter_text(value="-3", object_name=_NFA)
    _ready(picker)
    picker.screenshot(tmp_path / "02-nfa.png")
    assert _number(picker, _THRESHOLD) == pytest.approx(1.49633, abs=1e-5)
    assert _point_summary(picker) != points_before

    picker.enter_text(value="0.5", object_name=_PROMINENCE)
    _ready(picker)
    picker.screenshot(tmp_path / "03-manual-prominence.png")
    assert _number(picker, _PROMINENCE) == 0.5

    picker.enter_text(value="5", object_name=_THRESHOLD)
    _ready(picker)
    picker.screenshot(tmp_path / "04-threshold.png")
    prominence = _number(picker, _PROMINENCE)
    summary = picker.observe(object_name=_STATUS).text
    noise = float(summary.split("noise ", 1)[1].split()[0])
    assert prominence == pytest.approx(5 - noise, abs=0.005)
    assert prominence != 0.5
    nfa_exponent = _number(picker, _NFA)
    assert nfa_exponent == pytest.approx(6.88497, abs=1e-5)

    picker.enter_text(value="-5", object_name=_NFA)
    _ready(picker)
    picker.screenshot(tmp_path / "05-rejected-nfa.png")
    assert "Enter x in [-3.97" in picker.observe(object_name=_STATUS).text
    assert _number(picker, _NFA) == -5
    assert _number(picker, _THRESHOLD) == 5
    assert _number(picker, _PROMINENCE) == prominence

    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "06-signal-before-edit.png")
    picker.enter_text(value="35", object_name=_SG_WINDOW)
    _ready(picker)
    picker.screenshot(tmp_path / "07-sg-window.png")
    assert picker.observe(object_name="fluxdep.picker.sg_window_points").text == "7 pts"

    picker.select_tab("Display")
    picker.screenshot(tmp_path / "08-display-merge.png")
    assert picker.observe(object_name="fluxdep.picker.extent_traces").fully_visible
    assert picker.observe(object_name=_FINISH).fully_visible


@pytest.mark.parametrize(
    ("tab", "button", "field", "changed", "untouched_tab", "untouched_field", "other"),
    [
        (
            "Signal",
            "Reset signal processing",
            "sg_window_mhz",
            "35",
            "Source 1",
            "source1_max_fwhm_mhz",
            "31",
        ),
        (
            "Source 1",
            "Reset source 1",
            "source1_max_fwhm_mhz",
            "31",
            "Source 2",
            "clip",
            "2",
        ),
        ("Source 2", "Reset source 2", "clip", "2", "Signal", "sg_window_mhz", "35"),
        (
            "Display",
            "Reset merge",
            "min_spacing_mhz",
            "25",
            "Signal",
            "sg_window_mhz",
            "35",
        ),
    ],
)
def test_reset_changes_only_its_group_in_one_undo_step(
    picker: ComponentDriver,
    tmp_path: Path,
    tab: str,
    button: str,
    field: str,
    changed: str,
    untouched_tab: str,
    untouched_field: str,
    other: str,
) -> None:
    _ready(picker)
    field = f"fluxdep.picker.{field}"
    untouched_field = f"fluxdep.picker.{untouched_field}"
    picker.select_tab(untouched_tab)
    picker.screenshot(tmp_path / "01-other-group-selected.png")
    picker.enter_text(value=other, object_name=untouched_field)
    _ready(picker)
    picker.screenshot(tmp_path / "02-other-group-edited.png")
    picker.select_tab(tab)
    picker.screenshot(tmp_path / "03-reset-group-selected.png")
    default = _number(picker, field)
    picker.enter_text(value=changed, object_name=field)
    _ready(picker)
    picker.screenshot(tmp_path / "04-reset-group-edited.png")
    assert _number(picker, field) == float(changed) != default
    picker.click(button)
    _ready(picker)
    picker.screenshot(tmp_path / "05-group-reset.png")
    assert _number(picker, field) == default
    picker.select_tab(untouched_tab)
    picker.screenshot(tmp_path / "06-other-group-unchanged.png")
    assert _number(picker, untouched_field) == float(other)
    picker.click("Undo (Ctrl+Z)")
    _ready(picker)
    picker.screenshot(tmp_path / "07-group-undo.png")
    assert _number(picker, untouched_field) == float(other)
    picker.select_tab(tab)
    picker.screenshot(tmp_path / "08-group-edit-restored.png")
    assert _number(picker, field) == float(changed)


def test_parameter_edit_then_immediate_erase_keeps_both_changes(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(picker)
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "01-before-edit.png")
    spectrum = "fluxdep.picker.spectrum"
    start = picker.plot_point(-0.3, 4.71, object_name=spectrum)
    end = picker.plot_point(0.3, 4.89, object_name=spectrum)

    picker.enter_text(value="-3", object_name=_NFA)
    picker.drag_at(start, end)
    _ready(picker)
    picker.screenshot(tmp_path / "02-after-edit-and-erase.png")

    status = picker.observe(object_name=_STATUS).text
    assert int(status.split("Hidden: ", 1)[1].split()[0]) > 0
    assert int(status.split("Erased cells: ", 1)[1].split()[0]) > 0
    assert _number(picker, _NFA) == -3.0
    assert _number(picker, _THRESHOLD) == pytest.approx(1.49633, abs=1e-5)

    picker.click(object_name="fluxdep.picker.undo")
    _ready(picker)
    picker.screenshot(tmp_path / "03-undo-only-the-erase.png")
    assert "Erased cells: 0" in picker.observe(object_name=_STATUS).text
    assert _number(picker, _NFA) == -3.0


def test_extreme_threshold_and_nfa_edits_report_each_fields_range(
    picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(picker)
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "01-before-extreme-values.png")
    picker.enter_text(value="27", object_name=_THRESHOLD)
    _ready(picker)
    picker.screenshot(tmp_path / "02-representable-threshold.png")
    assert _number(picker, _THRESHOLD) == 27
    exponent = _number(picker, _NFA)
    assert 300 < exponent < 323

    picker.enter_text(value="30", object_name=_THRESHOLD)
    _ready(picker)
    picker.screenshot(tmp_path / "03-rejected-threshold.png")
    status = picker.observe(object_name=_STATUS).text
    assert "Threshold (σ): Enter a threshold in [0, 27." in status
    threshold_limit = status.split("in [0, ", 1)[1].split("]", 1)[0]
    assert _number(picker, _THRESHOLD) == 30
    assert _number(picker, _NFA) == exponent

    for index, out_of_range in enumerate(("-5", "324"), start=4):
        picker.enter_text(value=out_of_range, object_name=_NFA)
        _ready(picker)
        picker.screenshot(tmp_path / f"0{index}-rejected-exponent.png")
        status = picker.observe(object_name=_STATUS).text
        assert "Enter x in [-3.97" in status
        assert ", 323.3" in status
        assert _number(picker, _NFA) == float(out_of_range)
    exponent_limit = status.split(", ", 1)[1].split("]", 1)[0]

    picker.enter_text(value=threshold_limit, object_name=_THRESHOLD)
    _ready(picker)
    picker.screenshot(tmp_path / "06-accepted-upper-limits.png")
    assert _number(picker, _THRESHOLD) == float(threshold_limit)
    assert (
        _number(picker, _NFA) == 324
    )  # A different field's success leaves this error.
    assert "Enter x" in picker.observe(object_name=_NFA).tooltip

    picker.enter_text(value=exponent_limit, object_name=_NFA)
    _ready(picker)
    picker.screenshot(tmp_path / "07-accepted-exponent-limit.png")
    assert _number(picker, _NFA) == float(exponent_limit)
    assert "Enter x in" not in picker.observe(object_name=_NFA).tooltip


def test_short_spectrum_disables_unavailable_threshold_and_rejects_invalid_sg(
    short_picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(short_picker)
    assert _point_summary(short_picker) == "Points: 0 · Hidden: 0"
    for source in (1, 2):
        short_picker.select_tab(f"Source {source}")
        short_picker.screenshot(tmp_path / f"0{source}-no-interior.png")
        field = short_picker.observe(
            object_name=f"fluxdep.picker.source{source}_threshold"
        )
        assert not field.enabled
        assert field.text == ""

    short_picker.select_tab("Signal")
    short_picker.screenshot(tmp_path / "03-signal.png")
    assert _number(short_picker, _MEDIAN_WINDOW) == 50.0
    assert (
        short_picker.observe(object_name="fluxdep.picker.median_window_points").text
        == "5 pts"
    )
    normal_tip = short_picker.observe(object_name=_SG_WINDOW).tooltip
    short_picker.enter_text(value="1", object_name=_SG_WINDOW)
    qt_until(
        lambda: "SG 1 and median" in short_picker.observe(object_name=_STATUS).text,
        label="invalid SG window rejected",
    )
    short_picker.screenshot(tmp_path / "04-rejected-sg.png")
    rejected = short_picker.observe(object_name=_SG_WINDOW)
    assert rejected.text == "1"
    assert rejected.tooltip == short_picker.observe(object_name=_STATUS).text
    assert short_picker.observe(object_name=_FINISH).enabled

    short_picker.select_tab("Display")
    _ready(short_picker)
    short_picker.screenshot(tmp_path / "05-other-tab.png")
    short_picker.select_tab("Signal")
    _ready(short_picker)
    short_picker.screenshot(tmp_path / "06-rejected-value-preserved.png")
    assert short_picker.observe(object_name=_SG_WINDOW).text == "1"
    assert short_picker.observe(object_name=_SG_WINDOW).tooltip == rejected.tooltip
    assert short_picker.observe(object_name=_STATUS).text == rejected.tooltip

    short_picker.enter_text(value="25", object_name=_SG_WINDOW)
    _ready(short_picker)
    short_picker.screenshot(tmp_path / "07-accepted-sg.png")
    assert "SG 1 and median" not in short_picker.observe(object_name=_STATUS).text
    assert short_picker.observe(object_name=_SG_WINDOW).tooltip == normal_tip

    short_picker.enter_text(value="abc", object_name=_SG_WINDOW)
    short_picker.screenshot(tmp_path / "08-rejected-text.png")
    assert short_picker.observe(object_name=_SG_WINDOW).text == "abc"
    assert "could not convert" in short_picker.observe(object_name=_SG_WINDOW).tooltip

    short_picker.click("Reset signal processing")
    _ready(short_picker)
    short_picker.screenshot(tmp_path / "09-reset-sg.png")
    assert _number(short_picker, _SG_WINDOW) == 25.0
    assert short_picker.observe(object_name=_SG_WINDOW).tooltip == normal_tip
    assert short_picker.observe(object_name=_STATUS).text.startswith("Points: 0")


def test_coarse_short_spectrum_shows_effective_widths_for_implicit_windows(
    coarse_picker: ComponentDriver, tmp_path: Path
) -> None:
    _ready(coarse_picker)
    coarse_picker.select_tab("Signal")
    coarse_picker.screenshot(tmp_path / "01-coarse-signal-defaults.png")

    assert _number(coarse_picker, _SG_WINDOW) == 200.0
    assert _number(coarse_picker, _MEDIAN_WINDOW) == 40.0
    assert (
        coarse_picker.observe(object_name="fluxdep.picker.sg_window_points").text
        == "5 pts"
    )
    assert (
        coarse_picker.observe(object_name="fluxdep.picker.median_window_points").text
        == "1 pts"
    )
    coarse_picker.select_tab("Source 2")
    coarse_picker.screenshot(tmp_path / "02-coarse-source2-defaults.png")
    assert _number(coarse_picker, _SLOPE_CAP) == 200.0
    assert _number(coarse_picker, _SOURCE2_SIGMA) == 80.0
