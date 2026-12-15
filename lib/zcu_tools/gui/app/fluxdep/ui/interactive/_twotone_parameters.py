"""Qt editing and presentation of TwoTone detector parameters."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from typing import Literal

from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.twotone import (
    exponent_to_nfa,
    nfa_exponent_bounds,
    nfa_to_exponent,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    DEFAULT_SOURCE2_SIGMA_BINS,
    MergeParams,
    PeakSourceParams,
    SignalProcessingParams,
    Source2Params,
    SourceDetection,
    TwoToneDetectorParams,
)
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.input_feedback import RejectionLineEdit

from ._twotone_preview import TwoTonePreviewResults
from .base import picker_object_name

_Source = Literal[1, 2]
ParameterGroup = Literal["signal", "source1", "source2", "merge"]


class TwoToneParameterFields:
    """Build and project the four detector forms; the picker commits edits.

    `signal`, `source1`, `source2`, and `merge` are widgets ready to place in
    their respective tabs. Their inputs submit through the supplied callbacks.
    """

    def __init__(
        self,
        scope: LifetimeScope,
        submit: Callable[[TwoToneDetectorParams], None],
        reject: Callable[[ValueError], None],
        bin_width_mhz: float,
        reset: Callable[[ParameterGroup], None],
        *,
        execute: Callable[[Callable[[], object]], None],
    ) -> None:
        """Submit detector edits within the caller's UI error boundary, execute.

        ``submit`` raises InvalidInputError on rejected settings. A rejection
        preserves the input and calls ``reject`` with the reason for the status
        line. ``reset`` receives the group to restore; the caller owns defaults.
        Supply ``bin_width_mhz`` to show effective implicit detector settings.
        """
        self._scope = scope
        self._submit = submit
        self._reject = reject
        self._execute = execute
        self._bin_width_mhz = bin_width_mhz
        self._params = TwoToneDetectorParams()
        self._sources: dict[_Source, SourceDetection] = {}
        self._fields: dict[str, RejectionLineEdit] = {}
        self._points: dict[str, QtWidgets.QLabel] = {}
        self.signal = QtWidgets.QGroupBox("Signal processing")
        self.source1 = QtWidgets.QGroupBox("Source 1 (|z|)")
        self.source2 = QtWidgets.QGroupBox("Source 2 (S)")
        self.merge = QtWidgets.QGroupBox("Merge")
        signal = _form(self.signal)
        source1 = _form(self.source1)
        source2 = _form(self.source2)
        merge = _form(self.merge)
        self._add_signal_rows(signal)
        self._add_peak_rows(source1, 1)
        self._add_source2_rows(source2)
        self._add_merge_rows(merge)
        buttons: tuple[tuple[QtWidgets.QFormLayout, str, ParameterGroup], ...] = (
            (signal, "Reset signal processing", "signal"),
            (source1, "Reset source 1", "source1"),
            (source2, "Reset source 2", "source2"),
            (merge, "Reset merge", "merge"),
        )
        for form, name, group in buttons:
            button = QtWidgets.QPushButton(name)
            form.addRow("", button)
            scope.connect(button.clicked, partial(reset, group))

    def _add_signal_rows(self, form: QtWidgets.QFormLayout) -> None:
        self._add_field(
            form,
            "sg_window_mhz",
            "SG window (MHz)",
            "Savitzky–Golay smoothing width along each trace. The effective width "
            "also sets how many bins are excluded at each frequency edge. Enter "
            "at least 3 bins or leave blank for the default of 5 bins.",
            lambda text: self._set_signal(
                replace(self._params.signal, sg_window_mhz=_optional_float(text))
            ),
        )
        self._add_field(
            form,
            "median_window_mhz",
            "Median window (MHz)",
            "Window for estimating AR(2) whitening and subtracting the sliding "
            "median background. Leave blank for the larger of 50 MHz and 5% of "
            "the frequency span. The point count shows the width after truncation.",
            lambda text: self._set_signal(
                replace(self._params.signal, median_window_mhz=_optional_float(text))
            ),
        )

    def _add_peak_rows(self, form: QtWidgets.QFormLayout, source: _Source) -> None:
        key = f"source{source}"
        signal = "|z|" if source == 1 else "S"
        self._add_field(
            form,
            f"{key}_nfa",
            "NFA = 10⁻ˣ (enter x)",
            "Enter x, not NFA. For example, x = 3 means 0.001 expected false alarms "
            "across the spectrum. Raising x raises the height cutoff.",
            lambda text: self._edit_nfa(source, float(text)),
        )
        self._add_field(
            form,
            f"{key}_threshold",
            "Threshold (σ)",
            f"Peak height cutoff on {signal}. This is another way to set NFA using "
            "the most recent test count for this source. Zero allows all heights.",
            lambda text: self.set_threshold(source, float(text)),
        )
        self._add_field(
            form,
            f"{key}_prominence",
            "Prominence (σ)",
            "How far a peak must rise above its surrounding valleys. Changing the "
            "threshold or clearing this field resets it to threshold minus noise level.",
            lambda text: self._set_peaks(
                source, replace(self._peaks(source), prominence=_optional_float(text))
            ),
        )
        self._add_field(
            form,
            f"{key}_max_fwhm_mhz",
            "Max FWHM (MHz)",
            f"Reject peaks on {signal} wider than this limit. Measure each width "
            "at half its prominence, not half its absolute height.",
            lambda text: self._set_peaks(
                source, replace(self._peaks(source), max_fwhm_mhz=float(text))
            ),
        )

    def _add_source2_rows(self, form: QtWidgets.QFormLayout) -> None:
        self._add_peak_rows(form, 2)
        self._add_field(
            form,
            "smoothing_sigma_mhz",
            "Gaussian smoothing σ (MHz)",
            "Smooth along frequency to accumulate weak lines. Enter a positive "
            "standard deviation or leave blank for two frequency bins.",
            lambda text: self._set_source2(
                replace(self._params.source2, smoothing_sigma_mhz=_optional_float(text))
            ),
        )
        self._add_field(
            form,
            "min_cell_amplitude",
            "Min cell mean (σ)",
            "Require this average strength per cell along the line, so long weak "
            "traces cannot qualify on their summed strength alone.",
            lambda text: self._set_source2(
                replace(self._params.source2, min_cell_amplitude=float(text))
            ),
        )
        self._add_field(
            form,
            "max_slope_mhz_per_trace",
            "Slope cap (MHz/trace)",
            "Maximum frequency shift between neighboring traces in the line scan. "
            "Leave blank for the spectrum-dependent default.",
            lambda text: self._set_source2(
                replace(
                    self._params.source2, max_slope_mhz_per_trace=_optional_float(text)
                )
            ),
        )
        self._add_field(
            form,
            "clip",
            "Clip height (σ)",
            "Cap each cell's amplitude in spectrum-wide noise units so a single "
            "strong cell cannot dominate a line.",
            lambda text: self._set_source2(
                replace(self._params.source2, clip=float(text))
            ),
        )

    def _add_merge_rows(self, form: QtWidgets.QFormLayout) -> None:
        self._add_field(
            form,
            "min_spacing_mhz",
            "Min spacing (MHz)",
            "Keep all merged points on the same trace at least this far apart. "
            "Source 1 takes priority over Source 2. Within each source, the "
            "highest-scoring point wins (|z| for Source 1; S for Source 2).",
            lambda text: self._set_merge(
                replace(self._params.merge, min_spacing_mhz=float(text))
            ),
        )
        self._add_field(
            form,
            "extent_traces",
            "Extent (traces)",
            "Do not add a source 2 point around a strong source 1 line for this "
            "many traces on either side. Zero excludes only on the same trace.",
            lambda text: self._set_merge(
                replace(self._params.merge, extent_traces=int(text))
            ),
        )

    def _add_field(
        self,
        form: QtWidgets.QFormLayout,
        key: str,
        label_text: str,
        tooltip: str,
        edit: Callable[[str], None],
    ) -> None:
        field = RejectionLineEdit(tooltip)
        field.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        field.setObjectName(picker_object_name(key))
        field.setAccessibleName(label_text)
        label = QtWidgets.QLabel(label_text)
        label.setBuddy(field)
        label.setToolTip(tooltip)
        if key in ("sg_window_mhz", "median_window_mhz"):
            points = QtWidgets.QLabel()
            points.setObjectName(
                picker_object_name(key.removesuffix("_mhz") + "_points")
            )
            points.setToolTip(
                "Actual window width used by the detector, in frequency bins."
            )
            row = QtWidgets.QHBoxLayout()
            row.addWidget(field, stretch=1)
            row.addWidget(points)
            form.addRow(label, row)
            self._points[key] = points
        else:
            form.addRow(label, field)
        self._fields[key] = field
        self._scope.connect(
            field.editingFinished,
            lambda: self._execute(lambda: self._edit(field, edit)),
        )

    def _edit(self, field: RejectionLineEdit, edit: Callable[[str], None]) -> None:
        if not field.isModified() or not field.isEnabled():
            return
        field.setModified(False)
        # Submission can synchronously project committed settings.
        field.set_rejection(None)
        try:
            edit(field.text().strip())
        except (ValueError, InvalidInputError) as exc:
            message = (
                str(exc)
                if isinstance(exc, InvalidInputError)
                else f"{field.accessibleName()}: {exc}"
            )
            field.set_rejection(message)
            self._reject(ValueError(message))

    def clear_rejections(self, group: ParameterGroup) -> None:
        """Clear rejected-input feedback in a reset group before projecting it."""
        for field in self._group_fields(group):
            field.set_rejection(None)

    def rejection_message(self, group: ParameterGroup) -> str | None:
        """Return the first remaining rejection in the group, if any."""
        return next(
            (
                field.toolTip()
                for field in self._group_fields(group)
                if field.is_rejected
            ),
            None,
        )

    def _group_fields(self, group: ParameterGroup) -> Iterator[RejectionLineEdit]:
        box = {
            "signal": self.signal,
            "source1": self.source1,
            "source2": self.source2,
            "merge": self.merge,
        }[group]
        return (field for field in self._fields.values() if box.isAncestorOf(field))

    def _edit_nfa(self, source: _Source, exponent: float) -> None:
        result = self._source_detection(source)
        if result is not None:
            self._change_nfa(source, exponent_to_nfa(exponent, result.tests))

    def set_threshold(self, source: _Source, threshold: float) -> None:
        """Submit a noise-unit threshold using the visible source's current test count.

        Do nothing without a current result for that source. Raise ValueError
        if the threshold cannot be represented as that source's NFA.
        """
        result = self._source_detection(source)
        if result is not None:
            self._change_nfa(source, result.nfa_for_threshold(threshold))

    def _change_nfa(self, source: _Source, nfa: float) -> None:
        peaks = self._peaks(source)
        self._set_peaks(
            source,
            peaks if nfa == peaks.nfa else replace(peaks, nfa=nfa, prominence=None),
        )

    def _peaks(self, source: _Source) -> PeakSourceParams:
        return self._params.source1 if source == 1 else self._params.source2.peaks

    def _set_peaks(self, source: _Source, peaks: PeakSourceParams) -> None:
        if source == 1:
            self._submit(replace(self._params, source1=peaks))
        else:
            self._set_source2(replace(self._params.source2, peaks=peaks))

    def _set_signal(self, signal: SignalProcessingParams) -> None:
        self._submit(replace(self._params, signal=signal))

    def _set_source2(self, source2: Source2Params) -> None:
        self._submit(replace(self._params, source2=source2))

    def _set_merge(self, merge: MergeParams) -> None:
        self._submit(replace(self._params, merge=merge))

    def _source_detection(self, source: _Source) -> SourceDetection | None:
        return self._sources.get(source)

    def project(
        self,
        params: TwoToneDetectorParams,
        group: ParameterGroup,
        preview: TwoTonePreviewResults,
    ) -> None:
        """Restore the visible form from committed settings and available stages.

        Keep other tabs' derived fields intact. Disable NFA and threshold edits
        while the visible source has no result for the committed settings.
        """
        self._params = params
        self._sources.clear()
        match group:
            case "signal":
                signal = preview.signal
                self._set_window(
                    "sg_window_mhz",
                    params.signal.sg_window_mhz,
                    signal.sg_window_points if signal else None,
                )
                self._set_window(
                    "median_window_mhz",
                    params.signal.median_window_mhz,
                    signal.median_window_points if signal else None,
                )
            case "source1":
                self._project_peaks(1, preview.source1)
            case "source2":
                self._project_peaks(2, preview.source2)
                self._project_scan(params.source2, preview)
            case "merge":
                self._set_field("min_spacing_mhz", params.merge.min_spacing_mhz)
                self._set_field("extent_traces", params.merge.extent_traces)

    def _project_scan(
        self, params: Source2Params, preview: TwoTonePreviewResults
    ) -> None:
        scan = preview.scan
        sigma = params.smoothing_sigma_mhz
        if sigma is None:
            bins = scan.smoothing_sigma_points if scan else DEFAULT_SOURCE2_SIGMA_BINS
            sigma = bins * self._bin_width_mhz
        self._set_field("smoothing_sigma_mhz", sigma, significant_digits=6)
        self._set_field("min_cell_amplitude", params.min_cell_amplitude)
        slope = params.max_slope_mhz_per_trace
        if slope is None and scan is not None:
            slope = scan.max_slope_points * self._bin_width_mhz
        self._set_field("max_slope_mhz_per_trace", slope, significant_digits=6)
        self._set_field("clip", params.clip)

    def _project_peaks(self, source: _Source, result: SourceDetection | None) -> None:
        if result is not None:
            self._sources[source] = result
        key = f"source{source}"
        peaks = self._peaks(source)
        exponent = nfa_to_exponent(peaks.nfa)
        min_x, max_x = nfa_exponent_bounds(result.tests if result is not None else 0)
        # Round-trip the bounds; rounding a displayed endpoint could put it outside.
        self._set_field(f"{key}_nfa", exponent, exact=exponent in (min_x, max_x))
        threshold = _shown_threshold(result, peaks.nfa)
        self._set_field(f"{key}_threshold", threshold, exact=exponent == max_x)
        prominence = peaks.prominence
        if (
            prominence is None
            and result is not None
            and math.isfinite(result.prominence)
        ):
            prominence = result.prominence
        self._set_field(f"{key}_prominence", prominence, placeholder="Auto")
        self._set_field(f"{key}_max_fwhm_mhz", peaks.max_fwhm_mhz)
        self._fields[f"{key}_nfa"].setEnabled(result is not None)
        self._fields[f"{key}_threshold"].setEnabled(threshold is not None)

    def _set_window(self, key: str, value: float | None, points: int | None) -> None:
        if value is None and points is not None:
            value = points * self._bin_width_mhz
        self._set_field(key, value, significant_digits=6)
        self._points[key].setText("— pts" if points is None else f"{points} pts")

    def _set_field(
        self,
        key: str,
        value: float | int | None,
        *,
        placeholder: str = "",
        exact: bool = False,
        significant_digits: int = 8,
    ) -> None:
        field = self._fields[key]
        if field.is_rejected:
            return
        if value is None:
            text = ""
        elif isinstance(value, float) and not exact:
            text = format(value, f".{significant_digits}g")
        else:
            text = str(value)
        with QtCore.QSignalBlocker(field):
            field.setPlaceholderText(placeholder)
            field.setText(text)
            field.setModified(False)


def _form(group: QtWidgets.QGroupBox) -> QtWidgets.QFormLayout:
    form = QtWidgets.QFormLayout(group)
    form.setFieldGrowthPolicy(
        QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    )
    return form


def _shown_threshold(result: SourceDetection | None, nfa: float) -> float | None:
    if result is None or result.tests == 0:
        return None
    try:
        return result.threshold_for_nfa(nfa)
    except ValueError:
        # The committed NFA can be valid on a grid not yet projected.
        return None


def _optional_float(text: str) -> float | None:
    return float(text) if text else None
