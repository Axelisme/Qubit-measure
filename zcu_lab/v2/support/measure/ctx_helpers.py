"""Fixed parameter scalar reads and shared calibration starting-value policies."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep import fold_initial_lines
from zcu_tools.cfg_model import Expr, Slot, Template, validate_device_name
from zcu_tools.datafile import JsonObject

from zcu_lab.components.qubit import QubitBaseSchema, QubitFluxCalibration
from zcu_lab.v2.support.flux import (
    device_flux_points,
    snapshot_numeric_values,
)
from zcu_lab.v2.support.flux_alignment import FluxAlignOptions

if TYPE_CHECKING:
    from zcu_tools.gui.form_adapter import FormContext
    from zcu_tools.gui.session.parameters import DocumentSetCapture


def source(ctx: FormContext, path: str, template: Template) -> Slot | Template:
    """Select a captured library slot/root, or the authored template if missing.

    ctx is the fixed Open/Reset capture. path names a module slot or library
    root and may contain a captured $alias. When ctx.has(path) is True, return
    Slot(path) as a reference, without copying or adding set overrides.
    Otherwise return template unchanged, with its authored set and seed_metadata.
    Invalid path syntax and source failures propagate from ctx.has. A resolved
    but incompatible module family still raises when consumed by Form.
    No sources are refreshed, materialized or changed.
    """
    return Slot(path) if ctx.has(path) else template


def optional_parameter_float(parameters: DocumentSetCapture, path: str) -> float | None:
    """Read a finite real scalar from one fixed parameter capture.

    path is a direct component/general path or a captured role path accepted by
    DocumentSetCapture.lookup. Return None only for an absent leaf or explicit
    null; otherwise return a float in the parameter's working units.
    Bool/non-real values raise TypeError; nonfinite numbers raise ValueError.
    Invalid paths, missing roles, unavailable sources and library errors
    propagate from the capture without fallback, refresh or file I/O.
    """
    result = parameters.lookup(path)
    if not result.present or result.value is None:
        return None
    value = result.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Parameter must be a real scalar: {path!r}")
    if not isfinite(value):
        raise ValueError(f"Parameter must be finite: {path!r}")
    return float(value)


def flux_pick_initial_points(
    parameters: DocumentSetCapture | None,
    device_name: str,
    snapshot: Mapping[str, JsonObject] | None,
    *,
    component: str = "$qubit",
) -> QubitFluxCalibration | None:
    """Return scalar picker's half/integer lines from the fixed Run capture.

    device_name is the acquired cfg's scanned device, not flux_dev.
    component is a direct component name or captured alias, such as "$coupler".
    snapshot is the Run's native device settings; only other contributors'
    numeric values are used; absent contributors count as zero. No capture,
    null offset or no selected period returns
    None, leaving the picker owner's defaults. Invalid names, non-qubit target,
    invalid present contributor values raise
    ValueError naming the device or target. Alias/source errors propagate.
    No live state or files are read and no inputs are changed.
    """
    validate_device_name(device_name)
    if parameters is None:
        return None
    target = parameters.resolve_path(component)
    calibrated = parameters.document().components.get(target)
    if not isinstance(calibrated, QubitBaseSchema):
        raise ValueError(f"{target!r}: flux picking requires a qubit component")
    if calibrated.flux.offset is None or device_name not in calibrated.flux.period:
        return None
    values = snapshot_numeric_values(snapshot, calibrated.flux.period)
    return device_flux_points(calibrated.flux, device_name, values)


def flux_align_options(
    parameters: DocumentSetCapture | None,
    device_name: str,
    snapshot: Mapping[str, JsonObject] | None,
    dev_values: NDArray[np.float64],
) -> FluxAlignOptions:
    """Prefill a $qubit flux map's analysis with the calibration its Run captured.

    The arguments and errors of flux_pick_initial_points apply. dev_values is the
    scanned device axis of at least two values. The pair moves by whole periods
    to lie near its center. Without a calibration both guesses stay blank.
    """
    points = flux_pick_initial_points(parameters, device_name, snapshot)
    if points is None:
        return FluxAlignOptions()
    half, integer = fold_initial_lines(dev_values, points.half, points.integer)
    return FluxAlignOptions(integer_guess=integer, half_guess=half)


def t1_initial_time(
    parameters: DocumentSetCapture | None,
    *,
    multiplier: float,
    with_tone: bool = False,
    qubit: str = "$qubit",
) -> Expr | float | None:
    """Choose a T1-derived Form tree seed in microseconds from a fixed capture.

    parameters is the Open/Reset capture, or None when no capture exists.
    qubit is a direct component name or captured alias (default $qubit).
    multiplier must be finite and positive and scales the selected T1.
    A valid selected T1 returns Expr("<multiplier> * <path>"), preserving
    qubit's authored name or alias in the source expression.
    Normally select $qubit.t1. With with_tone=True, first select
    $qubit.ext.t1_with_tone and consult ordinary T1 only if tone T1 is absent
    or null. If all selected leaves are absent/null (or there is no capture),
    return the literal multiplier * 30.0 without writing calibration data.

    A selected bool, non-real, nonfinite or nonpositive stored value returns
    None for a required blank; it never falls through to another source.
    Invalid multiplier raises ValueError. Alias, path, namespace and source
    errors propagate from lookup unchanged. No refresh or file I/O occurs.
    """
    if not isfinite(multiplier) or multiplier <= 0:
        raise ValueError("T1 multiplier must be finite and positive")
    paths = (
        (f"{qubit}.ext.t1_with_tone", f"{qubit}.t1") if with_tone else (f"{qubit}.t1",)
    )
    if parameters is not None:
        for path in paths:
            result = parameters.lookup(path)
            if not result.present or result.value is None:
                continue
            value = result.value
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                return None
            return Expr(f"{float(multiplier)} * {path}")
    return multiplier * 30.0
