"""Result comparison for native roundtrips."""

import logging
from dataclasses import fields, is_dataclass

import numpy as np

from zcu_tools.cfg_model import ConfigBase

from ..result_data import BaseResult, field_storage_scales
from ..run_spec import RunSpec


def _scaled_component_equal(before: np.ndarray, after: np.ndarray) -> bool:
    if not np.array_equal(np.isnan(before), np.isnan(after)):
        return False
    finite = np.isfinite(before)
    if not np.array_equal(finite, np.isfinite(after)):
        return False
    infinite = np.isinf(before)
    if not np.array_equal(before[infinite], after[infinite]):
        return False
    # Widen before subtraction/division so small tolerance products cannot
    # underflow to a rounded absolute allowance for subnormal inputs.
    left = before[finite].astype(np.longdouble)
    right = after[finite].astype(np.longdouble)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative = np.abs(left - right) / np.abs(left)
    return bool(np.all((left == right) | (relative <= 2 * np.finfo(before.dtype).eps)))


def _comparison_difference(
    before: np.ndarray, after: np.ndarray, *, scale: float
) -> str | None:
    """Describe a slice mismatch, or return None under its declared scale."""
    if before.shape != after.shape:
        return f"shape {before.shape} != {after.shape}"
    if before.dtype != after.dtype:
        return f"dtype {before.dtype} != {after.dtype}"
    if np.isfinite(scale) and scale not in (0, 1) and before.dtype.kind in "fc":
        equal = _scaled_component_equal(np.real(before), np.real(after))
        if before.dtype.kind == "c":
            equal &= _scaled_component_equal(np.imag(before), np.imag(after))
    else:
        equal = np.array_equal(before, after, equal_nan=before.dtype.kind in "fc")
    return None if equal else "values differ"


def _compare_field(name: str, before: object, after: object, scale: float) -> bool:
    if before is None and after is None:
        return True
    if (before is None and isinstance(after, np.ndarray)) or (
        after is None and isinstance(before, np.ndarray)
    ):
        difference = "None and array differ"
    else:
        difference = _comparison_difference(
            np.asarray(before), np.asarray(after), scale=scale
        )
    if difference is None:
        return True
    logging.getLogger("zcu_tools.experiment.probe").warning(
        "Roundtrip field=%s: %s", name, difference
    )
    return False


def _compare_named(name: str, before: object, after: object, scale: float) -> bool:
    from zcu_tools.program.v2.read_axes import ProductSums

    if isinstance(before, ProductSums) or isinstance(after, ProductSums):
        if (
            not isinstance(before, ProductSums)
            or not isinstance(after, ProductSums)
            or type(before) is not type(after)
            or before.classes != after.classes
        ):
            logging.getLogger("zcu_tools.experiment.probe").warning(
                "Roundtrip field=%s: statistics type or classes differ", name
            )
            return False
        return _compare_field(f"{name}.sums", before.sums, after.sums, scale)
    return _compare_field(name, before, after, scale)


def compare_roundtrip[ResultT, CfgT: ConfigBase](
    original: ResultT,
    restored: ResultT,
    *,
    spec: RunSpec[ResultT, CfgT],
) -> bool:
    """Compare in-memory Results before save and after native restore.

    Both inputs must be dataclass instances of spec.result_type with the same
    fields; otherwise raise TypeError. Compare every field, including fields
    not named by the persistence declaration.
    Return False for differing shape or dtype. None equals None but never
    an array. Compare ProductSums by type, ordered classes, calibration and
    sums. For DataMeta fields with a storage scale other than 1 allow relative error <= 2*eps, atol=0, for
    floating values (each real/imaginary component for complex arrays). eps is
    the actual real storage dtype's machine epsilon. NaN component positions
    must match and infinities must match sign. Zero has no absolute allowance.
    Other fields and integer/discrete arrays remain exact,
    with NaNs equal under NumPy array_equal semantics.

    For round-to-nearest arithmetic with the same represented scale s, one
    multiplication and division give fl(fl(x*s)/s) = x*(1+d1)*(1+d2).
    If both operations stay in the normal finite range, |di| <= u = eps/2,
    hence relative error <= 2*u + u**2 < 2*eps. This assumes no additional
    lossy dtype conversion. Underflow, overflow and invalid scales do not have
    this guarantee; they receive no enlarged tolerance or repaired values.
    Log each mismatching field and its shape, dtype or value difference at
    WARNING through "zcu_tools.experiment.probe". Compare every field even
    after a mismatch.
    Other persistence validation and I/O remain the caller's responsibility.
    """
    if (
        not is_dataclass(original)
        or isinstance(original, type)
        or not isinstance(original, spec.result_type)
        or not is_dataclass(restored)
        or isinstance(restored, type)
        or not isinstance(restored, spec.result_type)
    ):
        raise TypeError("Roundtrip Results must match spec.result_type")
    if {item.name for item in fields(original)} != {
        item.name for item in fields(restored)
    }:
        raise TypeError("Roundtrip Results must have the same fields")
    if not isinstance(original, BaseResult):
        raise TypeError("RunSpec requires a BaseResult")
    scales = field_storage_scales(type(original))
    equal = True
    for item in fields(original):
        equal &= _compare_named(
            item.name,
            getattr(original, item.name),
            getattr(restored, item.name),
            scales.get(item.name, 1.0),
        )
    return equal
