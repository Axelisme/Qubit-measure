"""Result comparison for native roundtrips."""

import logging
from dataclasses import fields, is_dataclass
from typing import TypeVar

import numpy as np

from zcu_tools.cfg_model import ConfigBase

from ..axes_spec import (
    AxesSpec,
    Axis,
    VariableAxisSpec,
    VariableZSpec,
    ZSpec,
)
from ..result_data import BaseResult, field_storage_scales
from ..run_spec import PersistenceSpec, RunSpec
from ..run_values import (
    ReadoutClassesSpec,
    RunValueDeclaration,
    read_result_field,
    result_field_root,
)

_Cfg = TypeVar("_Cfg", bound=ConfigBase)
_Result = TypeVar("_Result")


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


def _compare_field(
    name: str,
    before_value: object,
    after_value: object,
    comparisons: list[tuple[float, int | None, int]],
) -> bool:
    """Check presence, each declared region and the exact, undeclared remainder."""
    logger = logging.getLogger("zcu_tools.experiment.probe")
    if before_value is None and after_value is None:
        return True
    if (before_value is None or after_value is None) and (
        isinstance(before_value, np.ndarray) or isinstance(after_value, np.ndarray)
    ):
        logger.warning(
            "Roundtrip field=%s index_axis=None index=None: None and array differ",
            name,
        )
        return False
    before, after = np.asarray(before_value), np.asarray(after_value)
    if before.shape != after.shape:
        logger.warning(
            "Roundtrip field=%s index_axis=None index=None: shape %s != %s",
            name,
            before.shape,
            after.shape,
        )
        return False
    covered = np.zeros(before.shape, dtype=bool)
    equal = True
    for scale, index, index_axis in comparisons or [(1.0, None, -1)]:
        selection: list[slice | int] = [slice(None)] * before.ndim
        if index is not None:
            selection[index_axis] = index
        region = tuple(selection)
        covered[region] = True
        # A slice that selects one element is a NumPy scalar, or the bare Python
        # object (e.g. None) for object arrays; keep it an ndarray to compare.
        difference = _comparison_difference(
            np.asarray(before[region]), np.asarray(after[region]), scale=scale
        )
        if difference is not None:
            logger.warning(
                "Roundtrip field=%s index_axis=%s index=%s: %s",
                name,
                index_axis,
                index,
                difference,
            )
            equal = False
    if not np.all(covered):
        difference = _comparison_difference(before[~covered], after[~covered], scale=1)
        if difference is not None:
            logger.warning(
                "Roundtrip field=%s index_axis=None index=None (undeclared): %s",
                name,
                difference,
            )
            equal = False
    return equal


type _Declaration = (
    Axis | ZSpec | VariableAxisSpec | VariableZSpec | RunValueDeclaration
)


def _compared_names(field_name: str, declared: list[_Declaration]) -> list[str]:
    """Name the declared data inside a Result field, or the field itself."""
    inner = {
        entry.field_name: None
        for entry in declared
        if entry.field_name is not None
        and entry.field_name != field_name
        and result_field_root(entry.field_name) == field_name
    }
    return list(inner) or [field_name]


def _compare_declared(
    name: str, before: object, after: object, declared: list[_Declaration]
) -> bool:
    """Compare one field with the scales, regions or classes its entries declare."""
    comparisons: list[tuple[float, int | None, int]] = []
    for entry in declared:
        if isinstance(entry, ReadoutClassesSpec):
            if before == after:
                return True
            logging.getLogger("zcu_tools.experiment.probe").warning(
                "Roundtrip field=%s: classes differ", name
            )
            return False
        if isinstance(entry, VariableZSpec):
            comparisons.append((entry.scale, entry.index, entry.index_axis))
        else:
            comparisons.append((entry.scale, None, -1))
    return _compare_field(name, before, after, comparisons)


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
        return _compare_field(
            f"{name}.sums", before.sums, after.sums, [(scale, None, -1)]
        )
    return _compare_field(name, before, after, [(scale, None, -1)])


def compare_roundtrip(
    original: _Result,
    restored: _Result,
    *,
    spec: PersistenceSpec[_Result, _Cfg],
) -> bool:
    """Compare in-memory Results before save and after native restore.

    Both inputs must be dataclass instances of spec.result_type with the same
    fields; otherwise raise TypeError. Compare every field, including fields
    not named by the persistence declaration.
    A field whose inner data is declared, such as "stats.sums", compares by that
    declared data. Return False for any differing field shape or dtype. None equals None but
    never an array. Otherwise field values compare as np.asarray(value), so a
    scalar float field restored as None differs in dtype (float64 vs object).
    RunSpec compares ProductSums by type, ordered classes, calibration and sums.
    DataMeta fields and axis-based channels, axes and fixed values with a finite, nonzero
    scale other than 1 allow relative error <= 2*eps, atol=0, for
    floating values (each real/imaginary component for complex arrays). eps is
    the actual real storage dtype's machine epsilon. NaN component positions
    must match and infinities must match sign. Zero has no absolute allowance.
    Fixed/generated axes without a Result field are excluded.
    Other fields and integer/discrete arrays remain exact,
    with NaNs equal under NumPy array_equal semantics.

    For round-to-nearest arithmetic with the same represented scale s, one
    multiplication and division give fl(fl(x*s)/s) = x*(1+d1)*(1+d2).
    If both operations stay in the normal finite range, |di| <= u = eps/2,
    hence relative error <= 2*u + u**2 < 2*eps. This assumes no additional
    lossy dtype conversion. Underflow, overflow and invalid scales do not have
    this guarantee; they receive no enlarged tolerance or repaired values.
    Grouped declarations compare each selected index on its index_axis with
    its own scale. Overlapping regions must satisfy every declaration; unselected
    regions remain exact. Return a bool.
    Log each mismatching slice at WARNING through "zcu_tools.experiment.probe", naming
    field, index_axis, index and the shape, dtype or value difference. Matching
    slices produce no warning. Continue comparing other slices after a mismatch.
    A whole-field shape mismatch is logged with index_axis=None and index=None.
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
    if isinstance(spec, RunSpec):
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
    declarations = (
        (*spec.axes, spec.z)
        if isinstance(spec, AxesSpec)
        else tuple(
            declaration
            for variable in spec.variables
            for declaration in (*variable.axes, variable.z)
        )
    )
    declared = [*declarations, *spec.run_values]
    equal = True
    for item in fields(original):
        for name in _compared_names(item.name, declared):
            equal &= _compare_declared(
                name,
                read_result_field(original, name),
                read_result_field(restored, name),
                [entry for entry in declared if entry.field_name == name],
            )
    return equal
