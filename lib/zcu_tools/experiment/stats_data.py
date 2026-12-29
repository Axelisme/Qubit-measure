"""Native array layout for declared same-shot statistics."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.datafile import DataArray, validate_data_arrays
from zcu_tools.program.v2.read_axes import IQ, Classify, ProductSums

from .data_meta import (
    DataMeta,
    Dim,
    check_labels,
    check_shape,
    from_storage,
    label_attrs,
    logical_dims,
    read_array,
    storage_unit,
    to_storage,
)

_StatsT = TypeVar("_StatsT", bound=ProductSums)


def _confusion_name(name: str) -> str:
    return f"{name}.Confusion matrix"


def product_sum_array_names(
    stats_type: type[ProductSums], meta: DataMeta
) -> tuple[str, ...]:
    """List the main dataset and sidecar names, including optional confusion tables."""
    return _layout(stats_type, meta).names


@dataclass(frozen=True)
class _StatsLayout:
    dims: tuple[str, ...]
    classes: tuple[str, ...]
    moments: Mapping[str, tuple[str, ...]]
    names: tuple[str, ...]


def validate_product_sums(
    stats: ProductSums, meta: DataMeta, lengths: dict[str, int]
) -> _StatsLayout:
    """Register lengths and return the full view's layout, or raise ValueError."""
    if stats.axes != type(stats).axes:
        raise ValueError(
            f"/vars/{meta.name}: cannot save a conditioned ProductSums view"
        )
    layout = _layout(type(stats), meta)
    if stats.sums.dtype != np.float64:
        raise ValueError("expected float64 totals")
    check_shape(meta, layout.dims, stats.sums.shape, lengths)
    for name, labels in layout.moments.items():
        if lengths[name] != len(labels):
            raise ValueError(f"{name}: expected {len(labels)} feature columns")
    for name, classes in zip(layout.classes, stats.classes, strict=True):
        size = len(classes.labels)
        if lengths[name] != size:
            raise ValueError(f"{name}: expected {size} classes")
        table = classes.confusion
        if table is not None and (
            table.dtype != np.float64 or table.shape != (size, size)
        ):
            raise ValueError(
                f"{_confusion_name(name)}: expected float64 shape {(size, size)}"
            )
    return layout


def encode_product_sums(stats: ProductSums, meta: DataMeta) -> dict[str, DataArray]:
    """Encode totals, feature columns, labels and optional calibration, without I/O.

    meta describes the main totals key, logical dims (including classification
    but not IQ feature axes), and units. Pass a full ProductSums instance, not
    a conditioned view. Invalid dimensions or dtypes raise ValueError.
    """
    layout = validate_product_sums(stats, meta, {})
    attrs = {
        **label_attrs(meta),
        "readouts": tuple(_describe_readout(axis) for axis in stats.axes),
        "reduction": (
            "Sum of per-shot feature vectors"
            if len(stats.axes) == 1
            else "Sum of per-shot outer products"
        ),
    }
    result = {
        meta.name: DataArray(
            to_storage(stats.sums, meta),
            dims=layout.dims,
            unit=storage_unit(meta),
            attrs=attrs,
        ),
        **{
            name: DataArray(labels, dims=(name,))
            for name, labels in layout.moments.items()
        },
    }
    for name, classes in zip(layout.classes, stats.classes, strict=True):
        result[name] = DataArray(classes.labels, dims=(name,))
        if classes.confusion is not None:
            result[_confusion_name(name)] = DataArray(
                classes.confusion,
                dims=(name, name),
                attrs={"axis_roles": ("True class", "Predicted class")},
            )
    validate_data_arrays(result)
    return result


def decode_product_sums(
    data: Mapping[str, DataArray], stats_type: type[_StatsT], meta: DataMeta
) -> _StatsT:
    """Validate persisted statistics and construct the declared concrete type.

    meta and stats_type must describe the stored layout. Ordered dimensions,
    float64 totals, storage units, IQ column labels and class arrays must
    match; incompatible data raises ValueError. Check fixed labels if present;
    descriptive readouts never reorder axes. A missing confusion table stays None.
    """
    validate_data_arrays(data)
    layout = _layout(stats_type, meta)
    sums = read_array(
        data,
        meta.name,
        dims=layout.dims,
        unit=storage_unit(meta),
        dtype=np.dtype(np.float64),
    )
    check_labels(meta, data[meta.name])
    check_shape(meta, layout.dims, sums.shape, {})
    for name, expected in layout.moments.items():
        labels = read_array(data, name, dims=(name,), unit="", dtype=np.dtype(np.str_))
        if tuple(labels.tolist()) != expected:
            raise ValueError(f"/vars/{name}: expected IQ feature columns {expected!r}")
    classes = tuple(_read_classes(data, name) for name in layout.classes)
    try:
        return stats_type(
            np.asarray(from_storage(sums, meta), dtype=np.float64), classes=classes
        )
    except ValueError as error:
        raise ValueError(f"/vars/{meta.name}: {error}") from error


def _read_classes(data: Mapping[str, DataArray], name: str) -> ReadoutClasses:
    labels = read_array(data, name, dims=(name,), unit="", dtype=np.dtype(np.str_))
    table = _confusion_name(name)
    confusion = None
    if table in data:
        values = read_array(
            data, table, dims=(name, name), unit="", dtype=np.dtype(np.float64)
        )
        confusion = np.asarray(values, dtype=np.float64)
    try:
        return ReadoutClasses(tuple(str(label) for label in labels), confusion)
    except ValueError as error:
        raise ValueError(f"/vars/{name}: {error}") from error


def batch_dims(stats_type: type[ProductSums], meta: DataMeta) -> tuple[str, ...]:
    """Return shareable axes before the field-local classification dimensions."""
    dims = logical_dims(meta)
    n_classes = sum(isinstance(axis, Classify) for axis in stats_type.axes)
    if not stats_type.axes or len(dims) < n_classes:
        raise ValueError(
            f"/vars/{meta.name}: logical dims must include each declared classification axis"
        )
    n_batch = len(dims) - n_classes
    if any(isinstance(dim, Dim) for dim in (meta.dims or ())[n_batch:]):
        raise ValueError(
            f"/vars/{meta.name}: classification axes use run-specific labels"
        )
    return dims[:n_batch]


def _layout(stats_type: type[ProductSums], meta: DataMeta) -> _StatsLayout:
    dims = logical_dims(meta)
    axes = stats_type.axes
    batch = batch_dims(stats_type, meta)
    n_batch = len(batch)
    classes = tuple(f"{meta.name}.{dim}" for dim in dims[n_batch:])
    # Keep one Moment coordinate per feature definition. The first definition
    # is Moment; a second, differing order uses Moment.<order>.
    moments: dict[int, str] = {}
    output_dims = list(batch)
    class_dims = iter(classes)
    for axis in axes:
        if isinstance(axis, IQ):
            first_name = f"{meta.name}.Moment"
            moment = moments.setdefault(
                axis.order, first_name if not moments else f"{first_name}.{axis.order}"
            )
            output_dims.append(moment)
        else:
            output_dims.append(next(class_dims))
    quadratic = ("1", "I", "Q", "I²", "IQ", "Q²")
    cubic = (*quadratic, "I³", "I²Q", "IQ²", "Q³")
    features = {
        name: (quadratic if order == 2 else cubic) for order, name in moments.items()
    }
    names = (
        meta.name,
        *classes,
        *(_confusion_name(name) for name in classes),
        *features,
    )
    if len(set(names)) != len(names):
        raise ValueError(f"/vars/{meta.name}: generated statistic array names conflict")
    return _StatsLayout(tuple(output_dims), classes, features, names)


def _describe_readout(axis: IQ | Classify) -> str:
    return axis.read if axis.tone is None else f"{axis.read} (tone {axis.tone})"
