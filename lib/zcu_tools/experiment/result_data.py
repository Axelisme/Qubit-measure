"""Map experiment Result fields to named arrays without file I/O."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from types import UnionType
from typing import (
    Annotated,
    NamedTuple,
    Self,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np

from zcu_tools.datafile import DataArray, validate_data_arrays
from zcu_tools.program.v2.read_axes import ProductSums

from .data_meta import (
    DataMeta,
    check_labels,
    check_shape,
    fixed_dimensions,
    from_storage,
    label_attrs,
    logical_dims,
    read_array,
    storage_scale,
    storage_unit,
    to_storage,
)
from .stats_data import (
    batch_dims,
    decode_product_sums,
    encode_product_sums,
    product_sum_array_names,
    validate_product_sums,
)


class BaseResult:
    """Map a dataclass's Annotated DataMeta fields without file I/O or cfg.

    Inherit save and load. Override validate only for experiment rules that
    the field declarations cannot express.
    """

    def validate(self) -> None:
        """Check in-memory fields and shared lengths without converting values.

        Raise ValueError on invalid data. Overrides must call super().validate()
        first, then check experiment rules. Save and load call this once each;
        construction does not.
        """
        lengths: dict[str, int] = {}
        for name, meta, codec, _ in _declarations(type(self)):
            value: object = getattr(self, name)
            if value is None and codec.optional:
                continue
            try:
                codec.validate(value, meta, lengths)
            except ValueError as error:
                raise ValueError(f"/vars/{meta.name}: {error}") from error

    def save(self) -> dict[str, DataArray]:
        """Validate, then encode declared fields using storage units.

        Omit optional None values and undeclared fields. Invalid data or
        unrepresentable unit conversions raise ValueError.
        """
        self.validate()
        data: dict[str, DataArray] = {}
        for name, meta, codec, _ in _declarations(type(self)):
            value: object = getattr(self, name)
            if value is None and codec.optional:
                continue
            try:
                arrays = codec.encode(value, meta)
            except ValueError as error:
                raise ValueError(f"/vars/{meta.name}: {error}") from error
            data.update(arrays)
        validate_data_arrays(data)
        return data

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Decode declared arrays, construct the Result once and call validate.

        A partial override can call super().load(data, field=value) with
        already-decoded constructor arguments for undeclared fields. The
        caller supplies only data. Conflicting custom arguments or invalid
        declared arrays raise ValueError. Absent optional arrays become None.
        """
        validate_data_arrays(data)
        values = dict(custom_fields)
        for name, meta, codec, keys in _declarations(cls):
            if name in values:
                raise ValueError(
                    f"{name!r} is both declared and supplied by the caller"
                )
            values[name] = (
                None
                if codec.optional and data.keys().isdisjoint(keys)
                else codec.decode(data, meta)
            )
        result = cls(**values)
        result.validate()
        return result


@dataclass(frozen=True)
class _ArrayField:
    container: type
    element: type | None
    dtype: np.dtype[np.generic]
    optional: bool

    def dims(self, meta: DataMeta) -> tuple[str, ...]:
        if self.container is np.ndarray or self.element is not None:
            return logical_dims(meta)
        if meta.dims:
            raise ValueError("a scalar field cannot have named dimensions")
        return ()

    def validate(self, value: object, meta: DataMeta, lengths: dict[str, int]) -> None:
        check_shape(meta, self.dims(meta), self.shape(value), lengths)

    def shape(self, value: object) -> tuple[int, ...]:
        if self.container is np.ndarray:
            if not isinstance(value, np.ndarray):
                raise ValueError("expected ndarray")
            if value.dtype != self.dtype and not (
                self.dtype.kind in "US" and value.dtype.kind == self.dtype.kind
            ):
                raise ValueError(f"expected dtype {self.dtype}, got {value.dtype}")
            return value.shape
        if self.element is None:
            _check_scalar(value, self.container)
            return ()
        if not isinstance(value, (list, tuple)) or not isinstance(
            value, self.container
        ):
            raise ValueError(f"expected a one-dimensional {self.container.__name__}")
        for item in value:
            _check_scalar(item, self.element)
        return (len(value),)

    def encode(self, value: object, meta: DataMeta) -> dict[str, DataArray]:
        dims = self.dims(meta)
        if isinstance(value, np.ndarray):
            # Use the same UTF-8 normalization as raw DataArray inputs before scaling.
            values = DataArray(value, dims=dims).values
        else:
            values = np.asarray(value, dtype=self.dtype)
        return {
            meta.name: DataArray(
                to_storage(values, meta),
                dims=dims,
                unit=storage_unit(meta),
                attrs=label_attrs(meta),
            )
        }

    def decode(self, data: Mapping[str, DataArray], meta: DataMeta) -> object:
        dims = self.dims(meta)
        dtype = np.dtype(np.str_) if self.dtype.kind == "S" else self.dtype
        values = read_array(
            data, meta.name, dims=dims, unit=storage_unit(meta), dtype=dtype
        )
        check_labels(meta, data[meta.name])
        check_shape(meta, dims, values.shape, {})
        try:
            restored = from_storage(values, meta)
        except ValueError as error:
            raise ValueError(f"/vars/{meta.name}: {error}") from error
        if self.container is np.ndarray:
            if self.dtype.kind == "S":
                unicode = np.asarray(restored, dtype=np.str_)
                return np.asarray(np.char.encode(unicode, "utf-8"), dtype=np.bytes_)
            return restored
        if self.element is not None and restored.ndim == 1:
            sequence = restored.tolist()
            return tuple(sequence) if self.container is tuple else sequence
        if self.element is None and restored.ndim == 0:
            return restored.item()
        raise ValueError(
            f"/vars/{meta.name}: unexpected rank for {self.container.__name__}"
        )


def _check_scalar(value: object, expected: type) -> None:
    # Match Python's static numeric tower without treating bool as a number.
    choices = {float: (float, int), complex: (complex, float, int)}
    if type(value) not in choices.get(expected, (expected,)):
        raise ValueError(f"expected {expected.__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class _StatsField:
    stats_type: type[ProductSums]
    optional: bool

    def dims(self, meta: DataMeta) -> tuple[str, ...]:
        return batch_dims(self.stats_type, meta)

    def validate(self, value: object, meta: DataMeta, lengths: dict[str, int]) -> None:
        if type(value) is not self.stats_type:
            raise ValueError(f"expected {self.stats_type.__name__}")
        validate_product_sums(value, meta, lengths)

    def encode(self, value: object, meta: DataMeta) -> dict[str, DataArray]:
        if not isinstance(value, self.stats_type):
            raise ValueError(f"expected {self.stats_type.__name__}")
        return encode_product_sums(value, meta)

    def decode(self, data: Mapping[str, DataArray], meta: DataMeta) -> ProductSums:
        return decode_product_sums(data, self.stats_type, meta)

    def array_names(self, meta: DataMeta) -> tuple[str, ...]:
        return product_sum_array_names(self.stats_type, meta)


def _field_codec(hint: object, *, optional: bool) -> _ArrayField | _StatsField:
    if (codec := _array_field(hint, optional=optional)) is not None:
        return codec
    if (
        isinstance(hint, type)
        and hint is not ProductSums
        and issubclass(hint, ProductSums)
    ):
        return _StatsField(hint, optional)
    raise ValueError(f"unsupported Result field type {hint!r}")


def _array_field(hint: object, *, optional: bool) -> _ArrayField | None:
    origin = get_origin(hint)
    args = get_args(hint)
    scalar_types = (bool, int, float, complex, str)
    if isinstance(hint, type) and hint in scalar_types:
        dtype = np.dtype(np.int64 if hint is int else hint)
        return _ArrayField(hint, None, dtype, optional)
    if (origin is list and len(args) == 1) or (
        origin is tuple and len(args) == 2 and args[1] is Ellipsis
    ):
        element = args[0]
        if isinstance(element, type) and element in scalar_types:
            dtype = np.dtype(np.int64 if element is int else element)
            return _ArrayField(origin, element, dtype, optional)
    if origin is np.ndarray and len(args) == 2 and get_origin(args[1]) is np.dtype:
        (scalar,) = get_args(args[1])
        if isinstance(scalar, type) and issubclass(scalar, np.generic):
            dtype = np.dtype(scalar)
            if dtype.kind in "biufcUS":
                return _ArrayField(np.ndarray, None, dtype, optional)
    return None


class DeclaredField(NamedTuple):
    """One Result field: its attribute name, DataMeta, codec and dataset names."""

    name: str
    meta: DataMeta
    codec: _ArrayField | _StatsField
    array_names: tuple[str, ...]


def declared_array_names(cls: type[BaseResult]) -> set[str]:
    """Return every dataset name that save may write, including optional ones.

    Invalid automatic declarations raise ValueError as on save and load.
    """
    return {name for field in _declarations(cls) for name in field.array_names}


def field_storage_scales(cls: type[BaseResult]) -> dict[str, float]:
    """Return DataMeta conversion factors by field, excluding custom fields.

    Invalid automatic declarations raise ValueError as on save and load.
    """
    return {name: storage_scale(meta) for name, meta, _, _ in _declarations(cls)}


def _declarations(cls: type[BaseResult]) -> list[DeclaredField]:
    if not is_dataclass(cls):
        raise ValueError(
            f"{cls.__name__} must be a dataclass for automatic Result mapping"
        )
    annotations = get_type_hints(cls, include_extras=True)
    declared: list[DeclaredField] = []
    names: set[str] = set()
    for member in fields(cls):
        annotation = annotations[member.name]
        if get_origin(annotation) is not Annotated:
            continue
        hint, *extras = get_args(annotation)
        metadata = [extra for extra in extras if isinstance(extra, DataMeta)]
        if not metadata:
            continue
        if len(metadata) != 1 or not member.init:
            raise ValueError(
                f"{cls.__name__}.{member.name}: expected one DataMeta on a constructor field"
            )
        meta = metadata[0]
        optional = get_origin(hint) in (Union, UnionType) and type(None) in get_args(
            hint
        )
        if optional:
            others = tuple(arg for arg in get_args(hint) if arg is not type(None))
            if len(others) == 1:
                hint = others[0]
        try:
            codec = _field_codec(hint, optional=optional)
            keys = (
                codec.array_names(meta)
                if isinstance(codec, _StatsField)
                else (meta.name,)
            )
            if duplicates := names.intersection(keys):
                raise ValueError(
                    f"duplicate Result dataset names: {sorted(duplicates)}"
                )
        except ValueError as error:
            raise ValueError(f"{cls.__name__}.{member.name}: {error}") from error
        declared.append(DeclaredField(member.name, meta, codec, keys))
        names.update(keys)
    return _resolve_dimensions(declared)


def _resolve_dimensions(declared: list[DeclaredField]) -> list[DeclaredField]:
    # Include absent optional fields, regardless of declaration order.
    fixed = fixed_dimensions(meta for _, meta, _, _ in declared)
    if not fixed:
        return declared

    resolved: list[DeclaredField] = []
    for name, meta, codec, keys in declared:
        dims = codec.dims(meta)
        if any(dim in fixed for dim in dims):
            shared = tuple(fixed.get(dim, dim) for dim in dims)
            local = logical_dims(meta)[len(dims) :]
            meta = replace(meta, dims=shared + local)
        resolved.append(DeclaredField(name, meta, codec, keys))
    return resolved
