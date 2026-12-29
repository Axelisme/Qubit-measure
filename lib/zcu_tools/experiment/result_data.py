"""Map experiment Result fields to named arrays without file I/O."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from types import UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Self,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
from numpy.typing import NDArray

from zcu_tools.datafile import DataArray, validate_data_arrays

from .data_meta import (
    DataMeta,
    from_storage,
    logical_dims,
    read_array,
    storage_scale,
    storage_unit,
    to_storage,
)

if TYPE_CHECKING:
    from zcu_tools.program.v2.read_axes import ProductSums


class BaseResult:
    """Map a dataclass's Annotated DataMeta fields without file I/O or cfg.

    Inherit save and load. Override validate only for experiment rules that
    the field declarations cannot express.
    """

    def validate(self) -> None:
        """Check experiment rules on in-memory values without changing them.

        The default accepts all values. Raise ValueError on a violation.
        BaseResult calls this after field checks on save and load, not during
        construction. Calling it directly does not check the declarations.
        """

    def save(self) -> dict[str, DataArray]:
        """Encode declared fields using storage units; omit optional None values.

        Check the declared fields and shared dimensions, then call validate.
        Invalid data raises ValueError. Undeclared fields are not encoded.
        """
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
        self.validate()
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

    def _dims(self, meta: DataMeta) -> tuple[str, ...]:
        if self.container is np.ndarray or self.element is not None:
            return logical_dims(meta)
        if meta.dims:
            raise ValueError("a scalar field cannot have named dimensions")
        return ()

    def encode(self, value: object, meta: DataMeta) -> dict[str, DataArray]:
        dims = self._dims(meta)
        if self.container is np.ndarray:
            if not isinstance(value, np.ndarray):
                raise ValueError("expected ndarray")
            if value.dtype != self.dtype and not (
                self.dtype.kind in "US" and value.dtype.kind == self.dtype.kind
            ):
                raise ValueError(f"expected dtype {self.dtype}, got {value.dtype}")
            # Use the same UTF-8 normalization as raw DataArray inputs before scaling.
            values = DataArray(value, dims=dims).values
        else:
            values = self._encode_python(value, dims)
        return {
            meta.name: DataArray(
                to_storage(values, meta), dims=dims, unit=storage_unit(meta)
            )
        }

    def _encode_python(
        self, value: object, dims: tuple[str, ...]
    ) -> NDArray[np.generic]:
        if self.element is None:
            _check_scalar(value, self.container)
        else:
            if len(dims) != 1 or not isinstance(value, self.container):
                raise ValueError(
                    f"expected a one-dimensional {self.container.__name__}"
                )
            if isinstance(value, (list, tuple)):
                for item in value:
                    _check_scalar(item, self.element)
        return np.asarray(value, dtype=self.dtype)

    def decode(self, data: Mapping[str, DataArray], meta: DataMeta) -> object:
        dims = self._dims(meta)
        dtype = np.dtype(np.str_) if self.dtype.kind == "S" else self.dtype
        values = read_array(
            data, meta.name, dims=dims, unit=storage_unit(meta), dtype=dtype
        )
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

    def encode(self, value: object, meta: DataMeta) -> dict[str, DataArray]:
        if type(value) is not self.stats_type:
            raise ValueError(f"expected {self.stats_type.__name__}")
        from .stats_data import encode_product_sums

        return encode_product_sums(value, meta)

    def decode(self, data: Mapping[str, DataArray], meta: DataMeta) -> ProductSums:
        from .stats_data import decode_product_sums

        return decode_product_sums(data, self.stats_type, meta)

    def array_names(self, meta: DataMeta) -> tuple[str, ...]:
        from .stats_data import product_sum_array_names

        return product_sum_array_names(self.stats_type, meta)


def _field_codec(hint: object, *, optional: bool) -> _ArrayField | _StatsField:
    if (codec := _array_field(hint, optional=optional)) is not None:
        return codec
    if isinstance(hint, type):
        # Ordinary Result persistence does not need the QICK read-axis module.
        from zcu_tools.program.v2.read_axes import ProductSums

        if hint is not ProductSums and issubclass(hint, ProductSums):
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


_Declaration = tuple[str, DataMeta, _ArrayField | _StatsField, tuple[str, ...]]


def field_storage_scales(cls: type[BaseResult]) -> dict[str, float]:
    """Return DataMeta conversion factors by field, excluding custom fields.

    Invalid automatic declarations raise ValueError as on save and load.
    """
    return {name: storage_scale(meta) for name, meta, _, _ in _declarations(cls)}


def _declarations(cls: type[BaseResult]) -> list[_Declaration]:
    if not is_dataclass(cls):
        raise ValueError(
            f"{cls.__name__} must be a dataclass for automatic Result mapping"
        )
    annotations = get_type_hints(cls, include_extras=True)
    declared: list[_Declaration] = []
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
        declared.append((member.name, meta, codec, keys))
        names.update(keys)
    return declared
