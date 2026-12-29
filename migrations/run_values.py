"""Read historical fixed values and project detunes for Labber imports."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.datafile import DataVariable, JsonObject, Variable

type _ResultValue = float | None | NDArray[np.floating] | tuple[ReadoutClasses, ...]


class _ClassesEntry(BaseModel):
    """One classified readout as stored in the document."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    labels: list[str]
    confusion: list[list[float]] | None


@dataclass(frozen=True, kw_only=True)
class RunValueAxis:
    """Disk variable and label of the axis aligned to a fixed vector."""

    variable: DataVariable
    label: str


@dataclass(frozen=True, kw_only=True)
class RunValueSpec:
    """Fixed scalar or axis-aligned vector in a Native 3 document.

    field_name identifies the Result value and wire_name its JSON key.
    Divide the disk number in unit by scale before converting to dtype.
    allow_unknown maps missing or null to None for scalars and NaN for vectors.
    """

    field_name: str
    wire_name: str
    unit: str
    scale: float = 1.0
    dtype: type = float
    allow_unknown: bool = False
    axis: RunValueAxis | None = None


@dataclass(frozen=True, kw_only=True)
class ReadoutClassesSpec:
    """Required disk key and corresponding Result field of ordered readout classes."""

    field_name: str
    wire_name: str = "readout_classes"


type RunValueDeclaration = RunValueSpec | ReadoutClassesSpec


@dataclass(frozen=True)
class LoadedRunValues:
    """Validated fixed values in Result memory units, keyed by Result field name.

    Constructed by the Native reader for grouped Result builders. Use the typed
    accessors; undeclared field names and mismatched declarations raise ValueError.
    """

    _fields: Mapping[str, tuple[RunValueDeclaration, _ResultValue]] = field(
        default_factory=dict
    )

    def vector[F: np.floating](self, name: str, *, dtype: type[F]) -> NDArray[F]:
        """Read an aligned vector by Result field name and exact declared dtype."""
        declaration, value = self._number(name)
        if declaration.dtype is not dtype or not isinstance(value, np.ndarray):
            raise ValueError(f"run value {name!r} is not a vector with dtype {dtype}")
        return np.asarray(value, dtype=dtype)

    def readout_classes(self, name: str) -> tuple[ReadoutClasses, ...]:
        """Read the classes of each classified readout, in declared readout order."""
        _, value = self._field(name)
        if not isinstance(value, tuple):
            raise ValueError(f"run value {name!r} is not a readout class list")
        return value

    def result_fields(self) -> dict[str, _ResultValue]:
        """Return a fresh mapping of fixed values for a single Result constructor."""
        return {name: value for name, (_, value) in self._fields.items()}

    def _number(
        self, name: str
    ) -> tuple[RunValueSpec, float | None | NDArray[np.floating]]:
        declaration, value = self._field(name)
        if isinstance(declaration, ReadoutClassesSpec) or isinstance(value, tuple):
            raise ValueError(f"run value {name!r} is a readout class list")
        return declaration, value

    def _field(self, name: str) -> tuple[RunValueDeclaration, _ResultValue]:
        try:
            return self._fields[name]
        except KeyError:
            raise ValueError(f"undeclared run value Result field {name!r}") from None


def encode_detune(
    variables: Mapping[str, Variable],
    declarations: tuple[RunValueDeclaration, ...],
    value: NDArray[np.float64] | None,
) -> JsonObject:
    """Encode a missing single detune or one mux detune per tone in MHz.

    Use the historical log's axis, unit and scale. Reject unexpected
    declarations, shapes and invalid numbers with ValueError.
    """
    (spec,) = declarations
    if not isinstance(spec, RunValueSpec):
        raise ValueError("expected a numeric detune declaration")
    path = f"/docs/run_values/values/{spec.wire_name}/value"
    entry: JsonObject = {
        "unit": spec.unit,
        "value": _encode_value(value, spec, variables, path=path),
    }
    return {"version": 1, "values": {spec.wire_name: entry}}


def decode_run_values(
    docs: Mapping[str, JsonObject],
    declarations: tuple[RunValueDeclaration, ...],
    variables: Mapping[str, Variable],
) -> LoadedRunValues:
    """Restore declared values from Native docs, ignoring undeclared entries.

    variables contains validated disk arrays and coordinates. Missing values
    use the unknown policy; malformed data raises ValueError with the disk path.
    An empty declaration ignores the document.
    """
    if not declarations:
        return LoadedRunValues()
    values = _entries(docs.get("run_values"))
    return LoadedRunValues(
        {s.field_name: (s, _decode_entry(values, s, variables)) for s in declarations}
    )


def _entries(document: JsonObject | None) -> JsonObject:
    if document is None:
        return {}
    version = document.get("version")
    if type(version) is not int or version != 1:
        raise ValueError(
            f"/docs/run_values/version: expected integer 1, got {version!r}"
        )
    values = document.get("values")
    if not isinstance(values, dict):
        raise ValueError("/docs/run_values/values: expected an object")
    return values


def _decode_entry(
    values: JsonObject, spec: RunValueDeclaration, variables: Mapping[str, Variable]
) -> _ResultValue:
    path = f"/docs/run_values/values/{spec.wire_name}"
    if spec.wire_name not in values:
        return _missing_value(spec, variables, path=path)
    entry = values[spec.wire_name]
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: expected an object")
    if isinstance(spec, ReadoutClassesSpec):
        return _decode_classes(entry.get("value"), path=f"{path}/value")
    if entry.get("unit") != spec.unit:
        raise ValueError(
            f"{path}/unit: expected {spec.unit!r}, got {entry.get('unit')!r}"
        )
    if "value" not in entry:
        raise ValueError(f"{path}/value: missing value")
    value = entry["value"]
    if spec.axis is None:
        return _scaled_scalar(value, spec, path=f"{path}/value", saving=False)
    length = _axis_length(spec.axis, variables)
    return _decode_vector(value, spec, length=length, path=f"{path}/value")


def _axis_length(axis: RunValueAxis, variables: Mapping[str, Variable]) -> int:
    # The declaration and the Native variable validator guarantee a unique match.
    return next(
        len(coordinate.values)
        for coordinate in variables[axis.variable].axes
        if coordinate.name == axis.label
    )


def _missing_value(
    spec: RunValueDeclaration, variables: Mapping[str, Variable], *, path: str
) -> _ResultValue:
    if isinstance(spec, ReadoutClassesSpec) or not spec.allow_unknown:
        raise ValueError(
            f"{path}: required run value is missing; use the matching older version "
            "or inspect the original file"
        )
    if spec.axis is None:
        return None
    length = _axis_length(spec.axis, variables)
    return np.full(length, np.nan, dtype=spec.dtype)


def _encode_value(
    value: object, spec: RunValueSpec, variables: Mapping[str, Variable], *, path: str
) -> JsonValue:
    if spec.axis is None:
        return _scaled_scalar(value, spec, path=path, saving=True)
    length = _axis_length(spec.axis, variables)
    if not isinstance(value, np.ndarray) or value.shape != (length,):
        raise ValueError(f"{path}: expected a 1D vector of length {length}")
    if value.dtype != np.dtype(spec.dtype):
        raise ValueError(f"{path}: expected memory dtype {np.dtype(spec.dtype)}")
    encoded: list[JsonValue] = [
        _scaled_scalar(
            None if np.isnan(item) else float(item),
            spec,
            path=f"{path}/{index}",
            saving=True,
        )
        for index, item in enumerate(value)
    ]
    return encoded


def _decode_classes(value: JsonValue, *, path: str) -> tuple[ReadoutClasses, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected an array")
    try:
        return tuple(
            ReadoutClasses(
                tuple(item.labels),
                None
                if item.confusion is None
                else np.array(item.confusion, dtype=np.float64),
            )
            for item in TypeAdapter(list[_ClassesEntry]).validate_python(value)
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _decode_vector(
    value: JsonValue, spec: RunValueSpec, *, length: int, path: str
) -> NDArray[np.floating]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{path}: expected a 1D array of length {length}")
    numbers = [
        _scaled_scalar(item, spec, path=f"{path}/{index}", saving=False)
        for index, item in enumerate(value)
    ]
    wide = np.asarray(
        [np.nan if number is None else number for number in numbers], dtype=np.float64
    )
    with np.errstate(over="ignore", under="ignore"):
        vector = wide.astype(spec.dtype, copy=False)
    if np.isinf(vector).any():
        raise ValueError(f"{path}: number exceeds finite {np.dtype(spec.dtype)} range")
    if ((vector == 0.0) & (wide != 0.0)).any():
        raise ValueError(f"{path}: nonzero number underflows to zero in {vector.dtype}")
    return vector


def _scaled_scalar(
    value: object, spec: RunValueSpec, *, path: str, saving: bool
) -> float | None:
    if value is None and spec.allow_unknown:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a finite number")
    try:
        scaled = value * spec.scale if saving else value / spec.scale
    except OverflowError as error:
        raise ValueError(f"{path}: number exceeds finite float range") from error
    if not math.isfinite(scaled):
        raise ValueError(f"{path}: number exceeds finite float range")
    if scaled == 0.0 and value != 0.0:
        raise ValueError(f"{path}: nonzero number underflows to zero during scaling")
    return scaled
