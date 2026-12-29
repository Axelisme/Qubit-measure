"""Decode the attached axes of offline Native 3 imports in memory units."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    DataVariable,
    Variable,
    cast_labber_values,
)
from zcu_tools.datafile.container_models import Container
from zcu_tools.datafile.container_nodes import version_minor
from zcu_tools.experiment.metadata import RunMetadataContent, RunSnapshot
from zcu_tools.experiment.native_persistence import RestoredRun, restore_record
from zcu_tools.experiment.records import RunRecord

from migrations.container_v3 import load
from migrations.run_values import (
    LoadedRunValues,
    RunValueDeclaration,
    decode_run_values,
)

T_Result = TypeVar("T_Result")
T_Config = TypeVar("T_Config", bound=ConfigBase)


@dataclass(frozen=True)
class VariableAxisSpec:
    """Inner-first disk label/unit and conversion to the memory dtype.

    Divide by scale on read. field_name supplies a constructor argument for
    single logs. Fixed values identify historical positions, while generated
    indices must equal arange(N).
    """

    label: str
    unit: str
    field_name: str | None = None
    scale: float = 1.0
    dtype: type = np.float64
    generated: Literal["arange"] | None = None
    values: ArrayLike | None = field(default=None, kw_only=True)

    @classmethod
    def generated_arange(
        cls,
        *,
        label: str,
        unit: str,
        dtype: type = np.int64,
    ) -> VariableAxisSpec:
        """Declare indices 0..N-1 with the given persisted label/unit and dtype."""
        return cls(label=label, unit=unit, dtype=dtype, generated="arange")


@dataclass(frozen=True)
class VariableZSpec:
    """Channel field, disk label and unit, disk/memory ratio and memory dtype."""

    field_name: str
    label: str
    unit: str
    scale: float = 1.0
    dtype: type = np.float64


@dataclass(frozen=True)
class LoadedVariableData:
    """Validated arrays for one loaded Data Variable.

    variable is its lowercase snake_case identity. axes are 1D arrays in
    inner-first order and memory units. z is the measured memory-unit array,
    shaped by the reversed axis lengths, with the VariableZSpec memory dtype.
    """

    variable: DataVariable
    axes: tuple[np.ndarray, ...]
    z: np.ndarray


@dataclass(frozen=True)
class GroupedLoadData(Generic[T_Config]):
    """Validated grouped arrays used to rebuild an experiment Result.

    variables maps each present DataVariable identity to its memory-unit loaded
    arrays. Absent optional variables have no entry. run_values contains the
    fixed values already decoded and converted to memory units. Result builders
    reconstruct from these inputs before typed cfg validation.
    """

    variables: Mapping[DataVariable, LoadedVariableData]
    run_values: LoadedRunValues = field(default_factory=LoadedRunValues, kw_only=True)

    def variable(self, variable: str | DataVariable) -> LoadedVariableData:
        """Get loaded arrays by snake_case identity; invalid/missing names raise ValueError."""
        data_variable = DataVariable(variable)
        try:
            return self.variables[data_variable]
        except KeyError:
            raise ValueError(
                f"loaded grouped data is missing variable {variable!r}"
            ) from None


@dataclass(frozen=True)
class VariableSpec:
    """One disk key, inner-first coordinates and channel. Reject malformed
    present variables even when required=False permits a missing channel.
    """

    variable: str | DataVariable
    axes: tuple[VariableAxisSpec, ...]
    z: VariableZSpec
    required: bool = field(default=True, kw_only=True)

    @property
    def data_variable(self) -> DataVariable:
        """Return the validated snake_case identity for this mapping."""
        return DataVariable(self.variable)

    def loaded_from_variable(
        self, variable: Variable, *, context: str
    ) -> LoadedVariableData:
        """Validate container coordinates/units/dtypes and restore memory units.

        context labels malformed numeric arrays, axis names/units/lengths, value
        unit and generated-coordinate errors. Container axes are NumPy ordered;
        the returned loaded axes are declaration ordered (inner-first).
        No cfg or metadata is interpreted and input arrays are not changed.
        """
        if variable.values.dtype.kind not in "iufc":
            raise ValueError(f"{context}: signal requires a numeric dtype")
        if len(variable.axes) != len(self.axes):
            raise ValueError(f"{context}: wrong number of axes")
        if variable.unit != self.z.unit:
            raise ValueError(
                f"{context}: signal unit {variable.unit!r} != {self.z.unit!r}"
            )
        loaded_axes: list[np.ndarray] = []
        for actual, expected in zip(reversed(variable.axes), self.axes, strict=True):
            if actual.name != expected.label or actual.unit != expected.unit:
                raise ValueError(
                    f"{context}: axis {actual.name!r}/{actual.unit!r} != {expected.label!r}/{expected.unit!r}"
                )
            if actual.values.dtype.kind not in "iufc":
                raise ValueError(f"{context}: axis requires a numeric dtype")
            if actual.values.ndim != 1:
                raise ValueError(f"{context}: axis must be 1D")
            values = _cast_memory_values(
                actual.values / expected.scale,
                expected.dtype,
                context=f"{context} axis",
            )
            if expected.generated == "arange" and not np.array_equal(
                values, np.arange(len(values), dtype=values.dtype)
            ):
                raise ValueError(f"{context}: axis must equal arange(N)")
            loaded_axes.append(values)
        self._validate_shape(
            variable.values, [axis.values for axis in reversed(variable.axes)], context
        )
        values = _cast_memory_values(
            variable.values / self.z.scale,
            self.z.dtype,
            context=f"{context} signal",
        )
        return LoadedVariableData(
            variable=self.data_variable,
            axes=tuple(loaded_axes),
            z=values,
        )

    def _validate_shape(
        self, z_values: np.ndarray, axis_values: list[np.ndarray], context: str
    ) -> None:
        expected_shape = tuple(axis.shape[0] for axis in reversed(axis_values))
        if z_values.shape != expected_shape:
            raise ValueError(
                f"{context}: axis lengths disagree with z dimensions; "
                f"z shape {z_values.shape} != expected {expected_shape}"
            )


@dataclass(frozen=True)
class GroupedAxesSpec(Generic[T_Result, T_Config]):
    """One historical tag, cfg identity and typed reconstruction from disk logs.

    variables declares required and optional inputs in disk order. run_values
    names fixed inputs in docs/run_values. result_builder receives decoded
    values and must return result_type; result_validator may reject a result
    before the concrete cfg is restored.
    """

    variables: tuple[VariableSpec, ...]
    result_type: type[T_Result]
    cfg_type: type[T_Config]
    tag: str
    result_builder: Callable[[GroupedLoadData[T_Config]], T_Result]
    result_validator: Callable[[T_Result], None] | None = None
    cfg_schema_version: str = "1.0"  # declaration-owned cfg major.minor
    run_values: tuple[RunValueDeclaration, ...] = field(default=(), kw_only=True)


def _cast_memory_values(values: ArrayLike, dtype: type, *, context: str) -> np.ndarray:
    target_dtype = np.dtype(dtype)
    if target_dtype.kind in {"i", "u"}:
        # Integer coordinates use the typed mapping's existing rounding contract.
        real_array = cast_labber_values(values, np.dtype(np.float64), context=context)
        rounded = np.round(real_array)
        if not np.allclose(real_array, rounded):
            raise ValueError(f"{context} values must be integers")
        return rounded.astype(target_dtype)
    return cast_labber_values(values, target_dtype, context=context)


def restore_run(
    stored: Container, *, spec: GroupedAxesSpec[T_Result, T_Config]
) -> RestoredRun[RunRecord[T_Config, T_Result]]:
    """Decode an offline Native 3 import without changing its documents.

    Reject mismatched versions, experiments, malformed data or envelopes with
    ValueError. Missing optional variables stay absent. A concrete cfg failure
    emits CfgUnavailableWarning and preserves the result with cfg=None.
    """
    version_minor(stored.attrs.format_version, 3)
    try:
        recorded = RunMetadataContent(stored.docs["metadata"]).experiment
    except KeyError as error:
        raise ValueError(f"/docs/metadata: {error}") from error
    if recorded != spec.tag:
        raise ValueError(
            f"/docs/metadata: experiment {recorded!r} does not match {spec.tag!r}"
        )
    variables = spec.variables
    missing = {
        str(variable.data_variable) for variable in variables if variable.required
    } - stored.vars.keys()
    if missing:
        raise ValueError(
            f"/vars: missing variables {sorted(missing)}; "
            "see docs/storage-format-history/INDEX.md"
        )
    loaded = {
        variable.data_variable: variable.loaded_from_variable(
            stored.vars[str(variable.data_variable)],
            context=f"{spec.tag}: /vars/{variable.data_variable}",
        )
        for variable in variables
        if str(variable.data_variable) in stored.vars
    }

    run_values = decode_run_values(stored.docs, spec.run_values, stored.vars)
    result = spec.result_builder(
        GroupedLoadData(variables=loaded, run_values=run_values)
    )
    if not isinstance(result, spec.result_type):
        raise TypeError(
            f"GroupedAxesSpec builder must return {spec.result_type.__name__}"
        )
    if spec.result_validator is not None:
        spec.result_validator(result)
    return restore_record(
        stored.docs,
        result,
        cfg_type=spec.cfg_type,
        cfg_schema_version=spec.cfg_schema_version,
    )


def load_run(
    source: Path, *, spec: GroupedAxesSpec[T_Result, T_Config]
) -> tuple[RunRecord[T_Config, T_Result], RunSnapshot]:
    """Read an exact Native 3 path for offline validation or reanalysis.

    Return the decoded record and original snapshot. Propagate I/O errors and
    reject malformed snapshots or data with ValueError. See restore_run for
    the distinction between invalid documents and an unavailable typed cfg.
    """
    stored = load(source)
    try:
        record = restore_run(stored, spec=spec).record
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
    return record, RunMetadataContent(record.metadata).snapshot
