"""Map typed Results to Native 4 arrays and project Labber channels on demand."""

import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import TypeAdapter, ValidationError

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Container,
    ContainerAttrs,
    ContainerV4,
    DataArray,
    DataVariable,
    JsonObject,
    LabberMetadata,
    LabberPayload,
    Variable,
    encode_labber_comment,
    format_ext,
    load_v4,
    read_doc,
    save_v4,
    validate_data_arrays,
    validate_variable,
    variable_from_array,
    write_labber,
)
from zcu_tools.datafile.container_nodes import version_minor

from .metadata import (
    CfgSnapshot,
    RunMetadata,
    RunMetadataContent,
    RunSnapshot,
    validate_cfg_snapshot,
    validate_run_metadata,
)
from .records import RunRecord
from .result_data import BaseResult
from .run_spec import RunSpec

CfgT = TypeVar("CfgT", bound=ConfigBase)
ResultT = TypeVar("ResultT")
NativeT = TypeVar("NativeT", bound=Container | ContainerV4, covariant=True)
RecordT = TypeVar("RecordT", covariant=True)


class CfgUnavailableWarning(UserWarning):
    """Valid run data was restored, but its historical cfg cannot be typed."""


@dataclass(frozen=True)
class RestoredRun(Generic[RecordT]):
    """Typed record and its optional historical configuration diagnostic.

    record contains restored arrays and metadata. cfg_issue is None for valid cfg,
    otherwise the readable reason why cfg is unavailable. No defaults substitute
    for unavailable historical cfg.
    """

    record: RecordT
    cfg_issue: str | None


@dataclass(frozen=True)
class PreparedRunData(Generic[NativeT]):
    """One record's detached cfg, numeric container and Labber export options.

    container holds Native arrays in storage units. cfg retains complete JSON
    values and declaration identity. labber_metadata carries raw comment and tags,
    not a cfg envelope. labber_layout is common or independent, from the spec.
    labber_variables selects declared names. Without a selection or derived
    projection all present variables are exported.
    experiment_tag is the persistence declaration identity, independent of
    mutable Labber export tags. Construction copies mappings and cfg/metadata
    but shares large arrays.
    Callers must not mutate shared measurement
    arrays or a Result used for derived export during saving. Preparation
    performs no I/O.
    """

    container: NativeT
    cfg: CfgSnapshot
    labber_metadata: LabberMetadata
    experiment_tag: str
    labber_layout: Literal["common", "independent"] = "common"
    labber_variables: tuple[str, ...] | None = field(default=None, kw_only=True)
    _labber_projection: Callable[[], Mapping[str, Variable]] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "container",
            replace(
                self.container,
                vars=dict(self.container.vars),
                docs=deepcopy(self.container.docs),
                groups=dict(self.container.groups),
            ),
        )
        object.__setattr__(self, "cfg", deepcopy(self.cfg))
        object.__setattr__(self, "labber_metadata", deepcopy(self.labber_metadata))

    def to_labber_container(self) -> Container:
        """Project prepared SI variables in order using the declaration's selection.

        A derived projection receives the original Result in memory units.
        Its exceptions propagate; invalid variable names, axes or shapes and
        empty mappings raise ValueError. Absent optional variables stay absent
        in a selection. This performs no I/O, does not mutate the Native
        container and leaves grid and layout checks to the Labber writer.
        """
        if self._labber_projection is not None:
            variables = dict(self._labber_projection())
            if not variables:
                raise ValueError("labber_builder must return at least one variable")
            for name, variable in variables.items():
                DataVariable(name)
                validate_variable(variable)
            if isinstance(self.container, Container):
                return replace(self.container, vars=variables)
            return _labber_container(variables)
        if isinstance(self.container, ContainerV4):
            return _project_arrays(self.container.vars, self.labber_variables)
        if self.labber_variables is None:
            return self.container
        return replace(
            self.container,
            vars={
                name: variable
                for name, variable in self.container.vars.items()
                if name in self.labber_variables
            },
        )

    def validate_metadata(self, metadata: JsonObject) -> RunMetadata:
        """Validate native history and its declaration tag without performing I/O.

        Return typed evidence; missing/invalid fields or an experiment mismatch
        raise ValueError naming /docs/metadata. Extra keys remain in the caller's
        document for writing, not in this typed projection.
        """
        projected = validate_run_metadata(metadata)
        if projected.experiment != self.experiment_tag:
            raise ValueError(
                f"/docs/metadata: experiment {projected.experiment!r} does not match {self.experiment_tag!r}"
            )
        return projected

    def save_native(
        self: "PreparedRunData[ContainerV4]",
        path: Path,
        metadata: JsonObject,
        *,
        replace: bool = False,
    ) -> None:
        """Write the named arrays and validated documents at an exact path.

        Refuse existing files unless replace=True. Validation and I/O errors propagate.
        """
        save_v4(path, self.to_container(metadata), replace=replace)

    def to_container(
        self: "PreparedRunData[ContainerV4]", metadata: JsonObject
    ) -> ContainerV4:
        """Attach the saved record's complete metadata and cfg to the named arrays.

        Reject invalid cfg or metadata and mismatched tags with ValueError.
        Keep unknown documents, groups and attributes. No I/O occurs.
        """
        validate_cfg_snapshot(self.cfg)
        self.validate_metadata(metadata)
        json_object = TypeAdapter(JsonObject)
        docs = dict(self.container.docs)
        docs["cfg"] = json_object.validate_python(
            TypeAdapter(CfgSnapshot).dump_python(self.cfg, mode="json")
        )
        docs["metadata"] = deepcopy(json_object.validate_python(metadata))
        return replace(self.container, docs=docs)


def _project_arrays(
    arrays: Mapping[str, DataArray], selection: tuple[str, ...] | None
) -> Container:
    variables: dict[str, Variable] = {}
    for name, array in arrays.items():
        if selection is not None and name not in selection:
            continue
        if selection is None and (not array.dims or array.dims == (name,)):
            continue
        variables[name] = variable_from_array(arrays, name, index_missing=True)
    return _labber_container(variables)


def _labber_container(variables: Mapping[str, Variable]) -> Container:
    return Container(
        vars=variables,
        docs={},
        groups={},
        attrs=ContainerAttrs("3.0", "zcu_tools.experiment", "labber-export", {}),
    )


def prepare_run_data(
    source: RunRecord[CfgT, ResultT],
    *,
    spec: RunSpec[ResultT, CfgT],
    comment: str,
) -> PreparedRunData[ContainerV4]:
    """Prepare every Native array, the cfg snapshot and raw Labber comment.

    Validate all arrays before selecting channels. Defer derived channels
    and Labber grid validation until export. Metadata may be absent until
    Native saving. Invalid cfg, result or comment raises TypeError or
    ValueError. No I/O, live capture or source mutation occurs.
    """
    if source.cfg is None:
        raise ValueError("RunRecord.cfg is None; cannot save without configuration")
    if not isinstance(source.cfg, spec.cfg_type):
        raise TypeError(f"cfg must be {spec.cfg_type.__name__}")
    if not isinstance(source.result, spec.result_type):
        raise TypeError(f"Result must be {spec.result_type.__name__}")
    comment = TypeAdapter(str).validate_python(comment, strict=True)
    if not isinstance(source.result, BaseResult):
        raise TypeError("RunSpec requires a BaseResult")
    arrays = source.result.save()
    validate_data_arrays(arrays)
    container_v4 = ContainerV4(
        vars=arrays,
        docs={},
        groups={},
        attrs=ContainerAttrs("4.0", "zcu_tools.experiment", "experiment-run", {}),
    )
    return _prepare_named(
        container_v4,
        _cfg_snapshot(source.cfg, spec.cfg_type, spec.cfg_schema_version),
        source.result,
        spec,
        comment,
    )


def _prepare_named(
    container: ContainerV4,
    cfg: CfgSnapshot,
    result: ResultT,
    spec: RunSpec[ResultT, CfgT],
    comment: str,
) -> PreparedRunData[ContainerV4]:
    return PreparedRunData(
        container,
        cfg,
        LabberMetadata(comment=comment, tags=spec.tag),
        spec.tag,
        spec.labber_layout,
        labber_variables=spec.labber_variables,
        _labber_projection=partial(spec.labber_builder, result)
        if spec.labber_builder is not None
        else None,
    )


def restore_trace(
    stored: ContainerV4, *, spec: RunSpec[ResultT, CfgT]
) -> LabberPayload:
    """Project one validated trace without requiring a usable typed cfg.

    Use the selected or derived Labber channel in disk units, with inner-first
    axes. An empty or ambiguous acquisition raises ValueError.
    """
    restored = restore_run(stored, spec=spec)
    prepared = _prepare_named(
        stored, _read_cfg_snapshot(stored.docs), restored.record.result, spec, ""
    )
    variables = prepared.to_labber_container().vars
    if len(variables) != 1:
        raise ValueError("Expected exactly one exported workflow trace")
    ((name, variable),) = variables.items()
    if not variable.axes or not variable.values.size:
        raise ValueError("Empty acquisition")
    return LabberPayload(
        (name, variable.unit, variable.values), list(reversed(variable.axes))
    )


def save_labber(
    source: RunRecord[CfgT, ResultT],
    destination: Path,
    *,
    spec: RunSpec[ResultT, CfgT],
    comment: str | None = None,
    tag: str | None = None,
) -> None:
    """Export a record to the caller's Labber-normalized local path.

    cfg must be present. comment is appended to the cfg JSON envelope; tag
    overrides spec.tag. Validate all present mapped SI variables, even those
    excluded from Labber. Then apply the Labber selection or builder and layout
    for grouped exports, requiring a common grid unless independent is declared.
    Invalid arrays or cfg raise ValueError/TypeError; existing paths raise
    FileExistsError. I/O errors propagate. No native file, path reservation
    or live capture occurs.
    """
    prepared = prepare_run_data(source, spec=spec, comment=comment or "")
    write_labber(
        Path(format_ext(str(destination))),
        prepared.to_labber_container(),
        metadata=replace(
            prepared.labber_metadata,
            comment=encode_labber_comment(prepared.cfg.values, comment),
            tags=[tag] if tag is not None else prepared.labber_metadata.tags,
        ),
        grouped_layout=prepared.labber_layout,
    )


def save_run(
    source: RunRecord[CfgT, ResultT],
    destination: Path,
    *,
    spec: RunSpec[ResultT, CfgT],
    replace: bool = False,
) -> None:
    """Save a typed record with its own metadata at the exact native path.

    source.cfg and metadata must be present; metadata.experiment must match tag.
    Store result.save() in Native major 4 storage units alongside cfg and
    metadata JSON documents. Invalid inputs raise ValueError or
    TypeError before I/O. Existing files raise FileExistsError unless replace=True.
    Atomic publication and I/O errors belong to datafile. No live state or legacy
    format is guessed.
    """
    metadata = validate_run_metadata(source.metadata)
    if metadata.experiment != spec.tag:
        raise ValueError(
            f"{destination}: experiment {metadata.experiment!r} does not match {spec.tag!r}"
        )
    prepared = prepare_run_data(source, spec=spec, comment="")
    prepared.save_native(destination, source.metadata, replace=replace)


def _cfg_snapshot(
    cfg: ConfigBase | None, cfg_type: type[ConfigBase], version: str
) -> CfgSnapshot:
    if cfg is None:
        raise ValueError("RunRecord.cfg is None; cannot save without configuration")
    if not isinstance(cfg, cfg_type):
        raise TypeError(f"cfg must be {cfg_type.__name__}")
    return CfgSnapshot(
        values=TypeAdapter(JsonObject).validate_python(cfg.model_dump(mode="json")),
        cfg_type=cfg_type.__name__,
        schema_version=version,
    )


def load_run(
    source: Path,
    *,
    spec: RunSpec[ResultT, CfgT],
) -> tuple[RunRecord[CfgT, ResultT], RunSnapshot]:
    """Load a record and its historical snapshot using an explicit declaration.

    This tuple retains the snapshot convenience contract. Both items come from
    the same metadata content. The complete snapshot validates that section;
    unused metadata sections remain deferred. Invalid used fields/data/cfg raise a
    source-located ValueError. I/O errors propagate. Incompatible typed cfg emits
    CfgUnavailableWarning and leaves valid arrays/metadata available with cfg=None.
    """
    record = load_run_with_metadata(source, spec=spec)
    return record, RunMetadataContent(record.metadata).snapshot


def load_run_with_metadata(
    source: Path,
    *,
    spec: RunSpec[ResultT, CfgT],
) -> RunRecord[CfgT, ResultT]:
    """Read a Container once and return a typed record carrying all run metadata.

    source is the exact path, not a filename-derived identity. Container format
    and document/data validation errors name source; I/O errors propagate.
    Incompatible typed cfg warns and yields cfg=None after successful Result
    reconstruction. No live capture, registry lookup or Labber fallback occurs.
    RunSpec requires major 4. Metadata keys are retained; keep the original
    container to retain other documents.
    """
    container = load_v4(source)
    try:
        return restore_run(container, spec=spec).record
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
    except TypeError as error:
        raise TypeError(f"{source}: {error}") from error


def _validate_metadata_doc(doc: JsonObject) -> RunMetadata:
    try:
        return TypeAdapter(RunMetadata).validate_python(doc)
    except ValidationError as error:
        raise ValueError(f"/docs/metadata: {error}") from error


def device_snapshot_from_container(
    container: Container | ContainerV4,
) -> dict[str, JsonObject] | None:
    """Project recorded device settings without requiring unrelated run evidence.

    Missing metadata/device_snapshot or explicit null means unrecorded (None).
    An empty mapping means no devices were recorded. Invalid snapshot structure
    raises ValueError naming /docs/metadata/device_snapshot. No cfg, provenance,
    arrays or identity fields are validated; no I/O or mutation occurs.
    Device owners validate the settings they actually consume.
    """
    document = container.docs.get("metadata", {})
    try:
        return TypeAdapter(dict[str, JsonObject] | None).validate_python(
            document.get("device_snapshot"), strict=True
        )
    except ValueError as error:
        raise ValueError(f"/docs/metadata/device_snapshot: {error}") from error


def metadata_content_from_container(
    container: Container | ContainerV4,
) -> RunMetadataContent:
    """Detach metadata without validating fields not requested by the caller.

    container has already been read; this performs no I/O or live lookup. Missing
    metadata raises ValueError naming /docs/metadata. The returned owner view
    validates each requested field; project() requests the complete schema.
    """
    try:
        return RunMetadataContent(container.docs["metadata"])
    except KeyError as error:
        raise ValueError(f"/docs/metadata: {error}") from error


def metadata_from_container(container: Container | ContainerV4) -> RunMetadata:
    """Validate and return typed historical evidence from container.docs/metadata.

    container is an already-read generic Container; no arrays or cfg are examined,
    no I/O occurs and the input is not changed. Unknown metadata keys remain in
    the Container but are not projected into RunMetadata. Missing/invalid metadata
    raises ValueError naming /docs/metadata; callers may attach their source path
    when translating that error. No live settings or default metadata substitute
    for missing historical evidence.
    """
    try:
        doc = container.docs["metadata"]
    except KeyError as error:
        raise ValueError(f"/docs/metadata: {error}") from error
    return _validate_metadata_doc(doc)


def read_run_metadata(path: Path) -> RunMetadata:
    """Read typed run metadata without loading arrays, cfg or the whole container.

    Only zcu.container 4.x headers are accepted (ADR-0080).
    This is an explicit complete projection using the full RunMetadata schema;
    unlike restore_run it validates every metadata field.
    Invalid metadata/format raises path-qualified ValueError; missing documents
    raise path-qualified KeyError and I/O errors propagate. No full-load fallback,
    live capture, registry lookup or filename-derived identity is used.
    """
    doc = read_doc(path, "metadata", major=4)
    try:
        return _validate_metadata_doc(doc)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def restore_run(
    stored: ContainerV4,
    *,
    spec: RunSpec[ResultT, CfgT],
) -> RestoredRun[RunRecord[CfgT, ResultT]]:
    """Restore a typed record and cfg diagnostic from an already-read container.

    RunSpec validates the named arrays of ContainerV4 before handing
    them to result_type.load(). Version or tag mismatches and malformed
    data or docs raise ValueError. An unavailable
    historical cfg warns and yields cfg=None with a diagnostic, while keeping
    the restored Result and original metadata.
    """
    version_minor(stored.attrs.format_version, 4)
    _check_stored_tag(stored, spec.tag)
    validate_data_arrays(stored.vars)
    result_type = spec.result_type
    if not issubclass(result_type, BaseResult):
        raise TypeError("RunSpec.result_type must be a BaseResult subclass")
    try:
        result = result_type.load(stored.vars)
    except KeyError as error:
        raise ValueError(f"/vars: missing array {error}") from error
    if not isinstance(result, spec.result_type):
        raise TypeError(f"Result.load must return {result_type.__name__}")
    return restore_record(
        stored.docs,
        result,
        cfg_type=spec.cfg_type,
        cfg_schema_version=spec.cfg_schema_version,
    )


def _check_stored_tag(stored: ContainerV4, tag: str) -> None:
    recorded = metadata_content_from_container(stored).experiment
    if recorded != tag:
        raise ValueError(
            f"/docs/metadata: experiment {recorded!r} does not match {tag!r}"
        )


def _read_cfg_snapshot(docs: Mapping[str, JsonObject]) -> CfgSnapshot:
    try:
        cfg = TypeAdapter(CfgSnapshot).validate_python(docs["cfg"])
    except (KeyError, ValidationError) as error:
        raise ValueError(f"/docs/cfg: {error}") from error
    validate_cfg_snapshot(cfg)
    return cfg


def restore_record(
    docs: Mapping[str, JsonObject],
    result: ResultT,
    *,
    cfg_type: type[CfgT],
    cfg_schema_version: str,
) -> RestoredRun[RunRecord[CfgT, ResultT]]:
    """Join a decoded Result with its original metadata and typed cfg.

    The caller has checked the metadata tag. A missing or malformed cfg
    envelope raises ValueError. An incompatible model, version or inaccessible
    asset emits CfgUnavailableWarning and leaves cfg=None with a diagnostic.
    """
    snapshot = _read_cfg_snapshot(docs)
    cfg, cfg_issue = _restore_cfg(snapshot, cfg_type, cfg_schema_version)
    if cfg_issue is not None:
        warnings.warn(cfg_issue, CfgUnavailableWarning, stacklevel=3)
    return RestoredRun(
        RunRecord(cfg=cfg, result=result, metadata=docs["metadata"]), cfg_issue
    )


def _restore_cfg(
    cfg: CfgSnapshot,
    cfg_type: type[CfgT],
    cfg_schema_version: str,
) -> tuple[CfgT | None, str | None]:
    if cfg.cfg_type != cfg_type.__name__:
        return (
            None,
            f"/cfg: cfg_type {cfg.cfg_type!r} does not match {cfg_type.__name__!r}",
        )
    if int(cfg.schema_version.split(".")[0]) != int(cfg_schema_version.split(".")[0]):
        return (
            None,
            f"/cfg: schema major {cfg.schema_version!r} does not match {cfg_schema_version!r} for {cfg.cfg_type}",
        )
    try:
        return cfg_type.model_validate(deepcopy(cfg.values), extra="ignore"), None
    except (ValidationError, OSError) as error:
        # An unavailable cfg asset must not discard validated acquired data.
        return None, f"/cfg: {cfg.cfg_type} validation failed: {error}"
