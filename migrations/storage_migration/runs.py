"""Offline migration runs ownership."""

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from zcu_tools.datafile import (
    Container,
    JsonObject,
    json_values_equal,
    load,
    save,
)
from zcu_tools.experiment.metadata import CfgSnapshot, RunMetadata, RunSnapshot
from zcu_tools.resources.entry import (
    ArtifactKey,
    ResultEntry,
    SaveLayout,
    new_run_id,
)

from migrations.legacy_labber import load_legacy_labber_payload

from .errors import MigrationInputError
from .evidence import has_legacy_expression, parse_utc_time
from .labber_comment import decode_labber_comment
from .labber_snapshot import LabberSnapshotError, load_labber_device_snapshot
from .models import (
    KeyMappingItem,
    LegacyRunEvidence,
    MigrationFileState,
    MigrationMapping,
    MigrationRunEvidenceDocument,
    RunAssignment,
)
from .paths import contained_path, source_removed
from .preservation import preserve_database_files, preserve_result_files
from .processed_spectrums import convert_processed_spectrums
from .state import MigrationSession, clear_pending, record_pending

# ADR-0063: These historical Labber pairs have no current single-variant
# Native declaration. Preserve the original without allocating a Native run.
_PRESERVATION_ONLY = {
    ("singleshot/t1/t1_with_tone_sweep", "T1WithToneSweepCfg"),
    ("twotone/ge/zigzag_scan", "ZigZagScanCfg"),
}


def _check_evidence(evidence: LegacyRunEvidence, entry: ResultEntry | None) -> None:
    if evidence.cfg is None:
        raise ValueError("cfg.cfg_type: missing explicit historical identity")
    if has_legacy_expression(evidence.cfg.values):
        raise ValueError("cfg: legacy expression cannot be converted")
    for path, parameter in evidence.snapshot.params.items():
        source = parameter.source
        parse_utc_time(source.at, f"snapshot.params.{path}.source.at")
        if source.source != "manual":
            if entry is None:
                raise ValueError(f"snapshot.params.{path}: ledger source is not proven")
            try:
                entry.ledger.get(source.source)
            except KeyError as exc:
                raise ValueError(
                    f"snapshot.params.{path}: unresolved ledger event {source.source!r}"
                ) from exc


def _run_metadata(
    legacy: LegacyRunEvidence,
    assignment: RunAssignment,
    entry_name: str,
    native_tag: str,
    device_snapshot: dict[str, JsonObject] | None,
) -> RunMetadata:
    snapshot = legacy.snapshot
    return RunMetadata(
        run_id=assignment.run_id,
        experiment=native_tag,
        started_at=legacy.started_at,
        finished_at=None if legacy.started_at is None else legacy.finished_at,
        completion="unknown" if legacy.started_at is None else legacy.completion,
        snapshot=RunSnapshot(
            entry_name=entry_name, point=snapshot.point, roles=snapshot.roles
        ),
        provenance=legacy.provenance,
        device_snapshot=device_snapshot,
    )


def _load_payload(
    source: Path,
    legacy: LegacyRunEvidence,
    session: MigrationSession,
    entry: ResultEntry | None,
    mapping: MigrationMapping,
) -> Container:
    if legacy.cfg is None:
        raise ValueError("cfg.cfg_type: missing explicit historical identity")
    identity = (legacy.experiment, legacy.cfg.cfg_type)
    schema = mapping.data_schemas.get(identity)
    if schema is None:
        raise ValueError(f"Undeclared native schema (tag, cfg_type) {identity!r}")
    if session.baseline(source) != legacy.source_hash:
        raise ValueError(
            "source_hash: acquisition evidence disagrees with source bytes"
        )
    _check_evidence(legacy, entry)
    payload, metadata = load_legacy_labber_payload(source, schema=schema)
    known_tags = {
        tag for tag, _cfg_type in mapping.data_schemas.keys() | _PRESERVATION_ONLY
    }
    tags = set(metadata.tags) & known_tags
    if tags and tags != {legacy.experiment}:
        raise ValueError(
            f"experiment: evidence {legacy.experiment!r} disagrees with file tags {sorted(tags)!r}"
        )
    comment = decode_labber_comment(metadata.comment)
    if comment.cfg is not None and not json_values_equal(
        comment.cfg, legacy.cfg.values
    ):
        raise ValueError("cfg: evidence disagrees with file comment.cfg")
    return payload


def _assignment(
    session: MigrationSession, source: Path, source_hash: str, historical_id: str | None
) -> RunAssignment:
    assignment = next(
        (item for item in session.manifest.runs if item.source == source), None
    )
    if assignment is None:
        at = datetime.now(timezone.utc)
        run_id = new_run_id(at=at) if historical_id is None else historical_id
        if any(item.run_id == run_id for item in session.manifest.runs):
            raise MigrationInputError(f"{source}: duplicate run_id {run_id!r}")
        assignment = RunAssignment(
            source=source,
            source_hash=source_hash,
            run_id=run_id,
            assigned_at=at,
        )
        session.manifest = replace(
            session.manifest, runs=(*session.manifest.runs, assignment)
        )
        session.checkpoint()
    elif assignment.source_hash != source_hash:
        raise MigrationInputError(f"{source}: run assignment hash changed")
    return assignment


def _validate_native(
    session: MigrationSession,
    native: MigrationFileState,
    experiment: str,
    cfg_type: str,
    validate_native: Callable[[Path, str, str], None],
) -> MigrationFileState:
    session.verify_destination(native)
    if native.native_validated:
        return native
    try:
        load(native.destination)
        validate_native(native.destination, experiment, cfg_type)
        session.verify_destination(native)
        native = replace(native, native_validated=True)
        session.update_file(native)
        session.failure(native.source, "validate_native", None)
        return native
    except Exception as exc:
        # Keep the published native and Labber source for explicit retry.
        session.failure(native.source, "validate_native", exc)
        raise


def _convert_run(
    session: MigrationSession,
    entry: ResultEntry | None,
    mapping: MigrationMapping,
    legacy: LegacyRunEvidence,
    validate_cfg: Callable[[str, CfgSnapshot], None],
    validate_native: Callable[[Path, str, str], None],
) -> None:
    source = session.manifest.report.source.database_path / legacy.source
    cfg = legacy.cfg
    if cfg is None:
        record_pending(
            session,
            source,
            "run evidence",
            "cfg.cfg_type: missing explicit historical identity; native conversion pending",
        )
        return
    native = session.state(source, "native")
    payload = None
    device_snapshot = None
    if native is None or native.phase == "planned":
        try:
            payload = _load_payload(source, legacy, session, entry, mapping)
            validate_cfg(legacy.experiment, cfg)
            projection = mapping.run_payload_projections.get(
                (legacy.experiment, cfg.cfg_type)
            )
            if projection is not None:
                payload = projection(payload)
        except MigrationInputError:
            raise
        except ValueError as exc:
            record_pending(session, source, "run evidence", str(exc))
            return
        try:
            device_snapshot = load_labber_device_snapshot(source)
        except LabberSnapshotError as error:
            record_pending(session, source, "device snapshot pending", str(error))
        else:
            clear_pending(session, source, "device snapshot pending")
    clear_pending(session, source, "run evidence")
    assignment = _assignment(session, source, legacy.source_hash, legacy.run_id)
    destination = session.manifest.report.destination
    layout = SaveLayout(
        result_path=destination.result_path,
        database_path=destination.database_path,
        stem=legacy.experiment.replace("/", "_") + "_" + assignment.run_id,
        point=legacy.snapshot.point,
        saved_at=assignment.assigned_at,
    )
    outputs = layout.outputs(ArtifactKey(section="run", name="data", member="data"))
    native_path = next(item.path for item in outputs if item.format == "data_h5")
    report = session.manifest.report
    mappings = tuple(
        item
        for item in report.key_mappings
        if not (
            item.old_file == source
            and item.old_key in ("snapshot.entry_name", "run_id", "started_at")
        )
    )
    session.report(
        replace(
            report,
            key_mappings=(
                *mappings,
                KeyMappingItem(
                    old_file=source,
                    old_key="snapshot.entry_name",
                    new_file=native_path,
                    new_path="/docs/metadata/snapshot/entry_name",
                    action="value",
                    reason="Record the destination entry folder name; preserve legacy acquisition names in migration evidence.",
                ),
                KeyMappingItem(
                    old_file=source,
                    old_key="run_id",
                    new_file=native_path,
                    new_path="/docs/metadata/run_id",
                    action="value",
                    reason=(
                        f"遷移賦值: {assignment.run_id}; allocated by new_run_id, not a historical ID or acquisition time."
                        if legacy.run_id is None
                        else f"Preserve trusted historical run_id: {assignment.run_id}."
                    ),
                ),
                KeyMappingItem(
                    old_file=source,
                    old_key="started_at",
                    new_file=native_path,
                    new_path="/docs/metadata/started_at",
                    action="value",
                    reason=(
                        "Unproven start: container metadata started_at=None, completion=unknown, finished_at=None. Original evidence retained in migration manifest."
                        if legacy.started_at is None
                        else "Preserve proven historical times and completion; do not infer from the assigned ID."
                    ),
                ),
            ),
        )
    )
    metadata = _run_metadata(
        legacy,
        assignment,
        session.manifest.identity.name,
        mapping.native_tags.get((legacy.experiment, cfg.cfg_type), legacy.experiment),
        device_snapshot,
    ).model_dump(mode="json")

    def build(path: Path) -> None:
        if payload is None:
            raise MigrationInputError(
                f"{source}: missing payload for native publication"
            )
        save(
            path,
            replace(
                payload,
                docs={
                    **payload.docs,
                    "cfg": {
                        "values": cfg.values,
                        "cfg_type": cfg.cfg_type,
                        "schema_version": cfg.schema_version,
                    },
                    "metadata": metadata,
                },
            ),
        )

    native = session.publish(source, native_path, operation="native", build=build)
    if session.dry_run:
        return
    native = _validate_native(
        session, native, legacy.experiment, cfg.cfg_type, validate_native
    )
    session.completed(native)
    relative = source.relative_to(session.manifest.report.source.database_path)
    labber_path = contained_path(
        destination.database_path / "Labber" / relative, destination.database_path
    )
    # Reuse only this manifest's verified raw copy after native validation, not
    # an arbitrary existing destination. Keep the earlier preservation history.
    if (
        session.state(source, "copy") is not None
        and session.state(source, "move_labber") is None
    ):
        copied = session.publish(source, labber_path, operation="copy")
        session.update_file(replace(copied, operation="move_labber"))
    moved = session.publish(source, labber_path, operation="move_labber")
    session.completed(moved)


def convert_data(
    session: MigrationSession,
    entry: ResultEntry | None,
    mapping: MigrationMapping,
    evidence_document: MigrationRunEvidenceDocument | None,
    validate_cfg: Callable[[str, CfgSnapshot], None],
    validate_native: Callable[[Path, str, str], None],
) -> None:
    """Convert evidence-backed Labber sources and preserve all original Labber bytes.

    session owns fixed run identities and publication recovery. entry resolves
    historical ledger references; mapping supplies disk schemas and optional
    canonical native-tag renames without changing historical callback identities.
    evidence_document is the selected complete historical evidence or None.
    validate_cfg purely checks the historical cfg before assignment/planning;
    ValueError is located pending, while other callback failures propagate.
    validate_native synchronously validates each published native before its source
    can be removed. Missing start uses native None/unknown/None. Missing run_id
    receives a migration-assigned ID; trusted historical IDs are retained. Both
    are fixed in the manifest before publication. Other missing/conflicting
    metadata is pending; execution, callback,
    identity/hash and I/O failures propagate and retain owned recovery state.
    All originals share Labber/<source-relative-path>. Failed conversion keeps
    its evidence pending and publishes an exact preservation copy, not native.
    The two superseded shared-tag sweep identities are preservation-only, not
    pending: neither identifies a current Native gain/frequency variant.
    Other unknown Database files keep entry-relative paths. Only validated native
    permits individual source removal; full cleanup still requires both parts.
    dry_run invokes only the pure cfg check and never writes or validates native."""
    convert_processed_spectrums(session)
    preserve_result_files(session)
    source_root = session.manifest.report.source.database_path
    evidence = (
        {}
        if evidence_document is None
        else {item.source: item for item in evidence_document.entries}
    )
    paths = {
        contained_path(path, source_root)
        for path in source_root.rglob("*")
        if not source_removed(path, session.manifest)
        and path.is_file()
        and path.suffix.lower() in (".hdf5", ".h5")
    }
    paths.update(
        state.source
        for state in session.manifest.files
        if state.operation in ("native", "move_labber")
    )
    for source in sorted(paths):
        legacy = evidence.get(source.relative_to(source_root))
        if legacy is None:
            record_pending(
                session,
                source,
                "run evidence",
                "Missing explicit historical experiment/cfg/snapshot evidence; native conversion pending",
            )
            continue
        if (
            legacy.cfg is not None
            and (legacy.experiment, legacy.cfg.cfg_type) in _PRESERVATION_ONLY
        ):
            # The existing raw copy pass preserves these bytes and evidence.
            clear_pending(session, source, "run evidence")
            continue
        _convert_run(session, entry, mapping, legacy, validate_cfg, validate_native)
    preserve_database_files(session)
    session.manifest = replace(session.manifest, data_complete=True)
    session.checkpoint()
