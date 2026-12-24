"""Offline migration bootstrap ownership."""

import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import TypeAdapter
from zcu_tools.datafile import JsonObject, json_values_equal
from zcu_tools.resources.context.library import split_library_key
from zcu_tools.resources.document_names import LIBRARY_FILENAME, PARAMETERS_FILENAME
from zcu_tools.resources.entry import (
    ResultEntry,
)

from .backup import (
    backup_location,
    backup_records_path,
    validate_backup_report_path,
    validate_backup_sources,
)
from .documents import capture_document, recover_documents, validate_document_baselines
from .errors import MigrationInputError
from .evidence import validate_run_evidence
from .initialization import initialize_entry
from .models import (
    MigrationDeclarations,
    MigrationDestination,
    MigrationIdentity,
    MigrationManifest,
    MigrationMapping,
    MigrationReport,
    MigrationRequest,
    MigrationSource,
    ModuleRule,
)
from .paths import contained_path, validate_segment
from .points import recover_points, validate_points
from .preservation import preflight_preservation
from .recovery import validate_owned_state
from .state import (
    MigrationSession,
    read_manifest,
    report_json,
    validate_migration_fields,
    write_json,
)

_JSON = TypeAdapter(JsonObject)


def validate_mapping(mapping: MigrationMapping) -> None:
    """Require a revision, unique keys and declared historical identity bindings.

    Raise MigrationInputError for invalid declarations. No registration or I/O occurs."""
    if re.fullmatch(r"[0-9]+\.[0-9]+", mapping.mapping_version) is None:
        raise MigrationInputError("mapping_version: expected major.minor")
    for identity, native_tag in mapping.native_tags.items():
        if identity not in mapping.data_schemas or not native_tag:
            raise MigrationInputError(
                f"native_tags: undeclared pair or empty target for {identity!r}"
            )
    for identity in mapping.run_payload_projections:
        if identity not in mapping.data_schemas:
            raise MigrationInputError(
                f"run_payload_projections: undeclared historical pair {identity!r}"
            )
    seen: set[str] = set()
    for rule in mapping.rules:
        if not rule.old_key or rule.old_key in seen:
            raise MigrationInputError(f"Duplicate/empty mapping key {rule.old_key!r}")
        seen.add(rule.old_key)
        if rule.action not in ("value", "stderr", "module", "remove", "pending"):
            raise MigrationInputError(f"{rule.old_key}: invalid action")
        if rule.action in ("value", "stderr", "module") and not rule.target_path:
            raise MigrationInputError(f"{rule.old_key}: target_path is required")
        if rule.wrap_key is not None and (
            rule.action != "value" or not rule.wrap_key or "." in rule.wrap_key
        ):
            raise MigrationInputError(
                f"{rule.old_key}: invalid wrap_key for value rule"
            )
        if any(not key for key in rule.requires_keys):
            raise MigrationInputError(f"{rule.old_key}: empty evidence key")
    _validate_library_rules(mapping.module_rules)


def _validate_library_rules(rules: tuple[ModuleRule, ...]) -> None:
    names: set[tuple[str, str]] = set()
    target_kinds: dict[str, str] = {}
    for module in rules:
        identity = (module.kind, module.old_name)
        if not module.old_name or identity in names:
            raise MigrationInputError(f"{identity!r}: duplicate/empty library key")
        names.add(identity)
        try:
            split_library_key(module.target_path)
        except ValueError as exc:
            raise MigrationInputError(f"{identity!r}: {exc}") from exc
        if target_kinds.setdefault(module.target_path, module.kind) != module.kind:
            raise MigrationInputError(
                f"{identity!r}: {module.target_path} already names the other kind"
            )
        if module.kind == "waveform" and module.reference_path is not None:
            raise MigrationInputError(
                f"{identity!r}: waveform cannot supply a module slot"
            )


def _protect_source(root: Path, *paths: Path) -> None:
    for path in paths:
        if path.is_relative_to(root) or root.is_relative_to(path):
            raise MigrationInputError(
                f"{path}: write/deletion overlaps source tree {root}"
            )


def _locations(
    request: MigrationRequest,
) -> tuple[MigrationSource, MigrationDestination]:
    for field in ("source_chip", "source_qubit", "name"):
        validate_segment(getattr(request, field), field)
    if request.part not in ("parameters", "data", "all"):
        raise MigrationInputError(f"Unknown part {request.part!r}")
    result_root, database_root, results_root = (
        request.result_root.resolve(),
        request.database_root.resolve(),
        request.results_root.resolve(),
    )
    # Resolve aliases for the configured roots, but reject links selected as
    # part of this legacy source before contained_path erases their identity.
    for root in (result_root, database_root):
        chip = root / request.source_chip
        for path in (chip, chip / request.source_qubit):
            if path.is_symlink():
                raise MigrationInputError(f"{path}: source symlink is unsupported")
    source = MigrationSource(
        result_path=contained_path(
            result_root / request.source_chip / request.source_qubit, result_root
        ),
        database_path=contained_path(
            database_root / request.source_chip / request.source_qubit, database_root
        ),
    )
    destination = MigrationDestination(
        result_path=contained_path(results_root / request.name, results_root),
        database_path=contained_path(database_root / request.name, database_root),
    )
    _protect_source(source.result_path, source.database_path)
    for root in (source.result_path, source.database_path):
        _protect_source(root, destination.result_path, destination.database_path)
        if request.report_path is not None:
            _protect_source(root, request.report_path.resolve())
    for path in (source.result_path, source.database_path):
        if not request.resume and not path.is_dir():
            raise MigrationInputError(f"{path}: source directory does not exist")
    if destination.result_path.is_relative_to(
        destination.database_path
    ) or destination.database_path.is_relative_to(destination.result_path):
        raise MigrationInputError("Result and Database destinations overlap")
    return source, destination


def _identity(request: MigrationRequest, migration_id: UUID) -> MigrationIdentity:
    return MigrationIdentity(
        result_root=request.result_root.resolve(),
        database_root=request.database_root.resolve(),
        results_root=request.results_root.resolve(),
        source_chip=request.source_chip,
        source_qubit=request.source_qubit,
        name=request.name,
        migration_id=migration_id,
    )


def _resume_session(
    request: MigrationRequest,
    mapping: MigrationMapping,
    path: Path,
    source: MigrationSource,
    destination: MigrationDestination,
) -> tuple[MigrationManifest, ResultEntry]:
    if not path.is_file():
        raise MigrationInputError(f"{path}: resume requires this tool's manifest")
    manifest = read_manifest(path)
    if manifest.report.declarations != _declarations(request):
        raise MigrationInputError(f"{path}: operator declarations changed on resume")
    backup = manifest.backup
    if backup is None or backup.path != backup_location(request, source):
        raise MigrationInputError(
            f"{path}: verified backup identity changed or missing"
        )
    validate_backup_report_path(backup.path, manifest.report_path)
    _validate_report_location(manifest.report_path, source, destination)
    manifest = _recover_first_report(manifest)
    verification = MigrationSession(path, manifest, dry_run=True)
    validate_backup_sources(verification)
    manifest = verification.manifest
    expected = _identity(request, manifest.identity.migration_id)
    if (
        manifest.identity != expected
        or manifest.mapping_version != mapping.mapping_version
    ):
        raise MigrationInputError(
            f"{path}: immutable request or mapping_version changed"
        )
    if (
        manifest.report.source != source
        or manifest.report.destination != destination
        or manifest.report.migration_id != expected.migration_id
        or manifest.report.backup_path != backup.path
    ):
        raise MigrationInputError(f"{path}: report identity disagrees")
    if (
        request.report_path is not None
        and request.report_path.resolve() != manifest.report_path
    ):
        raise MigrationInputError(f"{path}: report_path is fixed on resume")
    if manifest.cleanup_phase == "pending":
        preflight_preservation(
            source, destination, manifest.report.declarations, manifest=manifest
        )
    validate_points(manifest)
    validation = MigrationSession(path, manifest, dry_run=True)
    validate_document_baselines(validation)
    manifest = validation.manifest
    entry = ResultEntry.open(
        request.name,
        result_root=expected.results_root,
        database_root=expected.database_root,
    )
    ignored = {
        point.temporary_label for point in manifest.points if not point.published
    }
    for label in entry.list_points():
        if label not in ignored:
            entry.parameters(label)
    union = request.part if manifest.report.part == request.part else "all"
    return replace(manifest, report=replace(manifest.report, part=union)), entry


def _validate_report_location(
    report_path: Path,
    source: MigrationSource,
    destination: MigrationDestination,
) -> None:
    for root in (source.result_path, source.database_path):
        _protect_source(root, report_path.resolve())
    if not report_path.is_absolute() or report_path.resolve() != report_path:
        raise MigrationInputError(
            f"{report_path}: report path must be resolved and absolute"
        )
    if any(
        report_path.is_relative_to(root)
        for root in (
            source.result_path,
            source.database_path,
            destination.result_path,
            destination.database_path,
        )
    ):
        raise MigrationInputError(
            f"{report_path}: report must be independent of entry/source files"
        )


def _new_session(
    request: MigrationRequest,
    mapping: MigrationMapping,
    source: MigrationSource,
    destination: MigrationDestination,
) -> tuple[MigrationManifest, ResultEntry | None]:
    backup_path = backup_location(request, source)
    report_date = datetime.now(timezone.utc).date()
    report_path = (
        request.report_path.resolve()
        if request.report_path is not None
        else backup_records_path(backup_path, source)
        / f"migration-report-{report_date}.json"
    )
    if request.report_path is not None:
        if any(
            report_path.is_relative_to(root)
            for root in (
                source.result_path,
                source.database_path,
                destination.result_path,
                destination.database_path,
            )
        ):
            raise MigrationInputError(
                f"{report_path}: --report must be an independent file"
            )
        if not report_path.parent.is_dir():
            raise MigrationInputError(f"{report_path}: report parent must exist")
    migration_id = uuid4()
    report = MigrationReport(
        source=source,
        destination=destination,
        migration_id=migration_id,
        part=request.part,
        backup_path=backup_path,
        declarations=_declarations(request),
    )
    manifest = MigrationManifest(
        identity=_identity(request, migration_id),
        mapping_version=mapping.mapping_version,
        report_path=report_path,
        report_date=report_date,
        source_hashes={},
        evidence=None,
        files=(),
        runs=(),
        parameters_complete=False,
        data_complete=False,
        report=report,
    )
    return initialize_entry(request, manifest)


def publish_report(session: MigrationSession) -> None:
    """Publish the session's accumulated JSON report at its immutable owned path.

    First publication is exclusive; later updates replace only the recorded report.
    Checkpoint first-publication ownership. After cleanup completes, also publish
    the dated entry records copy, recovering only an exact interrupted first copy.
    dry_run writes nothing. I/O/collisions propagate; the durable manifest can
    rebuild an interrupted report update."""
    if session.dry_run:
        return
    backup = session.manifest.backup
    if backup is None:
        raise MigrationInputError("manifest: verified backup is required")
    validate_backup_report_path(backup.path, session.manifest.report_path)
    write_json(
        session.manifest.report_path,
        report_json(session.manifest.report),
        replace_existing=session.manifest.report_published,
    )
    if not session.manifest.report_published:
        session.manifest = replace(session.manifest, report_published=True)
        session.checkpoint()
    if session.manifest.cleanup_phase == "complete":
        _publish_completion_report(session)


def _publish_completion_report(session: MigrationSession) -> None:
    manifest = session.manifest
    path = (
        manifest.report.destination.result_path
        / "records"
        / f"migration-report-{manifest.report_date}.json"
    )
    if path.is_symlink() or path.parent.is_symlink():
        raise MigrationInputError(f"{path}: completion report symlink conflict")
    owned = manifest.completion_report_published
    if not owned and path.exists():
        existing = _JSON.validate_json(path.read_text(encoding="utf-8"), strict=True)
        validate_migration_fields(existing, path=path)
        if not json_values_equal(existing, report_json(manifest.report)):
            raise MigrationInputError(f"{path}: unowned completion report collision")
        owned = True
    write_json(path, report_json(manifest.report), replace_existing=owned)
    if not manifest.completion_report_published:
        session.manifest = replace(manifest, completion_report_published=True)
        session.checkpoint()


def _recover_first_report(manifest: MigrationManifest) -> MigrationManifest:
    if not manifest.report_published and manifest.report_path.exists():
        existing = _JSON.validate_json(
            manifest.report_path.read_text(encoding="utf-8"), strict=True
        )
        validate_migration_fields(existing, path=manifest.report_path)
        if not json_values_equal(existing, report_json(manifest.report)):
            raise MigrationInputError(
                f"{manifest.report_path}: unowned report collision"
            )
        return replace(manifest, report_published=True)
    return manifest


def _declarations(request: MigrationRequest) -> MigrationDeclarations:
    if (
        request.assume_jpa_flux_unit is not None
        and request.assume_jpa_flux_unit not in ("A", "V")
    ):
        raise MigrationInputError(
            f"Unsupported JPA assumed unit: {request.assume_jpa_flux_unit!r}"
        )
    for unit in (request.assume_flux_unit, request.sample_source_unit):
        if unit is not None and unit not in ("A", "mA", "V", "mV"):
            raise MigrationInputError(f"Unsupported declared unit: {unit!r}")
    if request.sample_value_column is not None and not request.sample_value_column:
        raise MigrationInputError("sample_value_column must be nonempty")
    return MigrationDeclarations(
        assume_flux_unit=request.assume_flux_unit,
        assume_jpa_flux_unit=request.assume_jpa_flux_unit,
        sample_value_column=request.sample_value_column,
        sample_source_unit=request.sample_source_unit,
    )


def prepare_session(
    request: MigrationRequest, mapping: MigrationMapping
) -> tuple[MigrationSession, ResultEntry | None]:
    """Resolve and validate request paths, then create or resume this tool's entry.

    mapping supplies the exact revision required on resume. Return a session and
    entry handle, or None for a dry-run initial entry. Refuse collisions, overlapping
    trees, invalid current containers or conflicting manifest/hash/identity with
    MigrationInputError/FileExistsError. Checkpoint initial ownership before source
    operations. An external initialization record fixes values before backup or
    staging writes and permits direct reruns before the first manifest. Complete
    and verify the external backup before creating any entry. Matching backups
    are reused; missing items are filled without replacing differing content.
    Manifest resume verifies the backup independently of removed old sources.
    Bootstrap does not delete sources; I/O/schema failures propagate."""
    _declarations(request)
    automatic = request.results_root / request.name / "records/migration-state.json"
    if automatic.is_file():
        request = replace(request, resume=True)
    source, destination = _locations(request)
    path = destination.result_path / "records" / "migration-state.json"
    if request.resume and path.is_file():
        manifest, entry = _resume_session(request, mapping, path, source, destination)
    else:
        ownership_path = (
            backup_records_path(backup_location(request, source), source)
            / "migration-initialization.json"
        )
        if request.resume and not ownership_path.is_file():
            raise MigrationInputError(f"{path}: resume requires this tool's manifest")
        manifest, entry = _new_session(request, mapping, source, destination)
    session = MigrationSession(path, manifest, dry_run=request.dry_run)
    if not path.is_file() and entry is not None and not request.dry_run:
        capture_document(
            session,
            source.result_path,
            destination.result_path / PARAMETERS_FILENAME,
            "setup",
        )
        capture_document(
            session,
            source.result_path,
            destination.result_path / LIBRARY_FILENAME,
            "library",
        )
    validate_owned_state(session, entry=entry)
    if request.resume:
        validate_run_evidence(request, session)
    if session.manifest.cleanup_phase == "complete":
        return session, entry
    refresh_global = any(
        item.kind == "setup" and item.phase == "prepared"
        for item in (session.manifest.documents or {}).values()
    )
    recover_documents(session)
    recover_points(session)
    if refresh_global and entry is not None and not session.dry_run:
        entry.parameters().refresh()
    session.checkpoint()
    publish_report(session)
    return session, entry
