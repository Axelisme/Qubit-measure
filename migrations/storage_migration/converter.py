"""Offline entry conversion through explicit mappings and owned recovery."""

from collections.abc import Callable
from pathlib import Path

from zcu_tools.experiment.metadata import CfgSnapshot

from .backup import finish_cleanup
from .bootstrap import prepare_session, publish_report, validate_mapping
from .evidence import select_run_evidence, validate_run_evidence
from .models import (
    MigrationMapping,
    MigrationReport,
    MigrationRequest,
)
from .parameters import convert_parameters
from .preservation import report_unrecognized_files
from .runs import convert_data


def migrate_storage(
    request: MigrationRequest,
    *,
    mapping: MigrationMapping,
    validate_cfg: Callable[[str, CfgSnapshot], None],
    validate_native: Callable[[Path, str, str], None],
) -> MigrationReport:
    """Back up and convert an explicit legacy entry, then safely remove old sources.

    request names roots, safe source segments, destination, selected parts and
    optional acquisition evidence. mapping supplies complete registered seeds,
    explicit key rules, disk schemas, native-tag renames and optional payload
    projections. Register kinds in entry's shared registry before calling. Values/stderr keep working units; expressions are not evaluated.
    Root/point module_cfg uses typed Spec owners and explicit module/waveform
    rules. Root libraries belong to global. Unsupported Specs/references remain
    located pending; no child references or asset values are inferred/evaluated.
    Component flux groups use located explicit evidence before the declared
    assumption. Point unit overrides clear unreplaced inherited group values and
    metadata in one context edit. Owner-incompatible groups stay pending without
    conversion. CSV samples use independent declarations and the sample_csv owner,
    then publish prepared JSONL through the manifest; partial CSVs also retain
    exact originals at entry/samples.csv. Unsupported result/Database files keep
    entry-relative paths; exps attachments keep point-relative paths. Every Labber
    original uses Database/<entry>/Labber/<source-relative-path>, including pending
    conversions. Raw copies are preservation, never native conversion.
    validate_cfg receives the known historical source tag and CfgSnapshot.
    It must check cfg_type, schema_version and values with the concrete cfg owner,
    return None without mutation, and raise ValueError for unconvertible cfg.
    Such cfg stays located pending before run assignment/native planning; other
    failures propagate. Parameters-only skips it; dry_run may invoke this pure check.
    validate_native receives the published native path, historical source tag and cfg_type;
    it must load against its declared experiment spec without modifying the file.
    It runs synchronously before the corresponding Labber source can be deleted.
    Native readers must accept unknown lifecycle metadata, not require a complete
    analysis result. Missing start writes native 2.1 None/unknown/None, preserving
    original evidence in the manifest. Historical parameter source IDs are
    preserved without looking them up in the destination ledger (ADR-0091).
    Trusted run_id/time evidence is retained;
    absent run_id uses new_run_id and is reported as 遷移賦值, never historical time.

    First execution verifies a complete external SHA256 backup before entry writes.
    Backup location comes from request.repo_root/backup_parent. Shared old/new
    result roots are allowed for independent entries; source overlaps and existing
    destinations without tool ownership are refused. Raw-copy routes are preflighted before backup and
    entry writes, rejecting reserved native paths and overlapping/occupied targets
    with source/destination diagnostics. Once both parts and all publications complete with
    no deferred point files, verify backup/current sources again, remove only
    the two old source trees, and locate permanent pending in the backup.
    Cleanup interruption resumes without rerunning conversions.

    First execution fixes identity, declarations, source baseline, creation time
    and report date/path in external initialization ownership before backup/entry
    writes. Matching backups are reused unchanged, missing backup items filled,
    differing content rejected with typed located differences. Initial entries
    are created under recorded sibling temporary names then renamed to final
    paths. An interruption before the first manifest automatically recovers from
    that ownership, preserving fixed values; arbitrary entries are never adopted.
    Initial YAML comparisons use owner types and retain unknown raw fields.
    resume accepts this tool's matching manifest or initialization ownership,
    immutable entry identity,
    exact mapping revision and owned file hashes. It reuses run assignments and
    completes planned/prepared/published moves without deleting unverified sources.
    Both implicit reruns and explicit resume compare all fixed documents with
    public owner types, retaining unknown raw fields; binary/JSONL publications
    use verified hashes. Equal content is skipped without rewrites. Legal edits
    also produce located typed differences, never restoration. Document writes
    prepare owner artifacts and fixed expected/previous values before replacing
    the destination. Points prepare under a manifest-owned temporary label before
    rename and are reopened with the final binding. Creation times and run IDs
    do not regenerate after preparation. Missing document baseline evidence in
    an old manifest is a typed conflict, not permission to adopt current files.
    Completed cleanup permits absent sources; matching replayed sources are
    verified against backup and retained, never deleted for a second time.
    dry_run reads/validates sources and returns a report without any writes, moves
    or native validation callback. Missing cfg identity or other required evidence,
    or an undeclared (tag, cfg_type) schema is pending; never fall back to a
    tag-only declaration. Missing historical time/ID alone does not block native.

    Return the cumulative report of attempted parts. Normal runs persist manifest
    checkpoints and the fixed report location. Input/manifest/hash conflicts raise
    MigrationInputError, destination collisions raise FileExistsError, schema and
    I/O failures propagate. Publication and callback failures retain retry state.
    No hardware, concurrent-writer or power-loss transaction guarantee is provided.
    """
    validate_mapping(mapping)
    session, entry = prepare_session(request, mapping)
    if session.manifest.cleanup_phase == "complete":
        return session.manifest.report
    if session.manifest.cleanup_phase != "pending":
        validate_run_evidence(request, session)
        finish_cleanup(session)
        publish_report(session)
        return session.manifest.report
    evidence = select_run_evidence(request, session)
    try:
        if request.part in ("parameters", "all"):
            convert_parameters(session, entry, mapping)
        if request.part in ("data", "all"):
            convert_data(session, mapping, evidence, validate_cfg, validate_native)
        report_unrecognized_files(session)
        finish_cleanup(session)
        report = session.manifest.report
        if not request.dry_run:
            publish_report(session)
        return report
    except Exception:
        if not request.dry_run:
            publish_report(session)
        raise
