"""Offline legacy conversion inputs, evidence loading and durable state models.

This package uses ``zcu_tools.experiment.metadata`` types and validation, but
imports no concrete lab definitions. The CLI supplies mapping and registers lab
definitions. Normal runtime loaders do not fall back to legacy formats.
"""

from .converter import migrate_storage
from .errors import MigrationInputError
from .evidence import load_run_evidence
from .initialization import InitializationDocument, InitializationOwnership
from .models import (
    ExistingItem,
    FailureItem,
    FileMigrationItem,
    KeyMappingItem,
    KeyRule,
    LegacyCloneOrigin,
    LegacyParameterSnapshot,
    LegacyParameterSource,
    LegacyRunEvidence,
    LegacySnapshotEvidence,
    MappingAction,
    MigrationBackup,
    MigrationDeclarations,
    MigrationDestination,
    MigrationDifference,
    MigrationFileState,
    MigrationIdentity,
    MigrationManifest,
    MigrationMapping,
    MigrationPart,
    MigrationReport,
    MigrationRequest,
    MigrationRunEvidenceDocument,
    MigrationSource,
    ModuleFilePublication,
    ModuleRule,
    PendingItem,
    PreservedSampleField,
    RunAssignment,
)
from .state import report_json

__all__ = [
    "ExistingItem",
    "FailureItem",
    "FileMigrationItem",
    "InitializationDocument",
    "InitializationOwnership",
    "KeyMappingItem",
    "KeyRule",
    "LegacyCloneOrigin",
    "LegacyParameterSnapshot",
    "LegacyParameterSource",
    "LegacyRunEvidence",
    "LegacySnapshotEvidence",
    "MappingAction",
    "MigrationBackup",
    "MigrationDeclarations",
    "MigrationDestination",
    "MigrationDifference",
    "MigrationFileState",
    "MigrationIdentity",
    "MigrationInputError",
    "MigrationManifest",
    "MigrationMapping",
    "MigrationPart",
    "MigrationReport",
    "MigrationRequest",
    "MigrationRunEvidenceDocument",
    "MigrationSource",
    "ModuleFilePublication",
    "ModuleRule",
    "PendingItem",
    "PreservedSampleField",
    "RunAssignment",
    "load_run_evidence",
    "migrate_storage",
    "report_json",
]
