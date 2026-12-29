from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import config
    from .acquisition import (
        AcquisitionEvidence,
        capture_software_provenance,
        new_run_id,
    )
    from .artifacts import (
        AnalysisDocument,
        AnalysisItem,
        ArtifactItem,
        ArtifactRef,
        DataItem,
        DataPreparationFailure,
        FigureItem,
        OutputResult,
        SaveArtifact,
        SaveReport,
        encode_analysis_document,
        save_artifacts,
    )
    from .base import Experiment
    from .data_meta import DataMeta, Dim
    from .metadata import (
        CfgSnapshot,
        MetadataFieldError,
        RunMetadata,
        RunSnapshot,
        SoftwareProvenance,
        validate_cfg_snapshot,
        validate_run_id,
    )
    from .native_persistence import (
        CfgUnavailableWarning,
        PreparedRunData,
        RestoredRun,
        load_run,
        load_run_with_metadata,
        prepare_run_data,
        restore_run,
        save_labber,
        save_run,
    )
    from .records import AnalysisRecord, RunRecord
    from .result_data import BaseResult
    from .run_spec import RunSpec
    from .scope import Scope, ScriptCancelled
    from .stats_data import decode_product_sums, encode_product_sums

__all__ = [
    "Scope",
    "ScriptCancelled",
    "validate_run_id",
    "validate_cfg_snapshot",
    "SoftwareProvenance",
    "RunMetadata",
    "MetadataFieldError",
    "CfgSnapshot",
    "AnalysisDocument",
    "encode_analysis_document",
    "config",
    "AcquisitionEvidence",
    "capture_software_provenance",
    "new_run_id",
    "RunRecord",
    "RunSpec",
    "RunSnapshot",
    "save_labber",
    "save_run",
    "load_run",
    "PreparedRunData",
    "RestoredRun",
    "CfgUnavailableWarning",
    "restore_run",
    "prepare_run_data",
    "load_run_with_metadata",
    "AnalysisRecord",
    "ArtifactRef",
    "ArtifactItem",
    "DataItem",
    "FigureItem",
    "AnalysisItem",
    "DataPreparationFailure",
    "SaveArtifact",
    "OutputResult",
    "SaveReport",
    "save_artifacts",
    "Experiment",
    "BaseResult",
    "DataMeta",
    "Dim",
    "encode_product_sums",
    "decode_product_sums",
]

_EXPORT_MODULES = {
    "Scope": ".scope",
    "ScriptCancelled": ".scope",
    "validate_run_id": ".metadata",
    "validate_cfg_snapshot": ".metadata",
    "SoftwareProvenance": ".metadata",
    "RunMetadata": ".metadata",
    "MetadataFieldError": ".metadata",
    "CfgSnapshot": ".metadata",
    "AnalysisDocument": ".artifacts",
    "encode_analysis_document": ".artifacts",
    "config": ".config",
    "AcquisitionEvidence": ".acquisition",
    "capture_software_provenance": ".acquisition",
    "new_run_id": ".acquisition",
    "RunRecord": ".records",
    "RunSpec": ".run_spec",
    "RunSnapshot": ".metadata",
    "save_labber": ".native_persistence",
    "save_run": ".native_persistence",
    "load_run": ".native_persistence",
    "PreparedRunData": ".native_persistence",
    "RestoredRun": ".native_persistence",
    "CfgUnavailableWarning": ".native_persistence",
    "restore_run": ".native_persistence",
    "prepare_run_data": ".native_persistence",
    "load_run_with_metadata": ".native_persistence",
    "AnalysisRecord": ".records",
    "ArtifactRef": ".artifacts",
    "ArtifactItem": ".artifacts",
    "DataItem": ".artifacts",
    "FigureItem": ".artifacts",
    "AnalysisItem": ".artifacts",
    "DataPreparationFailure": ".artifacts",
    "SaveArtifact": ".artifacts",
    "OutputResult": ".artifacts",
    "SaveReport": ".artifacts",
    "save_artifacts": ".artifacts",
    "Experiment": ".base",
    "BaseResult": ".result_data",
    "DataMeta": ".data_meta",
    "Dim": ".data_meta",
    "encode_product_sums": ".stats_data",
    "decode_product_sums": ".stats_data",
}


def __getattr__(name: str) -> object:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = module if name == "config" else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
