"""Native major 3 files with the documents that every saved run has."""

from collections.abc import Mapping
from pathlib import Path

from pydantic import TypeAdapter
from zcu_tools.datafile import ContainerAttrs, JsonObject, Variable
from zcu_tools.datafile.container_models import Container
from zcu_tools.experiment.metadata import (
    CfgSnapshot,
    RunMetadata,
    RunSnapshot,
    SoftwareProvenance,
)

from migrations.container_v3 import save


def write_v3_run(
    path: Path, experiment: str, variables: Mapping[str, Variable]
) -> Path:
    """Save variables under an experiment tag with a cfg that no version accepts."""
    metadata = RunMetadata(
        run_id="20261201T120000Z-abc123",
        experiment=experiment,
        started_at=None,
        finished_at=None,
        completion="unknown",
        snapshot=RunSnapshot(entry_name="entry", point=None, roles={}),
        provenance=SoftwareProvenance(
            software_versions={},
            git_commit=None,
            git_dirty=None,
            qick_version=None,
            soc_fingerprint=None,
            hostname=None,
        ),
        device_snapshot=None,
    )
    cfg = CfgSnapshot(
        cfg_type="RetiredCfg", schema_version="1.0", values={"removed_field": 1}
    )
    docs: dict[str, JsonObject] = {
        "metadata": metadata.model_dump(mode="json"),
        "cfg": TypeAdapter(CfgSnapshot).dump_python(cfg, mode="json"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    attrs = ContainerAttrs("3.0", "tests", "experiment-run", {})
    save(path, Container(variables, docs, {}, attrs))
    return path
