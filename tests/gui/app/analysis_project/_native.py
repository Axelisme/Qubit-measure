"""Synthetic native containers for standalone analysis input contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from zcu_tools.datafile import (
    Axis,
    Container,
    ContainerAttrs,
    JsonObject,
    Variable,
    save,
)
from zcu_tools.experiment.metadata import RunMetadata, RunSnapshot, SoftwareProvenance


def native_spectrum_file(
    path: Path,
    snapshot: dict[str, JsonObject] | None,
    *,
    experiment: str = "synthetic",
    point: str | None = None,
    started_at: str | None = None,
    device_points: int = 2,
) -> Path:
    """Save a 2-D complex native sweep with the given run metadata and snapshot."""
    metadata = RunMetadata(
        run_id="20261027T120000Z-abc123",
        experiment=experiment,
        started_at=started_at,
        finished_at=None,
        completion="unknown",
        snapshot=RunSnapshot(entry_name="entry", point=point, roles={}),
        provenance=SoftwareProvenance(
            software_versions={},
            git_commit=None,
            git_dirty=None,
            qick_version=None,
            soc_fingerprint=None,
            hostname=None,
        ),
        device_snapshot=snapshot,
    )
    save(
        path,
        Container(
            vars={
                "signal": Variable(
                    1j * np.arange(1, 3 * device_points + 1).reshape(device_points, 3),
                    (
                        Axis("bias", "A", 0.001 * np.arange(1, device_points + 1)),
                        Axis("frequency", "MHz", np.array([4000.0, 5000.0, 6000.0])),
                    ),
                    "a.u.",
                )
            },
            docs={"metadata": metadata.model_dump(mode="json")},
            groups={},
            attrs=ContainerAttrs("3.0", "test", None, {}),
        ),
    )
    return path
