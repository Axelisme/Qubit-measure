from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Self, assert_type

import pytest
import zcu_tools.experiment as experiment
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Container,
    ContainerAttrs,
    DataArray,
    FormatError,
    load,
    load_v4,
    save,
    save_v4,
)
from zcu_tools.experiment.native_persistence import restore_run

from tests._native_support import native_metadata


class Cfg(ConfigBase):
    cycles: int = 3


@dataclass
class ManualResult(experiment.BaseResult):
    rate_mhz: float

    def save(self) -> dict[str, DataArray]:
        return {"Rate": DataArray(self.rate_mhz * 1e6, dims=(), unit="Hz")}

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **_custom_fields: object) -> Self:
        rate = data["Rate"]
        if rate.unit != "Hz" or rate.dims != () or rate.values.dtype.name != "float64":
            raise ValueError("/vars/Rate: expected a float64 scalar in Hz")
        return cls(float(rate.values.item()) / 1e6)


def _spec() -> experiment.RunSpec[ManualResult, Cfg]:
    class Core(experiment.Experiment[ManualResult, Cfg]):
        RUN_SPEC: ClassVar[experiment.RunSpec[ManualResult, Cfg]] = experiment.RunSpec(
            tag="test/named",
            result_type=ManualResult,
            cfg_type=Cfg,
            cfg_schema_version="5.0",
        )

    return Core.RUN_SPEC


def _record(
    spec: experiment.RunSpec[ManualResult, Cfg],
) -> experiment.RunRecord[Cfg, ManualResult]:
    metadata = native_metadata(spec.tag).model_dump(mode="json")
    metadata["author_note"] = "keep this"
    return experiment.RunRecord(Cfg(cycles=7), ManualResult(1.25), metadata)


def test_explicit_major_four_roundtrip_with_fully_custom_result(tmp_path: Path) -> None:
    spec = _spec()
    path = tmp_path / "arbitrary.h5"
    record = _record(spec)
    experiment.save_run(record, path, spec=spec)
    stored = load_v4(path)
    assert set(stored.vars) == {"Rate"}
    assert stored.vars["Rate"].values.item() == 1250000.0
    assert stored.docs["cfg"]["schema_version"] == "5.0"
    assert stored.docs["metadata"]["experiment"] == spec.tag
    with pytest.raises(FormatError, match="expected major 3"):
        load(path)
    restored, snapshot = experiment.load_run(path, spec=spec)
    assert_type(restored, experiment.RunRecord[Cfg, ManualResult])
    assert restored.cfg == Cfg(cycles=7)
    assert restored.result.rate_mhz == 1.25
    assert restored.metadata["author_note"] == "keep this"
    assert snapshot == native_metadata(spec.tag).snapshot
    with pytest.raises(ValueError, match="experiment.*does not match"):
        experiment.load_run(path, spec=replace(spec, tag="test/wrong"))
    with pytest.raises(FileExistsError):
        experiment.save_run(record, path, spec=spec)


def test_unavailable_historical_cfg_does_not_discard_result(tmp_path: Path) -> None:
    spec = _spec()
    path = tmp_path / "past.h5"
    experiment.save_run(_record(spec), path, spec=spec)
    with pytest.warns(experiment.CfgUnavailableWarning, match="schema major"):
        run, _ = experiment.load_run(path, spec=replace(spec, cfg_schema_version="6.0"))
    assert run.cfg is None
    assert run.result.rate_mhz == 1.25
    assert run.metadata["author_note"] == "keep this"
    stored = load_v4(path)
    with pytest.warns(experiment.CfgUnavailableWarning, match="cfg_type"):
        restored = restore_run(
            replace(
                stored,
                docs={
                    **stored.docs,
                    "cfg": {**stored.docs["cfg"], "cfg_type": "LegacyCfg"},
                },
            ),
            spec=spec,
        )
    assert restored.record.cfg is None
    assert restored.cfg_issue is not None
    with pytest.raises(ValueError, match="/docs/cfg"):
        restore_run(
            replace(stored, docs={"metadata": stored.docs["metadata"]}), spec=spec
        )


def test_native_run_format_is_selected_by_declaration(tmp_path: Path) -> None:
    path = tmp_path / "old.h5"
    save(path, Container({}, {}, {}, ContainerAttrs("3.0", "test", None, {})))
    with pytest.raises(FormatError, match="expected major 4"):
        experiment.load_run(path, spec=_spec())


def test_native_boundary_validates_manual_result_arrays_and_requires_cfg(
    tmp_path: Path,
) -> None:
    spec = _spec()
    path = tmp_path / "run.h5"
    record = _record(spec)
    experiment.save_run(record, path, spec=spec)
    stored = load_v4(path)
    save_v4(
        path,
        replace(stored, vars={"Rate": DataArray(1.25, dims=(), unit="MHz")}),
        replace=True,
    )
    with pytest.raises(ValueError, match="run.h5: /vars/Rate"):
        experiment.load_run(path, spec=spec)

    with pytest.raises(ValueError, match="cannot save without configuration"):
        experiment.save_run(
            replace(record, cfg=None), tmp_path / "no-cfg.h5", spec=spec
        )
