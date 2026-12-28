from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, ClassVar, Self, assert_type

import numpy as np
import pytest
import zcu_tools.experiment as experiment
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Container,
    ContainerAttrs,
    DataArray,
    FormatError,
    load,
    load_labber_data,
    load_v4,
    save,
    save_v4,
)
from zcu_tools.experiment.native_persistence import restore_run

from tests._native_support import native_metadata
from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingCore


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


@dataclass
class Scan(experiment.BaseResult):
    time: Annotated[NDArray[np.float64], experiment.DataMeta("Time", unit="us")]
    signal: Annotated[
        NDArray[np.float64], experiment.DataMeta("Signal", dims=("Time",), unit="V")
    ]
    noise: Annotated[NDArray[np.float64], experiment.DataMeta("Noise", dims=("Time",))]


def test_labber_selects_signal_with_named_storage_coordinates(tmp_path: Path) -> None:
    spec = experiment.RunSpec(
        tag="scan", result_type=Scan, cfg_type=Cfg, labber_variables=("Signal",)
    )
    result = Scan(np.array([1.5, 2.5]), np.array([1.0, 4.0]), np.zeros(2))
    source = experiment.RunRecord(Cfg(), result)
    path = tmp_path / "trace.hdf5"
    experiment.save_labber(source, path, spec=spec)
    trace = load_labber_data(str(path))
    assert (trace.data.name, trace.data.unit) == ("Signal", "V")
    assert [(axis.name, axis.unit) for axis in trace.axes] == [("Time", "s")]
    np.testing.assert_allclose(trace.axes[0].values, [1.5e-6, 2.5e-6])
    np.testing.assert_array_equal(trace.z, [1.0, 4.0])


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


def test_restore_checks_header_before_selecting_the_run_layout(tmp_path: Path) -> None:
    previous = SavingCore.AXES_SPEC
    spec = replace(NamedSavingCore.RUN_SPEC, tag=previous.tag, native_v3=previous)
    cfg = SavingCfg()
    record = experiment.RunRecord(
        cfg,
        SavingCore().run(cfg, context=None),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    path = tmp_path / "scan.h5"
    experiment.save_run(record, path, spec=spec)
    named = load_v4(path)
    with pytest.raises(ValueError, match="format_version"):
        restore_run(
            replace(named, attrs=replace(named.attrs, format_version="3.0")), spec=spec
        )

    experiment.save_run(record, path, spec=previous, replace=True)
    attached = load(path)
    view = replace(attached, attrs=replace(attached.attrs, format_version="4.0"))
    with pytest.raises(ValueError, match="format_version"):
        restore_run(view, spec=spec)
    with pytest.raises(ValueError, match="format_version"):
        restore_run(view, spec=previous)


def test_declared_major_three_reader_preserves_history_but_new_saves_use_four(
    tmp_path: Path,
) -> None:
    previous = SavingCore.AXES_SPEC
    cfg = SavingCfg(gain=2.0)
    record = experiment.RunRecord(
        cfg,
        SavingCore().run(cfg, context=None),
        native_metadata(previous.tag).model_dump(mode="json"),
    )
    path = tmp_path / "old.h5"
    experiment.save_run(record, path, spec=previous)
    spec = replace(NamedSavingCore.RUN_SPEC, tag=previous.tag, native_v3=previous)
    restored, _ = experiment.load_run(path, spec=spec)
    assert restored.cfg == cfg
    np.testing.assert_array_equal(restored.result.signal, record.result.signal)
    new_path = tmp_path / "new.h5"
    experiment.save_run(restored, new_path, spec=spec)
    assert load_v4(new_path).vars["signal"].dims == ("frequency",)
    with pytest.raises(ValueError, match="tag"):
        replace(spec, tag="other")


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
