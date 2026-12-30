"""Native 3 runs restore the current Result types without changing the source."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import TypeAdapter
from zcu_tools.datafile import Axis, ContainerAttrs, JsonObject, Variable
from zcu_tools.datafile.container_models import Container
from zcu_tools.experiment import CfgUnavailableWarning
from zcu_tools.experiment.metadata import (
    CfgSnapshot,
    RunMetadata,
    RunSnapshot,
    SoftwareProvenance,
)

from migrations.container_v3 import save
from migrations.native import GroupedAxesSpec, load_run
from migrations.native_specs import NATIVE_3_SPECS
from zcu_lab.v2.singleshot.check.core import CheckResult
from zcu_lab.v2.twotone.reset.single_tone.freq.core import FreqResult

FREQ_TAG = "twotone/reset/single_tone/freq"
CHECK_TAG = "singleshot/check"


def _spec(tag: str) -> GroupedAxesSpec:
    (spec,) = [spec for spec in NATIVE_3_SPECS if spec.tag == tag]
    return spec


def _run(
    path: Path, experiment: str, axis: Axis, *, version: str = "3.0", name: str = "data"
) -> Path:
    """Save one complex trace whose cfg the current experiment cannot validate."""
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
        cfg_type=_spec(experiment).cfg_type.__name__,
        schema_version=_spec(experiment).cfg_schema_version,
        values={"removed_field": 1},
    )
    docs: dict[str, JsonObject] = {
        "metadata": metadata.model_dump(mode="json"),
        "cfg": TypeAdapter(CfgSnapshot).dump_python(cfg, mode="json"),
    }
    signal = Variable(np.array([1 + 2j, 3 - 4j]), (axis,), "a.u.")
    save(
        path,
        Container({name: signal}, docs, {}, ContainerAttrs(version, "tests", None, {})),
    )
    return path


def test_each_experiment_tag_has_one_declaration() -> None:
    tags = [spec.tag for spec in NATIVE_3_SPECS]
    assert len(tags) == len(set(tags))


def test_restores_memory_units_and_keeps_the_result_without_a_usable_cfg(
    tmp_path: Path,
) -> None:
    source = _run(
        tmp_path / "data.h5", FREQ_TAG, Axis("Frequency", "Hz", np.array([4e9, 5e9]))
    )
    original = source.read_bytes()

    with pytest.warns(CfgUnavailableWarning):
        record, snapshot = load_run(source, spec=_spec(FREQ_TAG))

    assert isinstance(record.result, FreqResult)
    np.testing.assert_array_equal(record.result.freqs, [4000.0, 5000.0])
    np.testing.assert_array_equal(record.result.signals, [1 + 2j, 3 - 4j])
    assert record.cfg is None
    assert snapshot.entry_name == "entry"
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("indices", "message"),
    [([1.0, 0.0], "arange"), ([0.4, 1.4], "must be integers")],
)
def test_rejects_an_index_axis_that_the_result_would_drop(
    tmp_path: Path, indices: list[float], message: str
) -> None:
    source = _run(
        tmp_path / "data.h5", CHECK_TAG, Axis("shot", "point", np.array(indices))
    )
    with pytest.raises(ValueError, match=message):
        load_run(source, spec=_spec(CHECK_TAG))


def test_accepts_an_index_axis_with_rounding_noise(tmp_path: Path) -> None:
    source = _run(
        tmp_path / "data.h5",
        CHECK_TAG,
        Axis("shot", "point", np.array([-1e-10, 1.0 - 1e-10])),
    )
    with pytest.warns(CfgUnavailableWarning):
        record, _ = load_run(source, spec=_spec(CHECK_TAG))
    assert isinstance(record.result, CheckResult)
    np.testing.assert_array_equal(record.result.signals, [1 + 2j, 3 - 4j])


def test_rejects_other_experiments_and_missing_variables(tmp_path: Path) -> None:
    frequency = Axis("Frequency", "Hz", np.array([4e9, 5e9]))
    source = _run(tmp_path / "data.h5", FREQ_TAG, frequency)
    with pytest.raises(ValueError, match="does not match 'singleshot/check'"):
        load_run(source, spec=_spec(CHECK_TAG))
    renamed = _run(tmp_path / "renamed.h5", FREQ_TAG, frequency, name="signal")
    with pytest.raises(ValueError, match=r"missing variables \['data'\]"):
        load_run(renamed, spec=_spec(FREQ_TAG))
