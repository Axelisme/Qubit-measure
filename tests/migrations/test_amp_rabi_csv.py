import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.datafile import Axis, ContainerAttrs, Variable
from zcu_tools.datafile.container_models import Container

from migrations import amp_rabi_csv
from migrations.container_v3 import save


@pytest.fixture
def mean_run() -> Container:
    return Container(
        vars={
            "data": Variable(
                np.array([1.25 - 2.5j, -3.5 + 0.125j, 0.5 + 4j]),
                (Axis("Gain", "", np.array([0.5, -0.25, 0.125])),),
                "a.u.",
            ),
        },
        docs={"metadata": {"experiment": "twotone/ge/rabi_gain"}},
        groups={},
        attrs=ContainerAttrs("3.0", "synthetic historical import", None, {}),
    )


@pytest.mark.parametrize("historical_cfg", [False, True])
def test_exports_mean_iq_in_scan_order_without_current_cfg(
    tmp_path: Path, mean_run: Container, historical_cfg: bool
) -> None:
    source = tmp_path / "data.h5"
    destination = tmp_path / "mean.csv"
    if historical_cfg:
        mean_run = replace(
            mean_run,
            docs={
                **mean_run.docs,
                "cfg": {
                    "cfg_type": "LegacyLabberCfg",
                    "schema_version": "1.0",
                    "values": {},
                },
            },
        )
    save(source, mean_run)
    original = source.read_bytes()

    assert amp_rabi_csv.main([str(source), str(destination)]) == 0

    with destination.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["gain", "mean_i", "mean_q"]
        assert [list(map(float, row)) for row in rows] == [
            [0.5, 1.25, -2.5],
            [-0.25, -3.5, 0.125],
            [0.125, 0.5, 4.0],
        ]
    assert source.read_bytes() == original


@pytest.mark.parametrize("experiment", [None, "TimeDomain/amp_rabi"])
def test_rejects_missing_or_different_experiment_tag(
    tmp_path: Path,
    mean_run: Container,
    experiment: str | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "data.h5"
    destination = tmp_path / "mean.csv"
    docs = {} if experiment is None else {"metadata": {"experiment": experiment}}
    save(source, replace(mean_run, docs=docs))
    original = source.read_bytes()

    assert amp_rabi_csv.main([str(source), str(destination)]) == 2

    assert "experiment" in capsys.readouterr().err
    assert not destination.exists()
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "layout", ["missing_data", "with_moments", "real_only", "wrong_axis"]
)
def test_rejects_layouts_outside_the_mean_only_contract(
    tmp_path: Path, mean_run: Container, layout: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "data.h5"
    destination = tmp_path / "mean.csv"
    data = mean_run.vars["data"]
    (gain,) = data.axes
    variants = {
        "missing_data": {"signals": data},
        "with_moments": {
            "data": data,
            "iq_moments": Variable(
                np.zeros((3, 6)), (gain, Axis("Moment", "", np.arange(6))), ""
            ),
        },
        "real_only": {"data": replace(data, values=np.array([1.25, -3.5, 0.5]))},
        "wrong_axis": {
            "data": replace(data, axes=(Axis("Length", "us", gain.values),))
        },
    }
    save(source, replace(mean_run, vars=variants[layout]))

    assert amp_rabi_csv.main([str(source), str(destination)]) == 2

    assert "/vars" in capsys.readouterr().err
    assert not destination.exists()


@pytest.mark.parametrize("same_path", [False, True])
def test_never_overwrites_existing_destination(
    tmp_path: Path, mean_run: Container, same_path: bool
) -> None:
    source = tmp_path / "data.h5"
    save(source, mean_run)
    if same_path:
        destination = source
    else:
        destination = tmp_path / "mean.csv"
        destination.write_bytes(b"existing file\n")
    original = destination.read_bytes()

    assert amp_rabi_csv.main([str(source), str(destination)]) == 2

    assert destination.read_bytes() == original
