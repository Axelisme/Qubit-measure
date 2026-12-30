"""Native 3 declarations restore the current Result types."""

from pathlib import Path

import numpy as np
import pytest
from zcu_tools.datafile import Axis, Variable

from migrations.container_v3 import load
from migrations.iq_native import ALLXY, T1
from migrations.native_specs import NATIVE_3_SPECS
from tests.migrations._native_v3 import write_v3_run

SIGNAL = np.arange(21) * (1 - 2j)


def _allxy(path: Path, indices: np.ndarray) -> Path:
    axis = Axis("Gate Pair Index", "", indices)
    return write_v3_run(path, ALLXY.tag, {"data": Variable(SIGNAL, (axis,), "a.u.")})


def test_each_experiment_tag_has_one_declaration() -> None:
    tags = [spec.tag for spec in NATIVE_3_SPECS]
    assert len(tags) == len(set(tags))


def test_restores_memory_units(tmp_path: Path) -> None:
    time = Axis("Time", "s", np.arange(21) * 1e-6)
    variables = {"data": Variable(SIGNAL, (time,), "a.u.")}
    source = write_v3_run(tmp_path / "data.h5", T1.tag, variables)

    result = T1.restore(load(source))

    np.testing.assert_allclose(result.times, np.arange(21), rtol=1e-15)
    np.testing.assert_array_equal(result.signals, SIGNAL)


@pytest.mark.parametrize(
    ("indices", "message"),
    [(np.arange(21.0)[::-1], "arange"), (np.arange(21) + 0.4, "must be integers")],
)
def test_rejects_an_index_axis_that_the_result_would_drop(
    tmp_path: Path, indices: np.ndarray, message: str
) -> None:
    source = _allxy(tmp_path / "data.h5", indices)
    with pytest.raises(ValueError, match=message):
        ALLXY.restore(load(source))


def test_accepts_an_index_axis_with_rounding_noise(tmp_path: Path) -> None:
    source = _allxy(tmp_path / "data.h5", np.arange(21) - 1e-10)
    np.testing.assert_array_equal(ALLXY.restore(load(source)).signals, SIGNAL)


def test_rejects_other_experiments_and_missing_variables(tmp_path: Path) -> None:
    source = _allxy(tmp_path / "data.h5", np.arange(21.0))
    with pytest.raises(ValueError, match=f"does not match '{T1.tag}'"):
        T1.restore(load(source))
    renamed = write_v3_run(tmp_path / "renamed.h5", ALLXY.tag, {})
    with pytest.raises(ValueError, match=r"missing variables \['data'\]"):
        ALLXY.restore(load(renamed))
