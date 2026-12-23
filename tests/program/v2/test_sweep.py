import numpy as np
import pytest
from pydantic import ValidationError
from zcu_tools.program.v2 import LogSweepCfg, RangeCfg
from zcu_tools.program.v2.sweep import SweepCfg


@pytest.mark.parametrize(
    ("start", "stop"), [(-0.423, -0.15), (-0.15, -0.423), (0.0, 0.0)]
)
def test_range_preserves_finite_endpoints(start: float, stop: float) -> None:
    cfg = RangeCfg(start=start, stop=stop)
    assert (cfg.start, cfg.stop) == (start, stop)


@pytest.mark.parametrize("field", ["start", "stop"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_range_rejects_nonfinite_endpoints(field: str, value: float) -> None:
    endpoints = {"start": 0.0, "stop": 0.0}
    endpoints[field] = value
    with pytest.raises(ValidationError, match="finite") as error:
        RangeCfg(**endpoints)
    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_sweep_rejects_infinite_singleton(value: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        SweepCfg(start=value, stop=value, step=0.0, expts=1)


@pytest.mark.parametrize("field", ["start", "stop", "step"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_sweep_rejects_nonfinite_coordinates(field: str, value: float) -> None:
    coordinates = {"start": 0.0, "stop": 0.0, "step": 0.0}
    coordinates[field] = value
    with pytest.raises(ValidationError, match="finite") as error:
        SweepCfg(**coordinates, expts=1)
    assert error.value.errors()[0]["loc"] == (field,)


def test_sweep_consistency_expts_zero():
    with pytest.raises(ValueError, match="expts must be greater than 0"):
        SweepCfg(start=1.0, stop=2.0, expts=0, step=0.1)


def test_sweep_consistency_expts_one_mismatch():
    with pytest.raises(
        ValueError, match="for expts == 1, start and stop must be the same value"
    ):
        SweepCfg(start=1.0, stop=2.0, expts=1, step=0.0)


def test_sweep_consistency_expts_one_step_nonzero():
    with pytest.raises(ValueError, match="for expts == 1, step must be 0"):
        SweepCfg(start=1.0, stop=1.0, expts=1, step=0.1)


def test_sweep_consistency_step_zero():
    with pytest.raises(ValueError, match="step must not be zero when expts > 1"):
        SweepCfg(start=1.0, stop=2.0, expts=5, step=0.0)


def test_sweep_consistency_stop_mismatch():
    with pytest.raises(ValueError, match="invalid sweep setting: stop must satisfy"):
        SweepCfg(start=1.0, stop=6.0, expts=5, step=1.0)  # Expected 5.0


def test_sweep_consistency_valid():
    cfg = SweepCfg(start=1.0, stop=5.0, expts=5, step=1.0)
    assert cfg.start == 1.0
    assert cfg.stop == 5.0
    assert cfg.expts == 5
    assert cfg.step == 1.0

    cfg_one = SweepCfg(start=2.5, stop=2.5, expts=1, step=0.0)
    assert cfg_one.start == 2.5
    assert cfg_one.stop == 2.5
    assert cfg_one.expts == 1
    assert cfg_one.step == 0.0


@pytest.mark.parametrize(
    ("start", "stop", "expected"),
    [
        (0.5, 8.0, [0.5, 1.0, 2.0, 4.0, 8.0]),
        (8.0, 0.5, [8.0, 4.0, 2.0, 1.0, 0.5]),
        (-0.01, -0.16, [-0.01, -0.02, -0.04, -0.08, -0.16]),
    ],
)
def test_log_sweep_spaces_points_at_equal_ratios(
    start: float, stop: float, expected: list[float]
) -> None:
    values = LogSweepCfg(start=start, stop=stop, expts=5).values()
    np.testing.assert_allclose(values, expected)
    assert (values[0], values[-1]) == (start, stop)


def test_log_sweep_accepts_one_point() -> None:
    assert LogSweepCfg(start=0.7, stop=0.7, expts=1).values().tolist() == [0.7]


@pytest.mark.parametrize(
    ("start", "stop", "expts", "message"),
    [
        (0.0, 1.0, 5, "nonzero and have the same sign"),
        (1.0, 0.0, 5, "nonzero and have the same sign"),
        (-0.1, 0.1, 5, "nonzero and have the same sign"),
        (0.1, 0.2, 1, "one point needs equal start and stop"),
        (0.1, 0.2, 0, "greater than or equal to 1"),
        (float("inf"), 1.0, 5, "finite"),
        (1.0, float("nan"), 5, "finite"),
    ],
)
def test_log_sweep_rejects_points_it_cannot_space(
    start: float, stop: float, expts: int, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        LogSweepCfg(start=start, stop=stop, expts=expts)
