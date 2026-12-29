"""Schedule loops: numbering, order, shared env and argument checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from zcu_tools.experiment.scope import Scope
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire,
)

from tests.experiment.v2.runtime._flow_fakes import (
    FakeScalarProgram,
    scalar_signal,
)


@dataclass
class FlowEnv:
    label: str
    scale: float


def test_scan_numbers_values_from_zero_at_every_level() -> None:
    seen: list[tuple[int, float, int, str]] = []

    with Schedule(scope=Scope("run")) as sched:
        for i, gain, step in sched.scan("gain", [10.0, 20.0]):
            assert (step.index, step.value) == (i, gain)
            # An unsized iterable is numbered like a sized one.
            for j, arm, _ in step.scan("arm", iter("xy")):
                seen.append((i, gain, j, arm))
        assert sched.env == {}

    assert seen == [
        (0, 10.0, 0, "x"),
        (0, 10.0, 1, "y"),
        (1, 20.0, 0, "x"),
        (1, 20.0, 1, "y"),
    ]


def test_repeat_restarts_the_nested_scan_without_adding_a_result_axis() -> None:
    order: list[tuple[int, int]] = []
    signals = SignalBuffer((3,), dtype=np.float64)

    with Schedule(scope=Scope("run")) as sched:
        for r, rep in sched.repeat("round", 2):
            for i, length, step in rep.scan("length", [10.0, 20.0, 30.0]):
                order.append((r, i))
                program = FakeScalarProgram(
                    "soccfg", value=r * 100.0 + length, modules=[], sweep=None
                )
                run_acquire(
                    step,
                    program,
                    "soc",
                    out=signals[i],
                    options=RunOptions(converter=scalar_signal),
                )

    assert order == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    np.testing.assert_array_equal(signals.array, [110.0, 120.0, 130.0])


def test_schedule_env_accepts_dataclass_context() -> None:
    env = FlowEnv(label="typed", scale=2.0)

    with Schedule(env=env, scope=Scope("run")) as sched:
        assert sched.env.label == "typed"
        for _, value, step in sched.scan("value", [3.0]):
            assert step.env is env
            assert step.env.scale * value == 6.0


def test_schedule_repeat_validates_times_and_interval() -> None:
    with Schedule(scope=Scope("run")) as sched:
        with pytest.raises(ValueError, match="times"):
            list(sched.repeat("round", -1))
        with pytest.raises(ValueError, match="interval"):
            list(sched.repeat("round", 1, interval=-0.1))
