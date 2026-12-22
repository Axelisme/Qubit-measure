"""Observable settlement and read isolation of a shared experiment clock."""

import pytest
from zcu_tools.utils.clock import ExperimentClock


def test_interval_publishes_only_settled_time() -> None:
    wall = 0.0
    clock = ExperimentClock(monotonic=lambda: wall)
    with clock.interval(100.0):
        wall = 1.0
        with pytest.raises(RuntimeError):
            clock.now()
    assert clock.now() == 100.0

    with clock.interval(10.0):
        wall += 30.0
    assert clock.now() == 110.0


def test_advance_is_idle_only_and_cannot_withdraw() -> None:
    clock = ExperimentClock(monotonic=lambda: 10.0)
    clock.advance(5.0)
    with clock.interval(2.0):
        with pytest.raises(RuntimeError):
            clock.advance(1.0)
        with pytest.raises(RuntimeError), clock.interval(1.0):
            pytest.fail("overlapping interval")
    assert clock.now() == 17.0


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_durations_do_not_change_balance(invalid: float) -> None:
    clock = ExperimentClock(monotonic=lambda: 1.0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        clock.advance(invalid)
    with (
        pytest.raises(ValueError, match="finite and nonnegative"),
        clock.interval(invalid),
    ):
        pytest.fail("invalid duration")
    assert clock.now() == 1.0


def test_cancel_and_failure_preserve_balance_and_restore_access() -> None:
    wall = 0.0
    clock = ExperimentClock(monotonic=lambda: wall)
    clock.advance(90.0)
    with clock.interval(2.0) as interval:
        wall += 10.0
        interval.cancel()
    assert clock.now() == 100.0

    def fail() -> None:
        nonlocal wall
        wall += 4.0
        raise OSError("failed")

    with pytest.raises(OSError, match="failed"), clock.interval(20.0):
        fail()
    assert clock.now() == 104.0


def test_settlement_does_not_round_backwards() -> None:
    wall = 0.75
    clock = ExperimentClock(monotonic=lambda: wall)
    clock.advance(3.0 + 2**-51)
    before = clock.now()
    with clock.interval(0.0):
        wall += 2**-52
    assert clock.now() >= before
