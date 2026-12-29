"""SignalBuffer writes: exact shapes, one notification each, throttled delivery."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.experiment.v2.runtime import SignalBuffer
from zcu_tools.utils import func_tools


def _recorded(
    shape: int | tuple[int, ...],
) -> tuple[SignalBuffer, list[NDArray[np.float64]]]:
    frames: list[NDArray[np.float64]] = []
    buffer = SignalBuffer(
        shape,
        dtype=np.float64,
        on_update=lambda data: frames.append(data.copy()),
        update_interval=None,
    )
    return buffer, frames


def test_trigger_update_flush_draws_despite_the_throttle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[np.ndarray[Any, Any]] = []
    times = iter([10.0, 12.0, 12.1, 13.0, 14.0])
    monkeypatch.setattr(func_tools.time, "time", lambda: next(times))
    buffer = SignalBuffer(
        (1,),
        dtype=np.float64,
        on_update=lambda data: updates.append(data.copy()),
        update_interval=0.5,
    )

    buffer.trigger_update()
    buffer.trigger_update()
    buffer.trigger_update(flush=True)

    assert len(updates) == 2


def test_writes_publish_the_whole_buffer_once_per_write() -> None:
    buffer, frames = _recorded((2, 3))
    buffer[:, 1:] = np.array([[2.0, 3.0], [5.0, 6.0]])
    buffer[-1, 0] = 4.0
    buffer[...] = np.ones((2, 3))
    buffer.trigger_update()
    np.testing.assert_equal(
        frames,
        [
            [[np.nan, 2, 3], [np.nan, 5, 6]],
            [[np.nan, 2, 3], [4, 5, 6]],
            np.ones((2, 3)),
            np.ones((2, 3)),
        ],
    )


def test_addition_preserves_nan_and_publishes_only_after_writeback() -> None:
    buffer, frames = _recorded((2, 2))
    buffer[0] = np.array([1.0, 2.0])
    buffer[:, 1] += np.array([3.0, 4.0])
    buffer[0, 0] += 6.0
    with pytest.raises(ValueError, match="shape"):
        buffer[0] += np.ones(1)
    np.testing.assert_equal(
        frames,
        [
            [[1, 2], [np.nan, np.nan]],
            [[1, 5], [np.nan, np.nan]],
            [[7, 5], [np.nan, np.nan]],
        ],
    )
    np.testing.assert_equal(buffer.array, frames[-1])


@pytest.mark.parametrize("whole", [False, True], ids=["selection", "whole"])
@pytest.mark.parametrize(
    "value",
    [np.array(7.0), np.array([7.0]), np.array([[7.0, 8.0]]), np.ones(3)],
    ids=["scalar", "length-one", "extra-axis", "wrong-length"],
)
def test_writes_reject_shape_mismatch_without_update(
    whole: bool, value: np.ndarray
) -> None:
    buffer, frames = _recorded(2 if whole else (2, 2))

    with pytest.raises(ValueError, match="shape") as error:
        buffer[... if whole else 0] = value

    assert f"target shape={(2,)}" in str(error.value)
    assert f"value shape={value.shape}" in str(error.value)
    assert np.isnan(buffer.array).all()
    assert frames == []
