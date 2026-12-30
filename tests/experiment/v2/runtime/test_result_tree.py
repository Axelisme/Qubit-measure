from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from zcu_tools.experiment.v2.runtime.result_tree import ResultTree, ResultUpdateEvent
from zcu_tools.experiment.v2.utils.helper import Result


@dataclass(frozen=True)
class TreeEnv:
    label: str
    flux_values: np.ndarray


def _row() -> dict[str, Result]:
    return {
        "freq": {
            "raw": np.full((2,), np.nan, dtype=np.float64),
            "fit": np.array(np.nan, dtype=np.float64),
        },
        "t1": {
            "value": np.array(np.nan, dtype=np.float64),
        },
    }


def _tree(env: TreeEnv | None = None) -> ResultTree[TreeEnv]:
    data = [_row(), _row()]
    return ResultTree[TreeEnv](data, outer_values=np.array([0.25, 0.5]), env=env)


def test_result_tree_node_set_updates_nested_data() -> None:
    tree = _tree()

    tree.at(0).child("freq").child("fit").set(np.array(7.0), flush=True)

    freq_row = tree.data[0]["freq"]
    assert isinstance(freq_row, dict)
    assert isinstance(freq_row["fit"], np.ndarray)
    np.testing.assert_allclose(freq_row["fit"], np.array(7.0))
    result = tree.measurement_result("freq")
    assert isinstance(result, dict)
    assert isinstance(result["fit"], np.ndarray)
    np.testing.assert_allclose(result["fit"], np.array([7.0, np.nan]))


def test_result_node_set_uses_tree_env_for_subscription_event() -> None:
    env = TreeEnv(label="direct", flux_values=np.array([0.25, 0.5]))
    data = [_row(), _row()]
    tree = ResultTree[TreeEnv](data, outer_values=env.flux_values, env=env)
    events: list[ResultUpdateEvent[TreeEnv, Any]] = []
    tree.measurement_node("freq").subscribe(events.append)

    tree.at(0).child("freq").child("fit").set(np.array(8.0), flush=True)

    assert len(events) == 1
    event = events[0]
    assert event.env is env
    assert event.outer_index == 0
    assert event.outer_value == 0.25
    assert event.flush is True
    np.testing.assert_allclose(event.result["fit"], np.array([8.0, np.nan]))


def test_result_node_set_with_subscriber_requires_env() -> None:
    tree = _tree()
    tree.measurement_node("freq").subscribe(lambda event: None)

    with pytest.raises(RuntimeError, match="without env"):
        tree.at(0).child("freq").child("fit").set(np.array(8.0), flush=True)

    freq_row = tree.data[0]["freq"]
    assert isinstance(freq_row, dict)
    assert isinstance(freq_row["fit"], np.ndarray)
    np.testing.assert_allclose(freq_row["fit"], np.array(np.nan))


def test_result_tree_root_trigger_broadcasts_subscribed_measurements() -> None:
    env = TreeEnv(label="root", flux_values=np.array([0.25, 0.5]))
    data = [_row(), _row()]
    tree = ResultTree[TreeEnv](data, outer_values=env.flux_values, env=env)
    events: list[ResultUpdateEvent[TreeEnv, Any]] = []
    tree.measurement_node("freq").subscribe(events.append)
    tree.measurement_node("t1").subscribe(events.append)

    tree.trigger_update(flush=True)

    assert [event.measurement_name for event in events] == ["freq", "t1"]
    assert [event.outer_index for event in events] == [None, None]
    assert [event.env for event in events] == [env, env]
    assert [event.flush for event in events] == [True, True]


def test_result_tree_node_set_emits_only_the_written_measurement() -> None:
    env = TreeEnv(label="run", flux_values=np.array([0.25, 0.5]))
    tree = _tree(env)
    events: list[ResultUpdateEvent[TreeEnv, Any]] = []
    tree.measurement_node("freq").subscribe(events.append)
    tree.measurement_node("t1").subscribe(events.append)

    tree.at(1).child("freq").set(
        {"raw": np.array([3.0, 4.0]), "fit": np.array(12.0)}, flush=True
    )

    assert len(events) == 1
    event = events[0]
    assert event.measurement_name == "freq"
    assert event.outer_index == 1
    assert event.outer_value == 0.5
    assert event.env is env
    assert event.flush is True
    np.testing.assert_allclose(event.result["fit"], np.array([np.nan, 12.0]))
    np.testing.assert_allclose(event.result["raw"][1], np.array([3.0, 4.0]))


def test_result_node_buffer_writes_leaf_and_notifies_each_write() -> None:
    tree = _tree(TreeEnv(label="run", flux_values=np.array([0.25, 0.5])))
    events: list[ResultUpdateEvent[TreeEnv, Any]] = []
    tree.measurement_node("freq").subscribe(events.append)

    buffer = tree.at(0).child("freq").child("raw").buffer((2,), dtype=np.float64)
    buffer[...] = np.array([1.0, 2.0])
    tree.trigger_update(flush=True)

    freq_row = tree.data[0]["freq"]
    assert isinstance(freq_row, dict)
    assert isinstance(freq_row["raw"], np.ndarray)
    np.testing.assert_allclose(freq_row["raw"], np.array([1.0, 2.0]))
    assert [(event.flush, event.outer_index) for event in events] == [
        (False, 0),
        (True, None),
    ]


@pytest.mark.parametrize(
    ("field", "message"), [("raw", "shape"), ("metadata", "NDArray")]
)
def test_result_node_buffer_validates_its_target(field: str, message: str) -> None:
    tree = ResultTree([{"freq": {"raw": np.full((2,), np.nan), "metadata": {}}}])

    with pytest.raises(ValueError, match=message):
        tree.at(0).child("freq").child(field).buffer((1,), dtype=np.float64)


def test_result_tree_invalidates_only_updated_measurement_cache() -> None:
    tree = _tree()
    freq_before = tree.measurement_result("freq")
    t1_before = tree.measurement_result("t1")

    tree.at(0).child("freq").child("fit").set(np.array(9.0), flush=True)

    assert tree.measurement_result("freq") is not freq_before
    assert tree.measurement_result("t1") is t1_before
    freq_result = tree.measurement_result("freq")
    assert isinstance(freq_result, dict)
    assert isinstance(freq_result["fit"], np.ndarray)
    np.testing.assert_allclose(freq_result["fit"][0], 9.0)
