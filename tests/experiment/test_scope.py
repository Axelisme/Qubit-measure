"""Explicit scope lifetime, naming and cancellation through public contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools import experiment
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer, run_acquire

if TYPE_CHECKING:
    from zcu_tools.experiment import Scope
    from zcu_tools.experiment.scope import RootKind


def test_stop_reason_follows_scope_cancellation_and_late_children() -> None:
    root = experiment.Scope("run")
    assert root.stop.reason is None
    with root.branch("schedule") as schedule:
        with schedule.branch("acquire") as acquire:
            receipt = root.cancel("schedule", reason="operator requested stop")
            assert receipt.accepted
            assert schedule.stop.is_set()
            assert acquire.stop.reason == "operator requested stop"
        with schedule.branch("acquire") as later:
            assert later.stop.is_set()
            assert later.stop.reason == "operator requested stop"
        assert schedule.stop.reason == "operator requested stop"
    assert not root.stop.is_set()
    assert root.stop.reason is None

    root.stop.set(reason="caller shutdown")
    assert root.stop.reason == "caller shutdown"
    root.stop.clear_stop()
    assert not root.stop.is_set()
    assert root.stop.reason == "caller shutdown"


def make_root() -> Scope:
    assert hasattr(experiment, "Scope"), (
        "experiment must expose the explicit Scope contract"
    )
    from zcu_tools.experiment import Scope

    return Scope(kind="run")


@pytest.mark.parametrize("name", ["", "bad/name", "bad#name", "bad:name"])
def test_root_and_branch_names_reject_unparseable_paths(name: str) -> None:
    root = make_root()
    from zcu_tools.experiment import Scope

    with pytest.raises(ValueError, match="name"):
        Scope("workflow", name=name)
    with pytest.raises(ValueError, match="name"):
        root.branch("operation", name=name)
    with pytest.raises(ValueError, match="name"):
        root.branch("schedule", name=name)


def test_named_script_root_has_no_birth_sequence() -> None:
    make_root()
    from zcu_tools.experiment import Scope

    with Scope("workflow", name="calibration") as workflow:
        assert workflow.live_paths == ["workflow:calibration"]
        with workflow.branch("iteration"):
            assert workflow.live_paths == ["workflow:calibration/iteration#1"]
        assert workflow.cancel("workflow").accepted


def test_child_lifetime_and_birth_numbers_survive_exception() -> None:
    root = make_root()
    assert root.live_paths == ["run"]
    with root.child("calibration") as child:
        assert child.live_paths == ["run/calibration#1"]
        assert root.live_paths == child.live_paths
        with child.child("fit"):
            assert root.live_paths == ["run/calibration#1/fit#1"]
    assert root.live_paths == ["run"]

    def fail_calibration() -> None:
        with root.child("calibration") as child:
            assert child.live_paths == ["run/calibration#2"]
            raise ValueError("author failure")

    with pytest.raises(ValueError, match="author failure"):
        fail_calibration()
    assert root.live_paths == ["run"]
    assert not root.cancel("calibration").accepted


@pytest.mark.parametrize(
    "label",
    [
        "",
        "bad/name",
        "bad#name",
        "bad:name",
        "operation",
        "schedule",
        "acquire",
        "iteration",
        "workflow",
        "recipe",
        "run",
    ],
)
def test_author_labels_reject_path_syntax_and_reserved_kinds(label: str) -> None:
    root = make_root()
    with pytest.raises(ValueError, match="label"):
        root.child(label)
    assert root.live_paths == ["run"]


def test_named_operation_selector_requires_sequence_for_live_siblings() -> None:
    root = make_root()
    with root.branch("operation", name="T1") as first:
        assert first.live_paths == ["run/operation:T1#1"]
        with root.branch("operation", name="T1") as second:
            result = root.cancel("operation:T1")
            assert not result.accepted
            assert result.reason == "ambiguous"
            assert result.candidates == ["run/operation:T1#1", "run/operation:T1#2"]
            assert root.live_paths == result.candidates
            assert not first.cancelled and not second.cancelled
            assert root.cancel("operation:T1#1").accepted
            assert first.cancelled and not second.cancelled
            assert not root.cancel("operation:T1#3").accepted
        assert root.live_paths == ["run/operation:T1#1"]
    assert root.live_paths == ["run"]


def test_full_path_disambiguates_equal_sequences_under_different_parents() -> None:
    root = make_root()
    with (
        root.child("left") as left,
        root.child("right") as right,
        left.branch("operation"),
        right.branch("operation") as selected,
    ):
        assert root.cancel("operation#1").reason == "ambiguous"
        assert root.live_paths == [
            "run/left#1/operation#1",
            "run/right#1/operation#1",
        ]
        assert root.cancel("run/right#1/operation#1").accepted
        assert selected.cancelled
        assert not left.cancelled


@pytest.mark.parametrize("kind", ["workflow", "recipe", "run"])
def test_full_live_leaf_path_selects_a_named_root_without_children(
    kind: RootKind,
) -> None:
    root = experiment.Scope(kind, name="synthetic")
    path = root.live_paths[0]
    assert path == f"{kind}:synthetic"
    result = root.cancel(path)
    assert result.accepted
    assert root.cancelled


@pytest.mark.parametrize("kind", ["workflow", "recipe", "run"])
@pytest.mark.parametrize("name", [None, "synthetic"])
def test_root_kind_selector_stops_root_with_live_acquire(
    kind: RootKind,
    name: str | None,
) -> None:
    root = experiment.Scope(kind, name=name)
    with root.branch("acquire") as acquire:
        result = root.cancel(kind)
        assert result.accepted
        assert root.cancelled
        assert acquire.cancelled


def test_release_is_idempotent_and_closed_scope_rejects_new_children() -> None:
    root = make_root()
    child = root.child("point")
    child.release()
    child.release()
    with pytest.raises(RuntimeError, match="released"):
        child.child("nested")
    assert root.live_paths == ["run"]


def test_cancel_is_descendant_only_and_born_cancelled_is_author_visible() -> None:
    root = make_root()
    with root.child("point") as point:
        assert root.cancel("point#1", expected=1).accepted
        assert point.cancelled
        assert not root.cancelled
        with point.child("measure") as measure:
            assert measure.cancelled
    with root.child("point") as following:
        assert not following.cancelled
        refused = root.cancel("point", expected=1)
        assert not refused.accepted
        assert refused.reason == "sequence mismatch"


def test_schedule_scope_and_acquire_cancel_preserve_next_acquisition() -> None:
    root = make_root()

    class Program:
        calls = 0

        def acquire(self, soc: object, **_kwargs: object) -> list[NDArray[np.float64]]:
            self.calls += 1
            assert root.live_paths == [f"run/schedule:readout#1/acquire#{self.calls}"]
            if self.calls == 1:
                assert root.cancel("acquire").accepted
            return [np.array([[[float(self.calls), 0.0]]], dtype=np.float64)]

        acquire_decimated = acquire

    program = Program()
    buffer = SignalBuffer(1)
    with Schedule(scope=root, name="readout") as schedule:
        assert schedule.scope.live_paths == ["run/schedule:readout#1"]
        run_acquire(schedule, program, object(), out=buffer)
        assert not schedule.scope.cancelled
        run_acquire(schedule, program, object(), out=buffer)
        assert buffer.array[0] == 2.0
    assert root.live_paths == ["run"]
    assert not root.cancelled
