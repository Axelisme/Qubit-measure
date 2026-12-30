"""Scripted Runs and minimal inputs for tests of the full-Run timing command."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from zcu_tools.gui.form import FormErrors

from tools.experiment_wall_time import Inventory, Run, RunObservation, WallTimeCase

FREQUENCY = {"fake/frequency"}
ADAPTERS = FREQUENCY | {"fake/power", "other"}


def write_scenes(directory: Path, *scenes: str | dict[str, object]) -> Path:
    path = directory / "case-inputs.json"
    path.write_text(
        json.dumps(
            {
                "entry": "demo",
                "point": "initial",
                "unpinned": {"form": "current Form", "point": "fixture point"},
                "scenes": [
                    {
                        "metric": {"kind": "shots"},
                        **(
                            {
                                "scene_id": scene,
                                "adapter": scene,
                                "basis": "test workload",
                            }
                            if isinstance(scene, str)
                            else scene
                        ),
                    }
                    for scene in scenes
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def write_inputs(directory: Path) -> Path:
    """Write minimal hashed inputs for tests which replace the Run edge."""
    data_dir = directory / "inputs"
    documents = data_dir / "fixture/result/demo/points/initial"
    documents.mkdir(parents=True)
    (documents / "library.yaml").write_bytes(b"modules")
    (data_dir / "ftf-settings.yaml").write_bytes(b"settings")
    (data_dir / "board-profile.yaml").write_bytes(b"profile")
    write_scenes(data_dir, *sorted(ADAPTERS))
    return data_dir


class CompletedRun:
    def __init__(self, terminal_s: float) -> None:
        self.terminal_s = terminal_s

    def start(self) -> RunObservation:
        return RunObservation(0.0, datetime(2026, 11, 21, tzinfo=UTC).isoformat())

    def wait_until(
        self, _deadline: float, _interrupted: Callable[[], bool], *, idle: bool = False
    ) -> RunObservation:
        finished = datetime(2026, 11, 21, tzinfo=UTC) + timedelta(
            seconds=self.terminal_s
        )
        return RunObservation(self.terminal_s, finished.isoformat())

    def cancel(self) -> None:
        pytest.fail("a completed Run should not be cancelled")

    def failure(self) -> str | None:
        return None

    def result(self) -> object:
        pytest.fail("a shots-only Run does not need a Result denominator")

    def is_idle(self) -> bool:
        return True


class FailedRun(CompletedRun):
    def __init__(self, reason: str, idle: Callable[[], bool]) -> None:
        super().__init__(7.0)
        self.reason = reason
        self.check_idle = idle

    def failure(self) -> str:
        return self.reason

    def is_idle(self) -> bool:
        return self.check_idle()


def make_inventory(
    adapters: Collection[str],
    measure: Callable[[WallTimeCase, Path, Path], float | FormErrors],
) -> Inventory:
    def prepare(
        case: WallTimeCase,
        data_dir: Path,
        telemetry: Path,
        record_attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        result = measure(case, data_dir, telemetry)
        record_attempt(
            result if isinstance(result, FormErrors) else CompletedRun(result)
        )

    return Inventory(adapters, prepare)


class LostRun(CompletedRun):
    """A dispatched Run whose process dies before it ends."""

    def wait_until(
        self, _deadline: float, _interrupted: Callable[[], bool], *, idle: bool = False
    ) -> RunObservation:
        raise OSError("batch vanished after dispatch")
