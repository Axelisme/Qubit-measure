"""Speed judgement uses declared workloads, published Results and measured telemetry."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from zcu_tools.gui.form import FormErrors

from tools.experiment_wall_time import (
    Inventory,
    Run,
    RunObservation,
    WallTimeCase,
    main,
)


@dataclass(frozen=True)
class _PublishedRun:
    published_result: object

    def start(self) -> RunObservation:
        return RunObservation(0.0, "2026-11-23T00:00:00+00:00")

    def wait_until(
        self, _deadline: float, _interrupted: Callable[[], bool], *, idle: bool = False
    ) -> RunObservation:
        return RunObservation(200.0, "2026-11-23T00:03:20+00:00")

    def cancel(self) -> None:
        pytest.fail("an on-time Run should not be cancelled")

    def failure(self) -> None:
        return None

    def result(self) -> object:
        return self.published_result

    def is_idle(self) -> bool:
        return True


def _run_case(
    root: Path,
    scene: dict[str, object],
    result: object,
    records: list[dict[str, object]],
) -> Path:
    inputs, output = root / "inputs", root / "output"
    (inputs / "fixture").mkdir(parents=True)
    (inputs / "ftf-settings.yaml").write_text("settings")
    (inputs / "board-profile.yaml").write_text("profile")
    (inputs / "case-inputs.json").write_text(
        json.dumps(
            {
                "entry": "demo",
                "point": "initial",
                "scenes": [{"scene_id": "fake/run", "adapter": "fake/run", **scene}],
            }
        )
    )

    def measure(
        _case: WallTimeCase,
        _inputs: Path,
        telemetry: Path,
        record_attempt: Callable[[Run | FormErrors], None],
    ) -> None:
        (telemetry / "routing-test.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )
        record_attempt(_PublishedRun(result))

    assert (
        main(
            ["--output", str(output)],
            data_dir=inputs,
            discover=lambda: Inventory({"fake/run"}, measure),
            read_commit=lambda: "abc",
        )
        == 0
    )
    return output


def _acquire(core_s: float) -> dict[str, object]:
    return {
        "families": {},
        "points": 5,
        "rounds": 8,
        "wall_s": max(3.0, core_s + 1.0),
        "compile_wall_s": 0.0,
        "model_wall_s": 0.0,
        "evolve_wall_s": core_s,
        "readout_wall_s": 0.0,
        "materialize_wall_s": 0.0,
    }


@pytest.mark.parametrize(
    ("core_s", "verdict"),
    [(180.0, "pass"), (180.0001, "over_target")],
    ids=["at-target", "just-over-target"],
)
def test_main_judges_shots_by_unrounded_total_core_not_per_point(
    tmp_path: Path, core_s: float, verdict: str
) -> None:
    output = _run_case(
        tmp_path, {"metric": {"kind": "shots"}}, None, [_acquire(core_s)]
    )
    [row] = json.loads((output / "report.json").read_text())["rows"]
    assert row["core_judgement"] == verdict
    assert row["point_count"] is None
    assert row["core_s_per_point"] is None


def test_main_withholds_core_from_records_without_model_seconds(
    tmp_path: Path,
) -> None:
    record = _acquire(1.0)
    del record["model_wall_s"]
    output = _run_case(tmp_path, {"metric": {"kind": "shots"}}, None, [record])
    [row] = json.loads((output / "report.json").read_text())["rows"]
    assert row["breakdown"] == "missing"
    assert row["core_s"] is row["core_s_lower_bound"] is None
    assert row["core_judgement"] == "undetermined"


def test_main_judges_scan_core_per_result_grid_point_not_per_round(
    tmp_path: Path,
) -> None:
    output = _run_case(
        tmp_path,
        {
            "metric": {
                "kind": "scan",
                "axes": [{"field": "sweep"}, {"field": "coordinates", "dimension": 1}],
            },
        },
        # Two simultaneous channels share five coordinates. Channel is not a sweep.
        SimpleNamespace(sweep=np.arange(3), coordinates=np.zeros((2, 5))),
        [_acquire(1.875)],
    )

    [row] = json.loads((output / "report.json").read_text())["rows"]
    assert row["point_count"] == 15
    assert row["core_s_per_point"] == 0.125
    assert row["core_judgement"] == "over_target"
    assert "| 15 | 0.125 | over_target |" in (output / "summary.md").read_text()
