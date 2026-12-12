"""Storage capture through bound point and ledger public contracts."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from zcu_tools.resources.entry import (
    AcquiredPayload,
    ArtifactKey,
    LedgerEvent,
    ResultEntry,
    bind_run_outputs,
    capture_storage,
)

from tests._filesystem import symlink_or_skip


def _published_state(root: Path) -> dict[Path, bytes | None]:
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.mark.parametrize(
    "location", ["result-entry", "database-entry", "records", "run", "point"]
)
def test_recorded_output_binding_rejects_symlink_escape_without_writes(
    tmp_path: Path,
    location: str,
) -> None:
    result_root, database_root = tmp_path / "result", tmp_path / "Database"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "retained.txt"
    sentinel.write_text("unchanged")
    paths = {
        "result-entry": result_root / "recorded",
        "database-entry": database_root / "recorded",
        "records": result_root / "recorded/records",
        "run": database_root / "recorded/runs",
        "point": result_root / "recorded/points/p",
    }
    source = paths[location]
    source.parent.mkdir(parents=True)
    symlink_or_skip(source, outside, target_is_directory=True)
    before = tuple(sorted(tmp_path.rglob("*")))
    if location in ("result-entry", "database-entry"):
        with pytest.raises(ValueError, match="escape"):
            bind_run_outputs(
                result_root=result_root,
                database_root=database_root,
                entry_name="recorded",
                point="p",
            )
    else:
        binding = bind_run_outputs(
            result_root=result_root,
            database_root=database_root,
            entry_name="recorded",
            point="p",
        )
        if location == "records":
            with pytest.raises(ValueError, match="escape"):
                binding.prepare_ledger()
        else:
            layout = binding.layout(stem="capture", saved_at=datetime.now(UTC))
            with pytest.raises(ValueError, match="escape"):
                layout.outputs(ArtifactKey("analysis", "fit", "figure", "plot"))
    assert sentinel.read_text() == "unchanged"
    assert tuple(sorted(tmp_path.rglob("*"))) == before


@pytest.mark.parametrize("field", ["entry_name", "point"])
@pytest.mark.parametrize("invalid", ["", "../outside"])
def test_recorded_output_binding_rejects_unsafe_names_without_writes(
    tmp_path: Path, field: str, invalid: str
) -> None:
    names = {"entry_name": "recorded", "point": "p", field: invalid}
    with pytest.raises(ValueError, match=field):
        bind_run_outputs(
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
            entry_name=names["entry_name"],
            point=names["point"],
        )
    assert tuple(tmp_path.iterdir()) == ()


def test_capture_storage_retains_cached_global_context_without_io(
    entry: ResultEntry,
) -> None:
    entry.parameters().description = "cached global"
    newer = ResultEntry.open(
        "entry",
        result_root=entry.result_path.parent,
        database_root=entry.database_path.parent,
    )
    newer.parameters().description = "published later"
    before = _published_state(entry.result_path)
    captured = capture_storage(entry.parameters())
    assert captured.entry_name == "entry"
    assert captured.point is None
    assert captured.description == "cached global"
    assert captured.roles == {}
    assert captured.result_path == entry.result_path.resolve()
    assert captured.database_path == entry.database_path.resolve()
    assert captured.ledger.events() == ()
    assert _published_state(entry.result_path) == before


def test_symlinked_project_roots_use_the_real_output_and_records_trees(
    tmp_path: Path,
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    data = tmp_path / "QubitData" / "alice"
    result_root, database_root = checkout / "result", checkout / "Database"
    real_result, real_database = data / "result", data / "Database"
    real_database.mkdir(parents=True)
    ResultEntry.create("sample", result_root=real_result, database_root=real_database)
    (real_result / "sample" / "records").rmdir()
    symlink_or_skip(result_root, real_result, target_is_directory=True)
    symlink_or_skip(database_root, real_database, target_is_directory=True)

    entry = ResultEntry.open(
        "sample", result_root=result_root, database_root=database_root
    )
    captured = capture_storage(entry.parameters())
    binding = bind_run_outputs(
        result_root=result_root,
        database_root=database_root,
        entry_name=captured.entry_name,
        point=captured.point,
    )
    layout = binding.layout(stem="run1", saved_at=datetime.now(UTC))
    for output in layout.outputs(ArtifactKey("analysis", "fit", "figure", "plot")):
        output.path.parent.mkdir(parents=True, exist_ok=True)
        output.path.write_bytes(b"synthetic figure")
    event = LedgerEvent(
        id=str(uuid4()),
        kind="acquired",
        at=datetime.now(UTC).isoformat(),
        origin="notebook",
        payload=AcquiredPayload(
            run_id="run1", experiment="test/saving", point=None, roles={}
        ),
    )
    binding.prepare_ledger().append(event)

    assert captured.result_path == real_result / "sample"
    assert captured.database_path == real_database / "sample"
    assert any((real_database / "sample" / "runs" / "run1" / "figures").glob("*.png"))
    assert any((real_result / "sample" / "figures").glob("*.png"))
    assert entry.ledger.get(event.id).event == event
    assert ResultEntry.read_events_snapshot("sample", result_root=real_result) == (
        event,
    )


def test_recorded_run_without_point_uses_global_figure_directory(
    tmp_path: Path,
) -> None:
    binding = bind_run_outputs(
        result_root=tmp_path / "result",
        database_root=tmp_path / "Database",
        entry_name=None,
        point=None,
    )
    layout = binding.layout(stem="recorded", saved_at=datetime.now(UTC))
    outputs = layout.outputs(ArtifactKey("analysis", "fit", "figure", "plot"))
    assert binding.point is None
    assert layout.run_path == tmp_path / "Database/unnamed_entry/runs/recorded"
    assert (
        outputs[1].path
        == tmp_path / "result/unnamed_entry/figures/recorded_analysis_fit_plot.png"
    )
    assert list(tmp_path.iterdir()) == []


def test_capture_retains_cached_context_and_exact_entry_attribution(
    tmp_path: Path,
) -> None:
    entry = ResultEntry.create(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    point = entry.new_point("sweet", description="cached")
    newer = entry.parameters("sweet")
    newer.description = "published later"
    before = tuple(sorted(tmp_path.rglob("*")))
    captured = capture_storage(point)

    assert captured.entry_name == "entry"
    assert captured.point == "sweet"
    assert captured.description == "cached"
    assert captured.roles == {}
    assert captured.result_path == entry.result_path
    assert captured.database_path == entry.database_path
    assert tuple(sorted(tmp_path.rglob("*"))) == before

    event = LedgerEvent(
        id=str(uuid4()),
        kind="acquired",
        at=datetime.now(UTC).isoformat(),
        origin="notebook",
        payload=AcquiredPayload(
            run_id="captured-run",
            experiment="test/saving",
            point=captured.point,
            roles={},
        ),
    )
    captured.ledger.append(event)
    assert entry.ledger.get(event.id).event == event
