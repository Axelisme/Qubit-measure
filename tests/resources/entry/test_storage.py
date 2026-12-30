"""Storage capture through bound point and ledger public contracts."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from zcu_tools.resources.entry import (
    AcquiredPayload,
    LedgerEvent,
    ResultEntry,
    capture_storage,
)

from tests._filesystem import symlink_or_skip


def _published_state(root: Path) -> dict[Path, bytes | None]:
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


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
    assert captured.result_path == entry.result_path.resolve()
    assert captured.database_path == entry.database_path.resolve()
    assert captured.ledger.events() == ()
    assert _published_state(entry.result_path) == before


def test_symlinked_project_roots_use_the_real_records_tree(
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
    event = LedgerEvent(
        id=str(uuid4()),
        kind="acquired",
        at=datetime.now(UTC).isoformat(),
        origin="notebook",
        payload=AcquiredPayload(
            run_id="run1", experiment="test/saving", point=None, roles={}
        ),
    )
    captured.ledger.append(event)

    assert captured.result_path == real_result / "sample"
    assert captured.database_path == real_database / "sample"
    assert entry.ledger.get(event.id).event == event
    assert captured.ledger.read_events_snapshot() == (event,)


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
