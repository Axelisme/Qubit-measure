"""SaveManager: the artifact list, its rewrites, and the status of each latest Save."""

from collections.abc import Callable
from pathlib import Path

import pytest
from zcu_tools.experiment.artifacts import Artifact, ArtifactFile
from zcu_tools.gui.app.measure.artifacts import SaveManager, SaveStatus
from zcu_tools.gui.expected_error import FailedPreconditionError


def text(path: Path, content: Callable[[], str]) -> ArtifactFile:
    return ArtifactFile(path, lambda out: out.write_text(content()))


def statuses(manager: SaveManager) -> dict[str, SaveStatus]:
    return {item.name: item.status for item in manager.snapshots()}


def test_any_format_is_rewritten_in_place_at_each_save(tmp_path: Path) -> None:
    rows = ["gamma,1"]
    path = tmp_path / "run" / "rates.csv"
    manager = SaveManager()
    manager.replace((), (Artifact("rates", (text(path, lambda: rows[0]),)),))
    [planned] = manager.snapshots()
    assert [(file.path, file.status) for file in planned.files] == [(path, "reserved")]
    assert not path.parent.exists()

    manager.save()
    rows[0] = "gamma,2"
    assert len(manager.save(["rates", "rates"])) == 1

    assert path.read_text() == "gamma,2"
    assert list(path.parent.iterdir()) == [path]
    assert statuses(manager) == {"rates": SaveStatus.SAVED}


def test_failed_rewrite_keeps_the_previous_file_and_the_other_artifacts(
    tmp_path: Path,
) -> None:
    contents = iter(["first"])
    notes, other = tmp_path / "notes.txt", tmp_path / "other.txt"
    manager = SaveManager()
    manager.replace(
        (),
        (
            Artifact("notes", (text(notes, lambda: next(contents)),)),
            Artifact("other", (text(other, lambda: "kept"),)),
        ),
    )
    manager.save()
    failed, saved = manager.save()

    assert (failed.status, saved.status) == ("failed", "saved")
    assert failed.error is not None and "StopIteration" in failed.error
    assert notes.read_text() == "first"
    assert {path.name for path in tmp_path.iterdir()} == {"notes.txt", "other.txt"}
    assert statuses(manager) == {
        "notes": SaveStatus.NOT_SAVED,
        "other": SaveStatus.SAVED,
    }


def test_status_follows_the_latest_save_and_later_changes(tmp_path: Path) -> None:
    blocked = tmp_path / "b.txt"
    blocked.mkdir()
    files = (text(tmp_path / "a.txt", lambda: "a"), text(blocked, lambda: "b"))
    manager = SaveManager()
    manager.replace((), (Artifact("pair", files),))
    manager.mark_changed("pair")
    assert statuses(manager) == {"pair": SaveStatus.NOT_SAVED}

    manager.save()
    assert statuses(manager) == {"pair": SaveStatus.PARTIALLY_SAVED}
    blocked.rmdir()
    manager.save()
    assert statuses(manager) == {"pair": SaveStatus.SAVED}
    manager.mark_changed("pair")
    assert statuses(manager) == {"pair": SaveStatus.UNSAVED_CHANGES}
    manager.save()
    assert statuses(manager) == {"pair": SaveStatus.SAVED}


def test_replacement_starts_unsaved_and_leaves_other_artifacts(tmp_path: Path) -> None:
    manager = SaveManager()
    first = Artifact("fit", (text(tmp_path / "fit.txt", lambda: "1"),))
    kept = Artifact("data", (text(tmp_path / "data.txt", lambda: "2"),))
    manager.replace((), (kept, first))
    manager.save()

    manager.replace(("fit",), (first,))
    assert statuses(manager) == {
        "data": SaveStatus.SAVED,
        "fit": SaveStatus.NOT_SAVED,
    }
    manager.replace(("fit",), ())
    assert statuses(manager) == {"data": SaveStatus.SAVED}


@pytest.mark.parametrize(
    ("name", "file", "message"),
    [("data", "new.txt", "already used"), ("mine", "data.txt", "data.txt")],
)
def test_a_used_name_or_path_is_refused_without_changing_the_list(
    tmp_path: Path, name: str, file: str, message: str
) -> None:
    manager = SaveManager()
    manager.replace((), (Artifact("data", (text(tmp_path / "data.txt", lambda: ""),)),))
    before = manager.snapshots()
    with pytest.raises(ValueError, match=message):
        manager.replace((), (Artifact(name, (text(tmp_path / file, lambda: ""),)),))
    assert manager.snapshots() == before


@pytest.mark.parametrize("names", [(), ("data", "fit")])
def test_empty_or_unknown_selection_is_refused_before_writing(
    tmp_path: Path, names: tuple[str, ...]
) -> None:
    manager = SaveManager()
    manager.replace((), (Artifact("data", (text(tmp_path / "data.txt", lambda: ""),)),))
    with pytest.raises(
        FailedPreconditionError, match="nothing to save|available: data"
    ):
        manager.save(names)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("linked", ["run", "run/figures"])
def test_a_symlinked_folder_is_reported_and_not_followed(
    tmp_path: Path, linked: str
) -> None:
    from tests._filesystem import symlink_or_skip

    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / linked
    link.parent.mkdir(exist_ok=True)
    symlink_or_skip(link, outside, target_is_directory=True)
    manager = SaveManager()
    path = tmp_path / "run/figures/fit.png"
    manager.replace((), (Artifact("fit", (text(path, lambda: ""),)),))
    [result] = manager.save()
    assert result.status == "failed" and "symlink" in (result.error or "")
    assert list(outside.iterdir()) == []
