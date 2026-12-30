"""Choosing an entry or point over RPC: replies, refusals, and reloading its files."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from zcu_tools.cfg_model import WaveformAssetInfo
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.program._profiles import load_soccfg

from ._point_application import PointApplication


@pytest.fixture
def seeded(application: PointApplication) -> PointApplication:
    """Open "entry" with Q1.rate 10 in Global and 20 in its selected point "seed"."""
    application.open_entry()
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result("point.new", {"label": "seed", "description": "first"})
    parameters = Path(installed(application)["parameters"]["path"])
    parameters.write_bytes(parameters.read_bytes().replace(b"10.0", b"20.0"))
    application.result("point.use", {"label": "seed"})
    return application


def installed(app: PointApplication) -> dict[str, dict[str, str]]:
    """Return the files of entry.info keyed by document, in reply order."""
    files = app.result("entry.info", {})["files"]
    assert isinstance(files, list)
    return {file["document"]: file for file in files}


def selected_point(app: PointApplication) -> object:
    return app.result("state.readiness", {})["point"]


def parameter(app: PointApplication, *path: str) -> object:
    return app.result("context.snapshot", {"path": ["point", *path]})["value"]


def row(label: str, description: str = "") -> dict[str, object]:
    return {
        "label": label,
        "description": description,
        "available": True,
        "error": None,
    }


def test_readiness_follows_the_entry_the_point_and_the_board(
    application: PointApplication,
) -> None:
    ready: dict[str, object] = {
        "entry": False,
        "active_context": False,
        "soc": False,
        "point": None,
    }
    assert application.result("state.readiness", {}) == ready
    application.open_entry()
    ready |= {"entry": True, "active_context": True}
    assert application.result("state.readiness", {}) == ready
    application.result("point.new", {"label": "base"})
    ready["point"] = "base"
    assert application.result("state.readiness", {}) == ready
    connection = application.controller.session_services.soc_connection
    connection.install_soc(MagicMock(), load_soccfg())
    assert application.result("state.readiness", {}) == ready | {"soc": True}


def test_nothing_is_listed_or_selectable_before_an_entry_is_open(
    application: PointApplication,
) -> None:
    assert application.result("entry.info", {}) == {"entry": None, "files": []}
    assert application.result("point.list", {}) == {"entry": None, "points": []}
    for method in ("point.new", "point.use"):
        error = application.refusal(method, {"label": "base"})
        assert (error["code"], error["reason"]) == ("precondition_failed", "no_entry")


def test_entry_and_point_commands_reply_with_the_new_selection(
    application: PointApplication, tmp_path: Path
) -> None:
    first = application.result("entry.new", {"name": "first"})
    assert first == {
        "name": "first",
        "result_path": str(tmp_path / "result/first"),
        "database_path": str(tmp_path / "Database/first"),
    }
    assert application.result("entry.info", {})["entry"] == first
    assert application.result("point.new", {"label": "a"}) == {
        "entry_name": "first",
        "point": "a",
    }

    second = application.result("entry.new", {"name": "second"})
    assert selected_point(application) is None
    assert application.result("point.list", {}) == {"entry": second, "points": []}
    assert application.result("point.new", {"label": "b"})["entry_name"] == "second"
    ResultEntry.create(
        "outside", result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )
    assert application.result("entry.list", {}) == {
        "entries": ["first", "outside", "second"]
    }

    assert application.result("entry.open", {"name": "first"}) == first
    assert selected_point(application) is None
    for label in ("a", None):
        assert application.result("point.use", {"label": label}) == {
            "entry_name": "first",
            "point": label,
        }
        assert selected_point(application) == label


@pytest.mark.parametrize(
    ("params", "components"),
    [
        ({}, 10.0),
        ({"mode": "inherit", "clone_from": None}, 10.0),
        ({"mode": "clone", "clone_from": "seed"}, 20.0),
        ({"mode": "empty"}, None),
    ],
    ids=["default", "inherit", "clone", "empty"],
)
def test_new_point_starts_from_what_its_mode_names(
    seeded: PointApplication, params: dict[str, object], components: float | None
) -> None:
    seeded.result("point.new", {"label": "next", **params})

    if components is None:
        assert parameter(seeded, "components") == {}
    else:
        assert parameter(seeded, "components", "Q1", "rate") == components
    assert seeded.result("point.list", {})["points"] == [
        row("next"),
        row("seed", "first"),
    ]


@pytest.mark.parametrize(
    ("method", "params", "code", "reason"),
    [
        ("point.new", {"label": "../x"}, "invalid_params", "point_label_invalid"),
        ("point.new", {"label": "seed"}, "invalid_params", None),
        ("point.new", {"label": "x", "mode": "clone"}, "invalid_params", None),
        ("point.new", {"label": "x", "clone_from": "seed"}, "invalid_params", None),
        (
            "point.new",
            {"label": "x", "mode": "clone", "clone_from": "missing"},
            "controller_error",
            None,
        ),
        ("point.use", {}, "invalid_params", None),
        ("point.use", {"label": "missing"}, "controller_error", None),
        ("entry.open", {"name": "missing"}, "controller_error", None),
    ],
)
def test_refused_command_keeps_the_selection(
    seeded: PointApplication,
    method: str,
    params: dict[str, object],
    code: str,
    reason: str | None,
) -> None:
    before = seeded.result("entry.info", {})

    error = seeded.refusal(method, params)

    assert (error["code"], error.get("reason")) == (code, reason)
    assert seeded.result("entry.info", {}) == before
    assert selected_point(seeded) == "seed"


def test_point_created_but_not_installed_is_reported_and_can_be_used_later(
    seeded: PointApplication, tmp_path: Path
) -> None:
    broken = False

    def bind_assets(path: Path) -> WaveformAssetInfo:
        if broken:
            raise OSError("asset directory unavailable")
        return ArbWaveformDatabase.info_at(path)

    service = ContextService(seeded.state, BaseEventBus(), bind_assets=bind_assets)
    service.install_entry(
        ResultEntry.open(
            "entry",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
    )
    seeded.remote.context_control = service
    broken = True

    error = seeded.refusal("point.new", {"label": "retained"})

    assert (error["code"], error["reason"]) == (
        "controller_error",
        "point_binding_failed",
    )
    selection = {"entry_name": "entry", "point": "retained"}
    assert error["data"] == {**selection, "created": True}
    broken = False
    assert seeded.result("point.use", {"label": "retained"}) == selection


def test_point_list_keeps_good_rows_beside_an_unreadable_one(
    seeded: PointApplication, tmp_path: Path
) -> None:
    seeded.result("point.new", {"label": "other", "description": "before"})
    points = tmp_path / "result/entry/points"
    files = {name: points / name / "parameters.yaml" for name in ("other", "seed")}
    # The list is read from disk each time, not from what the GUI has installed.
    files["other"].write_text(files["other"].read_text().replace("before", "after"))
    files["seed"].write_text("[invalid YAML")

    rows = seeded.result("point.list", {})["points"]
    assert isinstance(rows, list)
    good, bad = rows

    assert good == row("other", "after")
    assert (bad["label"], bad["available"]) == ("seed", False)
    assert str(files["seed"]) in bad["error"]


def test_entry_info_names_each_installed_file_and_its_revision(
    seeded: PointApplication, tmp_path: Path
) -> None:
    folder = tmp_path / "result/entry/points/seed"
    (folder / "library.yaml").unlink()
    seeded.result("point.use", {"label": "seed"})

    files = installed(seeded)

    assert list(files) == ["parameters", "library", "aliases"]
    for document, file in files.items():
        path = folder / f"{document}.yaml"
        revision = sha256(path.read_bytes()).hexdigest() if path.exists() else None
        assert file == {
            "document": document,
            "path": str(path),
            "revision": revision,
        }
    assert files["library"]["revision"] is None
    # An edit on disk is not installed until it is reloaded.
    (folder / "parameters.yaml").write_text("edited elsewhere")
    assert installed(seeded) == files


def test_reload_installs_an_edited_file_against_its_installed_revision(
    seeded: PointApplication,
) -> None:
    before = installed(seeded)["parameters"]
    path = Path(before["path"])
    edited = path.read_bytes().replace(b"20.0", b"30.0")
    path.write_bytes(edited)
    revision = sha256(edited).hexdigest()

    # The base is the installed revision, not the hash of the edited file.
    stale = seeded.refusal(
        "context.reload", {"path": str(path), "expected_revision": revision}
    )
    assert (stale["code"], stale["reason"]) == (
        "precondition_failed",
        "revision_mismatch",
    )
    assert parameter(seeded, "components", "Q1", "rate") == 20.0

    # Without control the edit is refused too, and works again once control is back.
    seeded.result("control.release", {})
    observer = seeded.refusal(
        "context.reload", {"path": str(path), "expected_revision": before["revision"]}
    )
    assert observer["reason"] == "not_holder"
    assert parameter(seeded, "components", "Q1", "rate") == 20.0
    seeded.result("control.acquire", {})

    request = {"path": str(path), "expected_revision": before["revision"]}
    after = {"document": "parameters", "path": str(path), "revision": revision}
    assert seeded.result("context.reload", request) == after
    assert installed(seeded)["parameters"] == after
    assert parameter(seeded, "components", "Q1", "rate") == 30.0


def test_reload_of_a_new_library_takes_null_and_refuses_bad_content(
    seeded: PointApplication,
) -> None:
    path = Path(installed(seeded)["library"]["path"])
    body = path.read_bytes()
    path.unlink()
    seeded.result("point.use", {"label": "seed"})
    request = {"path": str(path), "expected_revision": None}

    path.write_text("invalid: true")
    error = seeded.refusal("context.reload", request)
    assert error["code"] == "invalid_params"
    assert str(path) in str(error["message"])
    assert installed(seeded)["library"]["revision"] is None

    path.write_bytes(body)
    revision = sha256(body).hexdigest()
    assert seeded.result("context.reload", request)["revision"] == revision
