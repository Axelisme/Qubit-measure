"""Named native points and clone errors through the live GUI socket and MCP."""

from pathlib import Path

import pytest
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.resources.entry import ResultEntry, source_path

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._helpers import Fixture, call, mcp_client, open_client


def selection(invoke):
    """Read selection metadata without claiming a full-context observation."""
    target = invoke(
        "rpc_call", {"method": "context.snapshot", "params": {"path": ["target"]}}
    )["value"]
    return {
        "active": target["point"],
        "labels": [
            point["label"]
            for point in invoke("rpc_call", {"method": "point.list"})["points"]
        ],
    }


@pytest.mark.uses_wall_clock
def test_context_create_named_clone_and_invalid_source_do_not_change_active(
    qapp, tmp_path: Path
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    bridge, invoke = mcp_client(fx.service.port, tmp_path)
    sock = open_client(fx.service.port)
    try:
        invoke("connect", {"port": fx.service.port})
        entry = invoke("rpc_call", {"method": "entry.new", "params": {"name": "q"}})
        assert invoke("rpc_call", {"method": "point.list"})["points"] == []
        assert fx.ctrl.get_session_env().readiness.value == "global"
        assert invoke(
            "rpc_call",
            {"method": "point.new", "params": {"label": "base", "clone_from": None}},
        ) == {"entry_name": entry["name"], "point": "base"}
        context = fx.ctrl.context_control
        context.set_parameter(
            require_target(capture_focus(context)),
            "general.ext.freq",
            5.0,
        )
        assert invoke(
            "rpc_call",
            {
                "method": "point.new",
                "params": {"label": "copy", "mode": "clone", "clone_from": "base"},
            },
        ) == {"entry_name": entry["name"], "point": "copy"}
        assert (
            call(
                sock, "context.snapshot", {"path": ["point", "general", "ext", "freq"]}
            )["result"]["value"]
            == 5.0
        )
        assert selection(invoke) == {"active": "copy", "labels": ["base", "copy"]}

        failed = call(
            sock,
            "point.new",
            {"label": "bad", "mode": "clone", "clone_from": "missing"},
        )
        assert failed["ok"] is False
        assert "missing" in failed["error"]["message"]
        assert selection(invoke) == {"active": "copy", "labels": ["base", "copy"]}
        unsafe = call(sock, "point.new", {"label": "../escape", "clone_from": None})
        assert unsafe["ok"] is False
        assert unsafe["error"]["code"] == "invalid_params"
        assert selection(invoke) == {"active": "copy", "labels": ["base", "copy"]}
        assert not (Path(entry["result_path"]) / "escape").exists()

        assert invoke(
            "rpc_call", {"method": "point.use", "params": {"label": "base"}}
        ) == {"entry_name": entry["name"], "point": "base"}
        unknown = call(sock, "point.use", {"label": "ghost"})
        assert unknown["ok"] is False
        assert "ghost" in unknown["error"]["message"]
        duplicate = call(sock, "point.new", {"label": "copy", "clone_from": None})
        assert duplicate["ok"] is False
        assert duplicate["error"]["code"] == "invalid_params"
        assert "exist" in duplicate["error"]["message"]
        assert selection(invoke)["active"] == "base"
    finally:
        bridge.disconnect()
        sock.close()
        fx.stop()


@pytest.mark.uses_wall_clock
@pytest.mark.parametrize("clone", [None, "source"], ids=["inherit", "clone"])
def test_duplicate_point_returns_invalid_params_without_side_effects(
    qapp, tmp_path: Path, clone: str | None
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    sock = open_client(fx.service.port)
    try:
        info = call(sock, "entry.new", {"name": "q"})["result"]
        for label in ("copy", "source"):
            assert (
                call(sock, "point.new", {"label": label, "description": "retained"})[
                    "ok"
                ]
                is True
            )
        before = call(sock, "context.snapshot", {})["result"]
        roots = [Path(info["result_path"]).parent, Path(info["database_path"]).parent]
        files = {
            path: path.read_bytes() if path.is_file() else None
            for root in roots
            for path in root.rglob("*")
        }
        failed = call(
            sock,
            "point.new",
            {
                "label": "copy",
                "mode": "clone" if clone is not None else "inherit",
                "clone_from": clone,
            },
        )
        assert failed["ok"] is False
        assert failed["error"]["code"] == "invalid_params"
        assert "exist" in failed["error"]["message"]
        assert failed["error"].get("data") is None
        assert call(sock, "context.snapshot", {})["result"] == before
        assert call(sock, "point.list", {})["result"]["points"] == [
            {
                "label": "copy",
                "description": "retained",
                "available": True,
                "error": None,
            },
            {
                "label": "source",
                "description": "retained",
                "available": True,
                "error": None,
            },
        ]
        assert {
            path: path.read_bytes() if path.is_file() else None
            for root in roots
            for path in root.rglob("*")
        } == files
    finally:
        sock.close()
        fx.stop()


@pytest.mark.uses_wall_clock
@pytest.mark.parametrize("clone", [None, "source"])
@pytest.mark.parametrize(
    "label",
    [
        "../escape",
        "",
        ".",
        "..",
        "nested/point",
        r"nested\point",
        "\x00",
        "C:point",
        "/absolute",
    ],
    ids=[
        "escape",
        "empty",
        "dot",
        "parent",
        "posix",
        "windows",
        "nul",
        "drive",
        "absolute",
    ],
)
def test_unsafe_point_label_returns_invalid_params_without_side_effects(
    qapp, tmp_path: Path, label: str, clone: str | None
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    sock = open_client(fx.service.port)
    try:
        info = call(sock, "entry.new", {"name": "q"})["result"]
        call(sock, "point.new", {"label": "source", "description": "retained"})
        before = call(sock, "context.snapshot", {})["result"]
        roots = [Path(info["result_path"]).parent, Path(info["database_path"]).parent]
        files = {
            path: path.read_bytes() if path.is_file() else None
            for root in roots
            for path in root.rglob("*")
        }
        failed = call(
            sock,
            "point.new",
            {
                "label": label,
                "mode": "clone" if clone is not None else "inherit",
                "clone_from": clone,
            },
        )
        assert failed["ok"] is False
        assert failed["error"]["code"] == "invalid_params"
        if label == "":
            assert failed["error"]["message"] == (
                "'label' must be non-empty; params: 'label' (string, required), "
                "'description' (string, optional), 'mode' (string, optional), "
                "'clone_from' (string, optional)"
            )
            assert failed["error"]["data"] == {
                "params": [
                    {"name": "label", "required": True, "type": "string"},
                    {"name": "description", "required": False, "type": "string"},
                    {"name": "mode", "required": False, "type": "string"},
                    {"name": "clone_from", "required": False, "type": "string"},
                ],
                "unknown": [],
            }
        else:
            assert failed["error"]["reason"] == "point_label_invalid"
            assert "single path component" in failed["error"]["message"]
            assert failed["error"].get("data") is None
        assert call(sock, "context.snapshot", {})["result"] == before
        assert call(sock, "point.list", {})["result"]["points"] == [
            {
                "label": "source",
                "description": "retained",
                "available": True,
                "error": None,
            }
        ]
        assert {
            path: path.read_bytes() if path.is_file() else None
            for root in roots
            for path in root.rglob("*")
        } == files
    finally:
        sock.close()
        fx.stop()


@pytest.mark.uses_wall_clock
@pytest.mark.parametrize(
    ("source_file", "invalid_content"),
    [
        ("library.yaml", "modules: [\n"),
        ("parameters.yaml", None),
        ("parameters.yaml", "{broken"),
        ("parameters.yaml", "null"),
    ],
)
def test_invalid_context_source_and_occupied_directory_preserve_selection(
    qapp, tmp_path: Path, source_file: str, invalid_content: str | None
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    bridge, invoke = mcp_client(fx.service.port, tmp_path)
    sock = open_client(fx.service.port)
    try:
        invoke("connect", {"port": fx.service.port})
        info = invoke("rpc_call", {"method": "entry.new", "params": {"name": "q"}})
        for label in ("source", "active"):
            invoke("rpc_call", {"method": "point.new", "params": {"label": label}})
        entry = ResultEntry.open(
            info["name"],
            result_root=Path(info["result_path"]).parent,
            database_root=Path(info["database_path"]).parent,
        )
        point_source = source_path(entry.parameters("source"))
        library_source = entry.library("source").source_path
        exp_dir = point_source.parent.parent
        occupied = exp_dir / "occupied"
        occupied.mkdir()
        user_file = occupied / "user.txt"
        user_file.write_text("keep me", encoding="utf-8")
        conflict = call(sock, "point.new", {"label": "occupied", "clone_from": None})
        assert conflict["ok"] is False
        assert "exist" in conflict["error"]["message"]
        assert user_file.read_text(encoding="utf-8") == "keep me"
        assert call(sock, "state.readiness", {})["result"]["point"] == "active"

        source, other_file = (
            (library_source, point_source)
            if source_file == "library.yaml"
            else (point_source, library_source)
        )
        assert source.is_file()
        other_content = other_file.read_bytes()
        if invalid_content is None:
            source.unlink()
        else:
            source.write_text(invalid_content, encoding="utf-8")
        # A point without its parameters file is no longer listed.
        listed = ["active"] if invalid_content is None else ["active", "source"]
        preserved = {"active": "active", "labels": listed}
        with pytest.raises(GuiRpcError):
            invoke(
                "rpc_call",
                {
                    "method": "point.new",
                    "params": {
                        "label": "failed",
                        "mode": "clone",
                        "clone_from": "source",
                    },
                },
            )
        assert call(sock, "state.readiness", {})["result"]["point"] == "active"
        assert selection(invoke) == preserved
        assert not (exp_dir / "failed").exists()
        with pytest.raises(GuiRpcError):
            invoke("rpc_call", {"method": "point.use", "params": {"label": "source"}})
        assert call(sock, "state.readiness", {})["result"]["point"] == "active"
        assert selection(invoke) == preserved
        if invalid_content is None:
            assert not source.exists()
        else:
            assert source.read_text(encoding="utf-8") == invalid_content
        assert other_file.read_bytes() == other_content
        assert user_file.read_text(encoding="utf-8") == "keep me"
    finally:
        bridge.disconnect()
        sock.close()
        fx.stop()


@pytest.mark.uses_wall_clock
def test_missing_library_allows_clone_and_use_without_creating_files(
    qapp, tmp_path: Path
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    bridge, invoke = mcp_client(fx.service.port, tmp_path)
    try:
        invoke("connect", {"port": fx.service.port})
        entry = invoke("rpc_call", {"method": "entry.new", "params": {"name": "q"}})
        invoke("rpc_call", {"method": "point.new", "params": {"label": "source"}})
        control = fx.ctrl.context_control
        control.set_parameter(
            require_target(capture_focus(control)), "general.ext.freq", 5.0
        )
        files = invoke("rpc_call", {"method": "entry.info"})["files"]
        library_source = Path(
            next(item["path"] for item in files if item["document"] == "library")
        )
        invoke("rpc_call", {"method": "point.new", "params": {"label": "active"}})
        library_source.unlink()
        source_files = {
            path: path.read_bytes()
            for path in library_source.parent.rglob("*")
            if path.is_file()
        }
        library_copy = library_source.parent.parent / "copy" / library_source.name

        for method, params, label in (
            (
                "point.new",
                {"label": "copy", "mode": "clone", "clone_from": "source"},
                "copy",
            ),
            ("point.use", {"label": "source"}, "source"),
        ):
            assert invoke("rpc_call", {"method": method, "params": params}) == {
                "entry_name": entry["name"],
                "point": label,
            }
            assert selection(invoke) == {
                "active": label,
                "labels": ["active", "copy", "source"],
            }
            files = invoke("rpc_call", {"method": "entry.info"})["files"]
            assert next(item for item in files if item["document"] == "library") == {
                "document": "library",
                "path": str(library_copy if label == "copy" else library_source),
                "revision": None,
            }
            snapshot = invoke("rpc_call", {"method": "context.snapshot"})
            assert snapshot["library"]["components"] == {}
            assert snapshot["point"]["general"]["ext"]["freq"] == 5.0
            assert not library_source.exists()
            assert not library_copy.exists()
            assert {
                path: path.read_bytes()
                for path in library_source.parent.rglob("*")
                if path.is_file()
            } == source_files
    finally:
        bridge.disconnect()
        fx.stop()


@pytest.mark.uses_wall_clock
def test_context_create_default_without_active_is_empty_and_explicit_null_skips_clone(
    qapp, tmp_path: Path
) -> None:
    fx = Fixture(project_root=str(tmp_path), empty_project=True)
    fx.start()
    bridge, invoke = mcp_client(fx.service.port, tmp_path)
    sock = open_client(fx.service.port)
    try:
        invoke("connect", {"port": fx.service.port})
        entry = invoke("rpc_call", {"method": "entry.new", "params": {"name": "q"}})
        assert invoke(
            "rpc_call",
            {"method": "point.new", "params": {"label": "base", "clone_from": None}},
        ) == {"entry_name": entry["name"], "point": "base"}
        assert (
            call(sock, "context.snapshot", {})["result"]["point"]["general"]["ext"]
            == {}
        )
        context = fx.ctrl.context_control
        context.set_parameter(
            require_target(capture_focus(context)),
            "general.ext.freq",
            5.0,
        )
        assert invoke(
            "rpc_call",
            {"method": "point.new", "params": {"label": "empty", "clone_from": None}},
        ) == {"entry_name": entry["name"], "point": "empty"}
        assert (
            call(sock, "context.snapshot", {})["result"]["point"]["general"]["ext"]
            == {}
        )
        assert selection(invoke) == {"active": "empty", "labels": ["base", "empty"]}
    finally:
        bridge.disconnect()
        sock.close()
        fx.stop()
