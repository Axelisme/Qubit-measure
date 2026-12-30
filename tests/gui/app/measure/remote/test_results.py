"""Project-wide saved results through readonly, in-process RPC dispatch."""

from base64 import b64decode
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import pytest
from pydantic import TypeAdapter
from zcu_tools.datafile import Container, ContainerAttrs, JsonObject, save
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.remote.rpc_endpoint import ClientLink
from zcu_tools.gui.remote.wire import Request
from zcu_tools.gui.session.context_types import EntryRequest
from zcu_tools.resources.entry import ResultEntry

from tests.gui.app.measure._load_support import historical_metadata
from tests.gui.app.measure.remote._helpers import make_view

from ._form_rpc import ImmediateScheduler

_JSON = TypeAdapter(JsonObject)
_ROWS = TypeAdapter(list[dict[str, object]])
_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


@dataclass
class ResultsRpc:
    """Drive the real request/reply contract as a readonly observer, without sockets."""

    controller: Controller
    remote: RemoteControlAdapter
    link: ClientLink

    def call(self, method: str, params: dict[str, object]) -> JsonObject:
        self.remote.route(self.link, Request("results-test", method, params))
        return _JSON.validate_json(self.link.outbound.get(timeout=2.0))

    def result(self, method: str, params: dict[str, object]) -> JsonObject:
        reply = self.call(method, params)
        assert reply["ok"] is True, reply
        return _JSON.validate_python(reply["result"], strict=True)

    def runs(self, **params: object) -> list[dict[str, object]]:
        return _ROWS.validate_python(
            self.result("results.list", params)["runs"], strict=True
        )

    def error(self, method: str, params: dict[str, object]) -> JsonObject:
        reply = self.call(method, params)
        assert reply["ok"] is False, reply
        return _JSON.validate_python(reply["error"], strict=True)


@pytest.fixture
def results_rpc(qapp, tmp_path: Path) -> Iterator[ResultsRpc]:
    state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
    controller = Controller(
        state, Registry(), None, BaseEventBus(), project_root=str(tmp_path)
    )
    remote = RemoteControlAdapter(
        controller,
        ControlOptions(port=0, app_slug=""),
        ImmediateScheduler(),
        render_view=make_view(),
    )
    link = ClientLink("results-observer", token_required=False)
    remote.on_client_open(link)
    rpc = ResultsRpc(controller, remote, link)
    rpc.result("control.connect", {"label": "results-reader", "mode": "readonly"})
    try:
        yield rpc
    finally:
        remote.on_client_close(link, on_owner_thread=True)
        controller.close()
        qapp.processEvents()


def _native_run(root: Path, entry: str, point: str, run_id: str) -> Path:
    run = root / "Database" / entry / "runs" / f"mux_scan_{run_id}"
    (run / "figures").mkdir(parents=True)
    (run / "figures" / "tone%2FQ2.png").write_bytes(_PNG)
    (run / "analysis").mkdir()
    (run / "analysis" / "primary.json").write_text(
        '{"summary":{"tones":[{"name":"Q2","frequency":4.2}]}}', encoding="utf-8"
    )
    metadata = historical_metadata()
    metadata = metadata.model_copy(
        update={
            "run_id": run_id,
            "experiment": "mux/scan",
            "snapshot": replace(
                metadata.snapshot,
                point=point,
                roles={"qubit": "Q1"},
            ),
        }
    )
    save(
        run / "data.h5",
        Container(
            vars={},
            docs={
                "metadata": _JSON.validate_python(metadata.model_dump(mode="json")),
                "cfg": {
                    "values": {"tones": [{"name": "Q1"}, {"name": "Q2"}]},
                    "cfg_type": "SyntheticMuxCfg",
                    "schema_version": "1.0",
                },
            },
            groups={},
            attrs=ContainerAttrs("4.0", "results-rpc-test", None, {}),
        ),
    )
    return run


@pytest.fixture
def saved_runs(tmp_path: Path) -> tuple[Path, Path, Path]:
    ResultEntry.create(
        "A", result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )
    first = _native_run(tmp_path, "A", "p1", "20261008T000000Z-aaaaaa")
    second = _native_run(tmp_path, "B", "p2", "20261008T000000Z-bbbbbb")
    orphan = tmp_path / "Database" / "B" / "runs" / "figures-only"
    (orphan / "figures").mkdir(parents=True)
    (orphan / "figures" / "overview.png").write_bytes(_PNG)
    return first, second, orphan


def test_empty_project_results_are_readable_without_entry_or_control(
    results_rpc: ResultsRpc,
) -> None:
    assert results_rpc.result("entry.info", {})["entry"] is None
    assert results_rpc.result("results.list", {}) == {
        "total": 0,
        "runs": [],
        "issues": [],
    }
    assert results_rpc.result("control.status", {})["me"] is False


def test_results_list_projects_native_runs_and_saved_artifact_selectors(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path]
) -> None:
    first, second, orphan = saved_runs
    rows = results_rpc.runs()
    assert len(rows) == 3
    expected_keys = {
        "key",
        "entry",
        "run_id",
        "experiment",
        "point",
        "roles",
        "at",
        "run_path",
        "data_path",
        "figures",
        "analysis_paths",
        "issues",
    }
    for row in rows:
        assert row.keys() == expected_keys
    by_path = {row["run_path"]: row for row in rows}
    native = by_path[str(first)]
    assert native["entry"] == "A"
    assert native["run_id"] == "20261008T000000Z-aaaaaa"
    assert native["experiment"] == "mux/scan"
    assert native["point"] == "p1"
    assert native["roles"] == {"qubit": "Q1"}
    assert native["at"] == "2026-10-08T00:00:00+00:00"
    assert native["data_path"] == str(first / "data.h5")
    assert native["figures"] == ["tone%2FQ2.png"]
    assert native["analysis_paths"] == [str(first / "analysis" / "primary.json")]
    assert native["issues"] == []
    assert by_path[str(second)]["entry"] == "B"
    assert by_path[str(second)]["point"] == "p2"
    unknown = by_path[str(orphan)]
    assert unknown["run_id"] is None
    assert unknown["experiment"] is None
    assert unknown["at"] is None
    assert unknown["data_path"] is None
    assert unknown["figures"] == ["overview.png"]


@pytest.mark.parametrize(
    ("params", "run_ids"),
    [
        ({"entry": "A"}, ["20261008T000000Z-aaaaaa"]),
        ({"entry": "absent"}, []),
        # Substring of the name, ignoring case. A run without metadata has no name.
        (
            {"experiment": " UX/sc "},
            ["20261008T000000Z-bbbbbb", "20261008T000000Z-aaaaaa"],
        ),
        ({"experiment": "scan_"}, []),
        # Q2 is only a tone in cfg and analysis, never a role.
        ({"search": " Q2 "}, ["20261008T000000Z-bbbbbb", "20261008T000000Z-aaaaaa"]),
        ({"search": "q2", "entry": "B"}, ["20261008T000000Z-bbbbbb"]),
        ({"search": "nowhere"}, []),
    ],
)
def test_results_list_returns_only_runs_that_match_every_filter(
    results_rpc: ResultsRpc,
    saved_runs: tuple[Path, Path, Path],
    params: dict[str, object],
    run_ids: list[str],
) -> None:
    reply = results_rpc.result("results.list", params)
    rows = _ROWS.validate_python(reply["runs"], strict=True)
    assert [row["run_id"] for row in rows] == run_ids
    assert reply["total"] == len(run_ids)


def test_results_list_limits_to_the_newest_runs_and_counts_all(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    newest = "20261009T000000Z-000000"
    _native_run(tmp_path, "A", "p1", newest)

    # Newest first across entries; the run without a run_id comes last.
    assert [row["run_id"] for row in results_rpc.runs()] == [
        newest,
        "20261008T000000Z-bbbbbb",
        "20261008T000000Z-aaaaaa",
        None,
    ]
    reply = results_rpc.result("results.list", {"limit": 1})
    rows = _ROWS.validate_python(reply["runs"], strict=True)
    assert [row["run_id"] for row in rows] == [newest]
    assert reply["total"] == 4


def test_results_list_returns_twenty_runs_unless_asked_for_up_to_fifty(
    results_rpc: ResultsRpc, tmp_path: Path
) -> None:
    for number in range(51):
        figures = tmp_path / "Database" / "A" / "runs" / f"run-{number}" / "figures"
        figures.mkdir(parents=True)
    assert len(results_rpc.runs()) == 20
    reply = results_rpc.result("results.list", {"limit": 50})
    assert len(_ROWS.validate_python(reply["runs"], strict=True)) == 50
    assert reply["total"] == 51


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": 51}, {"entry": "../A"}, {"entry": ""}]
)
def test_results_list_rejects_limits_and_entries_outside_the_contract(
    results_rpc: ResultsRpc,
    saved_runs: tuple[Path, Path, Path],
    params: dict[str, object],
) -> None:
    assert results_rpc.error("results.list", params)["code"] == "invalid_params"


def test_results_list_reports_unenumerable_entries_with_healthy_runs(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    source = tmp_path / "Database" / "A" / "runs"
    moved = tmp_path / "detached"
    source.rename(moved)
    source.symlink_to(moved, target_is_directory=True)

    reply = results_rpc.result("results.list", {})

    rows = _ROWS.validate_python(reply["runs"], strict=True)
    assert len(rows) == 2
    assert all(row["entry"] == "B" for row in rows)
    issues = _ROWS.validate_python(reply["issues"], strict=True)
    assert len(issues) == 1
    assert issues[0]["entry"] == "A"
    assert issues[0]["path"] == str(source)
    assert "escapes" in str(issues[0]["reason"])


def test_results_list_refreshes_disk_without_switching_opened_entry(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    results_rpc.controller.entry_control.open_entry(EntryRequest("A"))
    before = results_rpc.result("entry.info", {})
    assert len(results_rpc.runs()) == 3
    _native_run(tmp_path, "C", "p3", "20261008T000000Z-cccccc")
    assert len(results_rpc.runs()) == 4
    assert results_rpc.result("entry.info", {}) == before


@pytest.mark.parametrize("run_number", [0, 1, 2])
def test_results_figure_reads_exact_indexed_png_for_known_or_unknown_history(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], run_number: int
) -> None:
    row = next(
        row
        for row in results_rpc.runs()
        if row["run_path"] == str(saved_runs[run_number])
    )
    selectors = row["figures"]
    assert isinstance(selectors, list)
    reply = results_rpc.result(
        "results.figure", {"run_key": row["key"], "figure": selectors[0]}
    )
    assert reply["mime_type"] == "image/png"
    assert isinstance(reply["png_b64"], str)
    assert b64decode(reply["png_b64"], validate=True) == _PNG


@pytest.mark.parametrize("key", ["missing", "../../outside", "/etc/passwd"])
def test_results_figure_rejects_unknown_or_path_like_run_keys(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], key: str
) -> None:
    error = results_rpc.error(
        "results.figure", {"run_key": key, "figure": "overview.png"}
    )
    assert (error["code"], error["reason"]) == ("invalid_params", "unknown_result_run")


@pytest.mark.parametrize("figure", ["missing.png", "../data.h5", "/etc/passwd"])
def test_results_figure_rejects_nonindexed_selectors(
    results_rpc: ResultsRpc, saved_runs: tuple[Path, Path, Path], figure: str
) -> None:
    row = results_rpc.runs()[0]
    error = results_rpc.error(
        "results.figure", {"run_key": row["key"], "figure": figure}
    )
    assert (error["code"], error["reason"]) == (
        "invalid_params",
        "unknown_result_figure",
    )


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"run_key": "key"},
        {"run_key": 17, "figure": "one.png"},
        {"run_key": "key", "figure": []},
    ],
)
def test_results_figure_rejects_malformed_requests(
    results_rpc: ResultsRpc, params: dict[str, object]
) -> None:
    with pytest.raises(RemoteError) as caught:
        results_rpc.remote.route(
            results_rpc.link, Request("results-test", "results.figure", params)
        )
    assert caught.value.code == ErrorCode.INVALID_PARAMS


def test_results_figure_reads_only_the_entry_that_holds_it(
    results_rpc: ResultsRpc,
    saved_runs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = results_rpc.runs()
    row = next(row for row in rows if row["figures"] == ["overview.png"])
    assert len({run["entry"] for run in rows}) > 1
    opened: list[Path] = []
    open_file = h5py.File

    def record(path: Path, mode: str) -> h5py.File:
        opened.append(Path(path))
        return open_file(path, mode)

    monkeypatch.setattr(h5py, "File", record)
    results_rpc.result(
        "results.figure", {"run_key": row["key"], "figure": "overview.png"}
    )
    database = results_rpc.controller.get_project_root()
    entries = {
        path.relative_to(Path(database) / "Database").parts[0] for path in opened
    }
    assert entries <= {row["entry"]}


def test_results_figure_preserves_unexpected_file_read_failure(
    results_rpc: ResultsRpc,
    saved_runs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = next(
        row for row in results_rpc.runs() if row["run_path"] == str(saved_runs[2])
    )
    original = Path.read_bytes

    def read_bytes(path: Path) -> bytes:
        if path.name == "overview.png":
            raise PermissionError("saved PNG cannot be read")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    error = results_rpc.error(
        "results.figure", {"run_key": row["key"], "figure": "overview.png"}
    )
    assert error["code"] == "controller_error"
    assert error["message"] == "saved PNG cannot be read"
