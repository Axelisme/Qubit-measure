"""Saved results over RPC, read by an observer who holds no control."""

from base64 import b64decode
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from tests.gui.app.measure._directory_link import link_directory
from tests.gui.app.measure._offline_app import offline_controller
from tests.gui.app.measure._saved_runs import save_run
from tests.gui.app.measure.remote._helpers import make_view

from ._form_rpc import FormRpc, ImmediateScheduler


@pytest.fixture
def rpc(qapp: QApplication, tmp_path: Path) -> Iterator[FormRpc]:
    """A readonly client over runs A/one and B/two, and B/bare with only a figure."""
    save_run(tmp_path, "A", "one-aaaaaa", figures={"tone%2FQ2.png": b"first"})
    save_run(tmp_path, "B", "two-bbbbbb", point="p2", figures={"plot.png": b"second"})
    figures = tmp_path / "Database/B/runs/bare/figures"
    figures.mkdir(parents=True)
    (figures / "only.png").write_bytes(b"third")
    controller = offline_controller(tmp_path)
    remote = RemoteControlAdapter(
        controller,
        ControlOptions(port=0),
        ImmediateScheduler(),
        render_view=make_view(),
    )
    client = FormRpc(remote, mode="readonly")
    yield client
    remote.on_client_close(client.link, on_owner_thread=True)
    controller.close()
    qapp.processEvents()


def _list(rpc: FormRpc, **params: object) -> dict[str, Any]:
    reply = rpc.call("results.list", params)
    assert reply["ok"], reply
    return reply["result"]


def _refusal(rpc: FormRpc, method: str, **params: object) -> tuple[str, str | None]:
    error = rpc.call(method, params)["error"]
    return error["code"], error.get("reason")


def test_an_observer_lists_runs_newest_first(rpc: FormRpc, tmp_path: Path) -> None:
    assert rpc.call("control.status", {})["result"]["me"] is False
    reply = _list(rpc)
    assert (reply["total"], reply["issues"]) == (3, [])
    run = tmp_path / "Database/A/runs/one-aaaaaa"
    second, first, bare = reply["runs"]
    assert first == {
        "key": "A/one-aaaaaa",
        "entry": "A",
        "run_id": "one-aaaaaa",
        "experiment": "mux/readout",
        "point": "p1",
        "roles": {"qubit": "Q1"},
        "at": "2026-10-21T01:00:00+00:00",
        "run_path": str(run),
        "data_path": str(run / "data.h5"),
        "figures": ["tone%2FQ2.png"],
        "analysis_paths": [str(run / "analysis/analysis.json")],
        "issues": [],
    }
    assert (second["entry"], second["point"]) == ("B", "p2")
    unknown = ("run_id", "experiment", "point", "at", "data_path")
    assert [bare[field] for field in unknown] == [None] * 5
    assert bare["figures"] == ["only.png"]
    save_run(tmp_path, "C", "zzz-cccccc")
    assert _list(rpc)["runs"][0]["entry"] == "C", "Each call looks at the disk again"
    _list(rpc, entry="A")
    assert rpc.call("entry.info", {})["result"]["entry"] is None


@pytest.mark.parametrize(
    ("params", "entries"),
    [
        ({"entry": "A"}, ["A"]),
        ({"entry": "absent"}, []),
        ({"experiment": " UX/read "}, ["B", "A"]),
        ({"search": " Q2 "}, ["B", "A"]),
        ({"search": "q2", "entry": "B"}, ["B"]),
        ({"search": "p2", "experiment": "t1"}, []),
    ],
)
def test_filters_combine(
    rpc: FormRpc, params: dict[str, object], entries: list[str]
) -> None:
    reply = _list(rpc, **params)
    assert [run["entry"] for run in reply["runs"]] == entries
    assert reply["total"] == len(entries)


def test_a_list_is_limited_but_counts_everything(rpc: FormRpc, tmp_path: Path) -> None:
    for number in range(50):
        (tmp_path / f"Database/A/runs/run-{number}").mkdir()
    link_directory(tmp_path / "Database/broken", tmp_path)
    reply = _list(rpc)
    assert (len(reply["runs"]), reply["total"]) == (20, 53)
    [issue] = reply["issues"]
    assert (issue["entry"], issue["path"]) == (
        "broken",
        str(tmp_path / "Database/broken"),
    )
    assert "escapes indexed root" in issue["reason"]
    assert len(_list(rpc, limit=50)["runs"]) == 50
    assert [run["entry"] for run in _list(rpc, limit=1)["runs"]] == ["B"]
    for limit in (0, 51):
        assert _refusal(rpc, "results.list", limit=limit)[0] == "invalid_params"
    for entry in ("../A", ""):
        assert _refusal(rpc, "results.list", entry=entry)[0] == "invalid_params"


def test_a_figure_is_read_from_its_own_entry(
    rpc: FormRpc, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Path] = []
    open_file = h5py.File

    def record(path: Path, mode: str) -> h5py.File:
        opened.append(path)
        return open_file(path, mode)

    monkeypatch.setattr(h5py, "File", record)
    for key, figure, content in (
        ("A/one-aaaaaa", "tone%2FQ2.png", b"first"),
        ("B/bare", "only.png", b"third"),
    ):
        opened.clear()
        reply = rpc.call("results.figure", {"run_key": key, "figure": figure})["result"]
        assert reply["mime_type"] == "image/png"
        assert b64decode(reply["png_b64"], validate=True) == content
        assert opened and {path.parts[-4] for path in opened} == {key[0]}


def test_each_figure_refusal_has_its_own_reason(
    rpc: FormRpc, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, figure, reason in (
        ("missing", "only.png", "unknown_result_run"),
        ("../B/bare", "only.png", "unknown_result_run"),
        ("B/absent", "only.png", "unknown_result_run"),
        ("B/bare", "../data.h5", "unknown_result_figure"),
    ):
        refused = _refusal(rpc, "results.figure", run_key=key, figure=figure)
        assert refused == ("invalid_params", reason), key
    with pytest.raises(RemoteError) as malformed:
        rpc.call("results.figure", {"run_key": "B/bare"})
    assert malformed.value.code == ErrorCode.INVALID_PARAMS

    def deny(path: Path) -> bytes:
        raise PermissionError(f"cannot read {path.name}")

    monkeypatch.setattr(Path, "read_bytes", deny)
    error = rpc.call("results.figure", {"run_key": "B/bare", "figure": "only.png"})
    assert error["error"]["code"] == "controller_error"
    assert error["error"]["message"] == "cannot read only.png"
