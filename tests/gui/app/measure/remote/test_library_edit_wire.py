"""context.ml_edit writes library entries through the shared Form over the socket."""

from pathlib import Path
from typing import Any

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec

from tests.gui._context_reads import capture_focus
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._record_support import require_target
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._helpers import Fixture, call, open_client

PULSE = "Q1.pulses.pi"
WAVEFORM = "Q1.waveforms.seed"


@pytest.fixture()
def library_socket(qapp, tmp_path: Path):
    before = registry_state()
    fx = None
    sock = None
    try:
        register_fakes()
        installed = registry_state()
        fx = Fixture(active_label="ctx001", project_root=str(tmp_path))
        control = fx.ctrl.context_control
        control.add_component(
            "Q1", "fake/drive/a", {}, point=control.current_point_label()
        )
        parameters = capture_focus(control)
        control.set_waveform(
            require_target(parameters), WAVEFORM, ConstWaveformCfg(length=0.1)
        )
        control.set_module(
            require_target(parameters),
            PULSE,
            PulseSpec(
                ch=0,
                nqz=1,
                freq=100.0,
                gain=0.2,
                waveform=WAVEFORM,
                metadata={"fidelity": 0.8, "note": "prior run"},
            ),
        )
        fx.start()
        sock = open_client(fx.service.port)
        yield fx, sock
        assert registry_state() == installed
    finally:
        try:
            if sock is not None:
                sock.close()
            if fx is not None:
                closed = False

                def on_closed() -> None:
                    nonlocal closed
                    closed = True

                fx.ctrl.begin_shutdown(on_closed)
                # begin_shutdown() schedules the terminal owner notification.
                qt_until(lambda: closed, label="library fixture shutdown")
                fx.stop()
                qapp.processEvents()
        finally:
            restore_registry(before)


def ml_edit(
    sock, kind: str, name: str, edits: list[dict[str, object]], **extra
) -> dict[str, Any]:
    params = {"kind": kind, "name": name, "edits": edits, **extra}
    return call(sock, "context.ml_edit", params)


def test_ml_edit_writes_path_array_edits_and_evaluated_expressions(
    library_socket,
) -> None:
    fx, sock = library_socket
    reply = ml_edit(
        sock,
        "module",
        PULSE,
        [
            {"path": ["gain"], "value": {"expr": "0.25 + 0.5"}},
            {"path": ["freq"], "value": 120.0},
        ],
    )
    assert reply["ok"] is True, reply
    assert reply["result"] == {"valid": True, "errors": []}
    written = capture_focus(fx.ctrl.context_control).library.module_spec(PULSE)
    assert isinstance(written, PulseSpec)
    assert (written.gain, written.freq, written.waveform) == (0.75, 120.0, WAVEFORM)


def test_ml_edit_sets_one_metadata_key_with_form_edits(library_socket) -> None:
    fx, sock = library_socket
    reply = ml_edit(
        sock,
        "module",
        PULSE,
        [
            {"path": ["metadata", "fidelity"], "value": 0.99},
            {"path": ["gain"], "value": 0.4},
        ],
    )
    assert reply["ok"] is True, reply
    assert reply["result"] == {"valid": True, "errors": []}
    written = capture_focus(fx.ctrl.context_control).library.module_spec(PULSE)
    assert isinstance(written, PulseSpec)
    assert written.gain == 0.4
    assert written.metadata == {"fidelity": 0.99, "note": "prior run"}


def test_ml_edit_replaces_complete_metadata_with_literal_json(library_socket) -> None:
    fx, sock = library_socket
    replacement = {
        "__kind": "calibration",
        "result": {"expr": "not code", "ci": [0.9, None]},
    }
    reply = ml_edit(
        sock, "module", PULSE, [{"path": ["metadata"], "value": replacement}]
    )
    assert reply["ok"] is True, reply
    assert reply["result"] == {"valid": True, "errors": []}
    written = capture_focus(fx.ctrl.context_control).library.module_spec(PULSE)
    assert written.metadata == replacement


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        (
            [
                {"path": ["freq"], "value": 130.0},
                {"path": ["metadata", "nested", "key"], "value": 0},
                {"path": ["metadata", "fit"], "value": [float("inf")]},
            ],
            {
                ("metadata", "nested", "key"): "expected",
                ("metadata", "fit"): "finite number",
            },
        ),
        (
            [
                {"path": ["metadata", "fidelity"], "value": 0.99},
                {"path": ["missing"], "value": 1},
            ],
            {("missing",): "Unknown form field"},
        ),
        (
            [
                {"path": ["gain"], "value": "bad"},
                {"path": ["metadata"], "value": []},
            ],
            {("gain",): "", ("metadata",): "mapping"},
        ),
        (
            [
                {"path": ["freq"], "value": 130.0},
                {"path": ["metadata", ""], "value": "bad"},
            ],
            {("metadata", ""): "nonempty string key"},
        ),
    ],
    ids=["metadata-paths-and-values", "form-path", "both-invalid", "empty-key"],
)
def test_ml_edit_batch_errors_name_paths_and_leave_library_unchanged(
    library_socket, edits, expected
) -> None:
    fx, sock = library_socket
    control = fx.ctrl.context_control
    before = capture_focus(control).library.document()
    reply = ml_edit(sock, "module", PULSE, edits)
    assert reply["ok"] is True, reply
    assert reply["result"]["valid"] is False
    errors = {
        tuple(error["path"]): error["message"] for error in reply["result"]["errors"]
    }
    assert errors.keys() == expected.keys()
    for path, reason in expected.items():
        assert errors[path] and reason in errors[path]
    assert capture_focus(control).library.document() == before


@pytest.mark.parametrize(
    ("paths", "reason"),
    [
        ([["metadata", None]], "path segments"),
        ([["metadata", "fidelity"]] * 2, "duplicate edit path"),
    ],
    ids=["null-segment", "duplicate-path"],
)
def test_ml_edit_malformed_metadata_batch_names_the_path_without_writing(
    library_socket, paths: list[list[str | None]], reason: str
) -> None:
    fx, sock = library_socket
    control = fx.ctrl.context_control
    before = capture_focus(control).library.document()
    edits: list[dict[str, object]] = [{"path": ["gain"], "value": 0.4}]
    edits.extend({"path": path, "value": 0.99} for path in paths)
    reply = ml_edit(sock, "module", PULSE, edits)
    assert capture_focus(control).library.document() == before
    assert reply["ok"] is False, reply
    error = reply["error"]
    assert error["code"] == "invalid_params"
    rows = error.get("data", {}).get("errors", [])
    assert [row["path"] for row in rows] == [paths[-1]]
    assert reason in rows[0]["message"]


def test_ml_edit_invalid_field_leaves_library_unchanged_and_names_its_path(
    library_socket,
) -> None:
    fx, sock = library_socket
    before = capture_focus(fx.ctrl.context_control).library.document()
    reply = ml_edit(
        sock,
        "module",
        PULSE,
        [
            {"path": ["freq"], "value": 130.0},
            {"path": ["gain"], "value": "bad"},
        ],
    )
    assert reply["ok"] is True, reply
    assert reply["result"]["valid"] is False
    assert [error["path"] for error in reply["result"]["errors"]] == [["gain"]]
    assert all(error["message"] for error in reply["result"]["errors"])
    assert capture_focus(fx.ctrl.context_control).library.document() == before


def test_ml_edit_unknown_path_is_rejected_without_a_partial_write(
    library_socket,
) -> None:
    fx, sock = library_socket
    before = capture_focus(fx.ctrl.context_control).library.document()
    reply = ml_edit(
        sock,
        "waveform",
        WAVEFORM,
        [
            {"path": ["length"], "value": 0.5},
            {"path": ["missing"], "value": 1.0},
        ],
    )
    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_params"
    assert reply["error"]["reason"] == "form_errors"
    assert "missing" in reply["error"]["message"]
    assert capture_focus(fx.ctrl.context_control).library.document() == before


def test_ml_edit_save_as_creates_a_new_entry_and_keeps_the_source(
    library_socket,
) -> None:
    fx, sock = library_socket
    reply = ml_edit(
        sock,
        "waveform",
        WAVEFORM,
        [{"path": ["length"], "value": 0.25}],
        save_as="Q1.waveforms.copy",
    )
    assert reply["ok"] is True, reply
    assert reply["result"] == {"valid": True, "errors": []}
    library = capture_focus(fx.ctrl.context_control).library
    assert library.waveform_spec("Q1.waveforms.copy").length == 0.25
    assert library.waveform_spec(WAVEFORM).length == 0.1


def test_ml_edit_save_as_rejects_an_existing_name(library_socket) -> None:
    fx, sock = library_socket
    before = capture_focus(fx.ctrl.context_control).library.document()
    reply = ml_edit(
        sock,
        "waveform",
        WAVEFORM,
        [{"path": ["length"], "value": 0.5}],
        save_as=WAVEFORM,
    )
    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_params"
    assert "already exists" in reply["error"]["message"]
    assert capture_focus(fx.ctrl.context_control).library.document() == before
