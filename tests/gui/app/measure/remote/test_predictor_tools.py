"""Predictor queries over RPC, by a client that does not hold control."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from zcu_tools.gui.session.context_types import EntryRequest

from tests.gui.app.measure._offline_app import offline_controller

from ._form_rpc import FormRpc

COMPLETE = {"model": "fluxonium", "EJ": 5.0, "EC": 1.0, "EL": 0.5}
PARTIAL = {"model": "fluxonium", "EJ": 4.1}
FLUX = {
    "offset": 0.25,
    "period": {"coil": -2.0, "bias": 4.0},
    "unit": {"coil": "A", "bias": "V"},
}
INLINE = {"params": COMPLETE, "flux": FLUX}
VALUES = {"coil": -0.4, "bias": 0.6}  # 0.6 Phi0.
FREQUENCY = 1707.3748654723192


@pytest.fixture
def rpc(qapp, tmp_path: Path) -> Iterator[FormRpc]:
    controller = offline_controller(tmp_path)
    client = FormRpc(controller, mode="readonly")
    yield client
    client.close()
    controller.close()


def _open_entry(rpc: FormRpc) -> Path:
    """Open an entry with a complete and a partial predictor; return their directory."""
    rpc.controller.entry_control.new_entry(EntryRequest("queries"))
    entry = rpc.controller.context_control.get_entry_info()
    assert entry is not None
    directory = entry.result_path / "analysis" / "predictors"
    directory.mkdir(parents=True)
    for name, inputs in (("complete", COMPLETE), ("partial", PARTIAL)):
        document = {
            "format": "zcu.predictor",
            "version": 2,
            "model": inputs["model"],
            "params": {key: value for key, value in inputs.items() if key != "model"},
            "flux": FLUX,
            "source": {"run_id": None, "created_at": None},
        }
        (directory / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


def test_file_and_inline_sources_agree_and_write_nothing(rpc: FormRpc) -> None:
    directory = _open_entry(rpc)
    before = {path.name: path.read_bytes() for path in directory.iterdir()}

    def ask(method: str, **params: object) -> dict[str, Any]:
        reply = rpc.result(method, filename="complete.json", **params)
        assert rpc.result(method, **INLINE, **params) == reply
        return reply

    def predict(**levels: int) -> float:
        return ask("predictor.predict", device_values=VALUES, **levels)["freq_mhz"]

    assert predict() == pytest.approx(FREQUENCY, abs=1e-7)
    assert predict(to_level=2) == pytest.approx(
        FREQUENCY + predict(from_level=1, to_level=2), abs=1e-6
    )
    # The coil is 0.002 A away from the values that give FREQUENCY.
    shifted = {**VALUES, "coil": -0.402}
    reached, clamped = (
        ask("predictor.calibrate", device_values=shifted, frequency_mhz=target)
        for target in (FREQUENCY, -100.0)
    )
    assert reached == {
        "offset_correction": pytest.approx(-0.001, abs=1e-7),
        "frequency_mhz": pytest.approx(FREQUENCY, abs=1e-6),
        "clamped": False,
    }
    assert clamped["clamped"] and clamped["frequency_mhz"] > 0
    assert ask("predictor.info") == {
        "model": "fluxonium",
        "params": {"EJ": 5.0, "EC": 1.0, "EL": 0.5},
        "missing": [],
        "flux": FLUX,
    }
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_partial_sources_report_what_is_missing(rpc: FormRpc) -> None:
    _open_entry(rpc)
    assert rpc.result("predictor.info", params=PARTIAL) == {
        "model": "fluxonium",
        "params": {"EJ": 4.1, "EC": None, "EL": None},
        "missing": ["EC", "EL"],
        "flux": None,
    }
    error = rpc.refusal(
        "predictor.predict", filename="partial.json", device_values=VALUES
    )
    assert error.reason == "missing_predictor_params"
    assert error.data == {"missing": ["EC", "EL"]}


def test_files_come_from_the_open_entry(rpc: FormRpc) -> None:
    assert rpc.result("predictor.list_files") == {"files": []}
    error = rpc.refusal("predictor.info", filename="complete.json")
    assert (error.code, error.reason) == ("precondition_failed", "no_entry")
    _open_entry(rpc)
    files = rpc.result("predictor.list_files")
    assert files == {"files": ["complete.json", "partial.json"]}
    for name, reason in (
        ("gone.json", "predictor_file_unavailable"),
        ("../complete.json", "invalid_predictor_file"),
    ):
        assert rpc.refusal("predictor.info", filename=name).reason == reason


@pytest.mark.parametrize(
    ("change", "reason", "named"),
    [
        ({"params": None}, "source", "exactly one"),
        ({"filename": "complete.json"}, "source", "exactly one"),
        ({"filename": "complete.json", "params": None}, "source", "flux"),
        ({"flux": None}, "flux", "flux"),
        ({"params": {**COMPLETE, "EC": "1"}}, "params", "EC"),
        ({"params": {"EJ": 5.0}}, "params", "model"),
        ({"device_values": {"coil": -0.4}}, "params", "bias"),
        ({"device_values": {**VALUES, "bias": True}}, "params", "bias"),
        ({"device_values": {**VALUES, "bias": float("inf")}}, "params", "bias"),
        ({"from_level": -1}, "params", "level"),
    ],
)
def test_a_bad_query_names_what_is_wrong(
    rpc: FormRpc, change: dict[str, object], reason: str, named: str
) -> None:
    query = {**INLINE, "device_values": VALUES, **change}
    error = rpc.refusal("predictor.predict", **query)
    assert (error.code, error.reason) == (
        "invalid_params",
        f"invalid_predictor_{reason}",
    )
    assert named in str(error)


def test_calibration_needs_flux_and_two_levels(rpc: FormRpc) -> None:
    query = {"params": COMPLETE, "device_values": VALUES, "frequency_mhz": FREQUENCY}
    error = rpc.refusal("predictor.calibrate", **query)
    assert error.reason == "missing_predictor_flux"
    error = rpc.refusal("predictor.calibrate", **query, flux=FLUX, from_level=1)
    assert (error.code, error.reason) == ("invalid_params", "invalid_transition")
