"""Which parameters, library and devices an open tab uses, and when they change."""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.format_version import YamlMap, YamlValue
from zcu_tools.gui.app.measure.registry import RegisteredAdapter
from zcu_tools.gui.remote import framing
from zcu_tools.resources.entry import component_registry

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._live_form import LiveBiasAdapter, other_hardware_operation
from tests.gui.app.measure._record_support import require_target
from tests.resources.entry.fakes import Driver

from ._point_application import PointAdapter, PointApplication

UPDATES = ["tab.refresh_sources", "tab.reset_cfg"]


class LibraryDriver(Driver):
    module: dict[str, str]


@pytest.fixture
def application_adapters() -> dict[str, RegisteredAdapter]:
    return {"pointed": PointAdapter, "live": LiveBiasAdapter}


@dataclass
class Tab:
    """One open tab, read and updated over RPC."""

    app: PointApplication
    id: str

    def draft(self) -> dict[str, object]:
        target = {"kind": "tab", "tab_id": self.id}
        return self.app.result("draft.read", {"target": target})

    def set_gain(self, value: object) -> None:
        target = {"kind": "tab", "tab_id": self.id}
        ops = [{"path": ["gain"], "value": value}]
        self.app.result("draft.edit", {"target": target, "ops": ops})

    def update(self, method: str) -> dict[str, object]:
        return self.app.result(method, {"tab_id": self.id})

    def read(self, *paths: str, modules: tuple[str, ...] = ()) -> dict[str, object]:
        params = {"tab_id": self.id, "paths": paths, "module_refs": modules}
        return self.app.result("tab.parameter_read", params)


def open_tab(app: PointApplication, adapter: str) -> Tab:
    tab_id = app.result("tab.new", {"adapter_name": adapter})["tab_id"]
    assert isinstance(tab_id, str)
    return Tab(app, tab_id)


def gain(draft: dict[str, object]) -> object:
    rows = draft["values"]
    assert isinstance(rows, list)
    return {tuple(row["path"]): row["value"] for row in rows}.get(("gain",))


@pytest.fixture
def tab(application: PointApplication) -> Iterator[Tab]:
    """A tab whose gain follows $qubit.rate, with the alias on Q1 (10) and not Q2 (20)."""
    component_registry.register("fake/drive/library", LibraryDriver)
    application.open_entry()
    application.result("point.new", {"label": "base"})
    context = application.controller.context_control
    for name, rate in (("Q1", 10.0), ("Q2", 20.0)):
        module: YamlValue = {"pi": f"{name}.pi", "gone": "Q1.gone"}
        values: YamlMap = {"rate": rate, "module": module}
        context.add_component(name, "fake/drive/library", values, point="base")
    context.set_module(
        require_target(capture_focus(context)),
        "Q2.pi",
        PulseSpec(
            ch=0, nqz=1, freq=1.0, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
        ),
    )
    context.apply_aliases({"qubit": "Q1"}, point="base")
    opened = open_tab(application, "pointed")
    opened.set_gain({"expr": "$qubit.rate / 100"})
    yield opened
    application.controller.tab_control.close_tab(opened.id)
    component_registry.unregister("fake/drive/library")


@pytest.mark.parametrize("method", UPDATES)
def test_open_tab_keeps_its_sources_until_it_is_updated(tab: Tab, method: str) -> None:
    context = tab.app.controller.context_control
    [file] = [f for f in context.get_file_revisions() if f.document == "aliases"]
    file.path.write_text(file.path.read_text().replace("Q1", "Q2"))
    reload = {"path": str(file.path), "expected_revision": file.revision}
    tab.app.result("context.reload", reload)
    context.set_parameter(require_target(capture_focus(context)), "Q2.rate", 25.0)
    before = tab.draft()
    assert gain(before) == 0.1
    assert tab.read("$qubit.rate")["values"] == {"$qubit.rate": 10.0}

    updated = tab.update(method)

    draft = tab.draft()
    assert updated == {key: draft[key] for key in ("input", "values", "errors")}
    assert tab.read("$qubit.rate")["values"] == {"$qubit.rate": 25.0}
    if method == "tab.refresh_sources":
        assert (draft["input"], gain(draft)) == (before["input"], 0.25)
    else:
        assert isinstance(draft["input"], dict) and draft["input"]["gain"] == 0.1


def test_update_whose_reply_is_too_large_still_took_effect(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    tab.app.controller.context_control.apply_aliases({"qubit": "Q2"}, point="base")
    with monkeypatch.context() as small_frames:
        small_frames.setattr(framing, "MAX_LINE_BYTES", 400)
        error = tab.app.refusal("tab.refresh_sources", {"tab_id": tab.id})
    assert error["reason"] == "response_encoding_failed"
    assert "may have executed" in str(error["message"])
    assert gain(tab.draft()) == 0.2


def test_parameter_read_answers_from_the_tab_and_changes_nothing(tab: Tab) -> None:
    before = tab.draft()
    assert tab.read(
        "$qubit.rate",
        "Q2.rate",
        "$qubit.energy_a",
        "Q2.not_supplied",
        modules=("Q2.pi", "Q2.module.pi", "$qubit.module.gone", "Q2.other"),
    ) == {
        "values": {"$qubit.rate": 10.0, "Q2.rate": 20.0, "$qubit.energy_a": None},
        "modules": {
            "Q2.pi": "Q2.pi",
            "Q2.module.pi": "Q2.pi",
            "$qubit.module.gone": None,
            "Q2.other": None,
        },
    }
    assert tab.draft() == before


def test_parameter_read_refuses_what_it_cannot_look_up(tab: Tab) -> None:
    good: dict[str, object] = {"tab_id": tab.id, "paths": [], "module_refs": []}
    for field in ("paths", "module_refs"):
        for bad in ("Q1.rate", [""], ["  "], [False], [12]):
            error = tab.app.refusal("tab.parameter_read", good | {field: bad})
            assert error["code"] == "invalid_params", (field, bad)
            assert field in str(error["message"])
    unbound = tab.app.refusal("tab.parameter_read", good | {"paths": ["$other.rate"]})
    assert "$other" in str(unbound["message"])


def test_tab_opened_without_an_entry_has_no_sources_until_it_is_updated(
    application: PointApplication,
) -> None:
    tab = open_tab(application, "pointed")
    application.open_entry()
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)

    assert tab.read() == {"values": {}, "modules": {}}
    params = {"tab_id": tab.id, "paths": ["Q1.rate"], "module_refs": []}
    error = application.refusal("tab.parameter_read", params)
    assert error["code"] == "precondition_failed"

    tab.update("tab.refresh_sources")
    assert tab.read("Q1.rate")["values"] == {"Q1.rate": 10.0}


@pytest.mark.parametrize("method", UPDATES)
def test_busy_tab_or_lost_control_keeps_the_old_sources(tab: Tab, method: str) -> None:
    tab.app.controller.context_control.apply_aliases({"qubit": "Q2"}, point="base")
    before = tab.draft()
    tab.app.state.set_tab_running(tab.id, running=True)
    busy = tab.app.refusal(method, {"tab_id": tab.id})
    assert (busy["code"], busy["reason"]) == ("precondition_failed", "mutation_blocked")
    tab.app.state.set_tab_running(tab.id, running=False)
    tab.app.result("control.release", {})
    assert tab.app.refusal(method, {"tab_id": tab.id})["reason"] == "not_holder"
    assert tab.draft() == before


@pytest.fixture
def live(application: PointApplication) -> Iterator[tuple[Tab, SnapshotDevice]]:
    """A tab whose sweep starts at the bias device's value, 0.75 since it opened."""
    devices = application.controller.session_services.device
    bias = SnapshotDevice()
    devices.register_device("bias", bias)
    tab = open_tab(application, "live")
    bias.value = 0.75
    tab.set_gain(0.75)
    yield tab, bias
    application.controller.tab_control.close_tab(tab.id)
    devices.close_all_devices()


def test_update_reads_the_devices_again(live: tuple[Tab, SnapshotDevice]) -> None:
    tab, bias = live
    before = tab.draft()
    assert before["errors"], "0.75 is not a legal gain for the old device value"

    refreshed = tab.update("tab.refresh_sources")
    assert (refreshed["input"], refreshed["errors"]) == (before["input"], [])

    bias.value = 0.5
    given = tab.update("tab.reset_cfg")["input"]
    assert isinstance(given, dict)
    assert (given["sweep"]["start"], given["gain"]) == (0.5, 0.1)


@pytest.mark.parametrize("method", UPDATES)
def test_update_that_cannot_read_the_devices_says_why_and_changes_nothing(
    live: tuple[Tab, SnapshotDevice], method: str
) -> None:
    tab, bias = live
    before = tab.draft()
    runner = tab.app.controller.session_services.runner
    with runner.inline(other_hardware_operation("device")):
        busy = tab.app.refusal(method, {"tab_id": tab.id})
    bias.read_failure = OSError("synthetic timeout")
    failed = tab.app.refusal(method, {"tab_id": tab.id})

    for error, reason, message in (
        (busy, "device_busy", "other"),
        (failed, "device_read_failed", "synthetic timeout"),
    ):
        assert (error["code"], error["reason"]) == ("precondition_failed", reason)
        assert message in str(error["message"])
    assert tab.draft() == before
