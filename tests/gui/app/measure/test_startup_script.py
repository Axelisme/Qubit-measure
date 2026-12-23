"""Startup scripts cross public owner facets and retain successful work on failure."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from qtpy.QtWidgets import QPushButton
from zcu_tools.device import FakeDevice, FakeDeviceInfo
from zcu_tools.gui import launcher
from zcu_tools.gui.app.measure.app import MeasureGuiBehavior
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.resources.entry import ResultEntry, component_registry

from tests._lab import synthetic_lab
from tests.gui._context_reads import capture_focus, inspect_focus
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._components import QubitSchema
from tests.gui.app.measure._history_form_support import history_controller
from tests.gui.app.measure._load_support import write_native_file
from tests.gui.app.measure._synthetic import SampleAdapter
from tests.program._profiles import load_soccfg
from tests.resources.entry.fakes import registry_state, restore_registry


class ClosingDevice(FakeDevice):
    info_model = FakeDeviceInfo

    calls: list[str]

    def close(self) -> None:
        self.calls.append("hardware")
        super().close()


class StartupProbe(ModuleType):
    calls: list[str]
    started: threading.Event
    release: threading.Event
    worker_ids: list[int]
    driver: ClosingDevice
    soccfg: object
    tab: str
    connection_threads: list[int]


@pytest.fixture
def startup_app(qapp, tmp_path, monkeypatch):
    registry = Registry()
    registry.register("sample", SampleAdapter)
    previous_hook = sys.excepthook
    behavior = MeasureGuiBehavior(
        synthetic_lab(registry), clean=True, project_root=str(tmp_path)
    )
    assembly = behavior.assemble(None)
    behavior.before_show(assembly)
    ctrl = assembly.controller
    window = assembly.window
    assert isinstance(ctrl, Controller) and isinstance(window, MainWindow)
    probe = StartupProbe("startup_probe")
    probe.calls = []
    probe.started = threading.Event()
    probe.release = threading.Event()
    probe.worker_ids = []
    probe.connection_threads = []
    probe.driver = ClosingDevice(fast_mode=True)
    probe.driver.calls = probe.calls
    probe.soccfg = load_soccfg()
    monkeypatch.setitem(sys.modules, "startup_probe", probe)
    ctrl.entry_control.new_entry(EntryRequest("synthetic"))
    ctrl.entry_control.new_point(PointCreateRequest("first", "", CommandOrigin("gui")))
    try:
        yield behavior, assembly, ctrl, window, probe
    finally:
        probe.release.set()
        behavior.close(assembly)
        sys.excepthook = previous_hook
        qapp.processEvents()


def write_script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "startup.py"
    path.write_text(
        "import startup_probe as p\nimport threading\n\ndef startup(ctx):\n" + body,
        encoding="utf-8",
    )
    return path


def run_script(ctrl: Controller, path: Path) -> None:
    """Run a synthetic script and surface its public assertions at the runner seam."""
    token = ctrl.start_startup(path)
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="synthetic facet script",
    )
    outcome = ctrl.operation_control.operation_outcome(token)
    assert outcome is not None and outcome.status == "finished", outcome


def run_default_startup(
    ctrl: Controller, tmp_path: Path, saved: Mapping[str, object], *, then: str = ""
) -> Path:
    """Run the default script on saved session content and return its session file.

    then is an optional script body run after it, indented by four spaces.
    """
    cache = tmp_path / "startup-cache"
    cache.mkdir()
    path = cache / "measure-session.json"
    path.write_text(json.dumps({"version": 1, **saved}), encoding="utf-8")
    script = tmp_path / "default_startup.py"
    script.write_text(
        "from dataclasses import replace\n"
        "from pathlib import Path\n"
        "from zcu_tools.gui.app.measure import default_startup\n\n"
        "def startup(ctx):\n"
        f"    cache_root = Path({str(cache)!r})\n"
        f"    default_startup.startup(replace(ctx, cache_root=cache_root))\n{then}",
        encoding="utf-8",
    )
    run_script(ctrl, script)
    return path


def sample_tab(gain: float) -> dict[str, str]:
    """One saved sample tab whose only authored value is gain."""
    data = {"data": {"gain": gain}, "selections": []}
    return {"adapter": "sample", "input": json.dumps(data)}


def saved_gains(session: Mapping[str, object]) -> list[object]:
    """Read the gain of each tab in a saved session, in order."""
    tabs = session["tabs"]
    assert isinstance(tabs, list)
    return [json.loads(tab["input"])["data"]["gain"] for tab in tabs]


def test_script_selection_uses_only_default_custom_or_clean(tmp_path):
    default = tmp_path / "default.py"
    custom = tmp_path / "custom.py"
    assert (
        launcher.select_startup_script(clean=False, script=None, default_script=default)
        == default
    )
    assert (
        launcher.select_startup_script(
            clean=False, script=custom, default_script=default
        )
        == custom
    )
    assert (
        launcher.select_startup_script(clean=True, script=None, default_script=default)
        is None
    )
    with pytest.raises(ValueError, match="--clean.*--script"):
        launcher.select_startup_script(
            clean=True, script=custom, default_script=default
        )


def test_composition_rejects_clean_script_before_registration_and_global_hooks(
    tmp_path,
):
    factory_calls: list[str] = []

    def register_experiments(_registry):
        factory_calls.append("called")

    lab = replace(synthetic_lab(), register_experiments=register_experiments)

    previous_hook = sys.excepthook
    previous_thread_hook = threading.excepthook
    try:
        with pytest.raises(ValueError, match="--clean.*--script"):
            MeasureGuiBehavior(lab, clean=True, startup_script=tmp_path / "startup.py")
        assert (factory_calls, sys.excepthook, threading.excepthook) == (
            [],
            previous_hook,
            previous_thread_hook,
        )
    finally:
        sys.excepthook = previous_hook
        threading.excepthook = previous_thread_hook


def test_background_facets_lock_run_and_keep_completed_work(startup_app, tmp_path):
    _behavior, _assembly, ctrl, _window, probe = startup_app
    path = write_script(
        tmp_path,
        "    p.worker_ids.append(threading.get_ident())\n    ctx.soc.install(p.soccfg, p.soccfg)\n    ctx.devices.register('synthetic', p.driver)\n    ctx.setup.open_entry('synthetic')\n    ctx.setup.use_point('first')\n    ctx.context.apply_aliases({}, point=ctx.setup.current().point_label)\n    p.tab = ctx.tabs.new_tab('sample')\n    ctx.progress('Waiting for synthetic source')\n    p.started.set()\n    p.release.wait()\n",
    )
    token = ctrl.start_startup(path)
    try:
        qt_until(probe.started.is_set, label="startup owner operations")
        assert probe.worker_ids != [threading.get_ident()]
        assert ctrl.has_soc()
        assert (
            ctrl.device_control.get_device_info("synthetic") == probe.driver.get_info()
        )
        assert ctrl.tab_control.get_tab_snapshot(probe.tab).interaction.startup_active
        with pytest.raises(OperationConflictError, match="startup"):
            ctrl.run_analyze_control.start_run(probe.tab)
    finally:
        probe.release.set()
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="startup terminal",
    )
    assert not ctrl.tab_control.get_tab_snapshot(probe.tab).interaction.startup_active
    assert ctrl.tab_control.has_tab(probe.tab)


def test_partial_failure_reports_script_line_and_retains_callbacks(
    startup_app, tmp_path, caplog
):
    behavior, assembly, ctrl, window, probe = startup_app
    window.destroyed.connect(lambda: probe.calls.append("view released"))
    path = write_script(
        tmp_path,
        "    ctx.devices.register('synthetic', p.driver)\n    ctx.on_close(lambda: p.calls.append('first'))\n    def broken():\n        p.calls.append('broken')\n        raise ValueError('callback failure')\n    ctx.on_close(broken)\n    ctx.on_close(lambda: p.calls.append('last'))\n    p.tab = ctx.tabs.new_tab('sample')\n    raise ValueError('script failure')\n",
    )
    token = ctrl.start_startup(path)
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="failed startup",
    )
    outcome = ctrl.operation_control.operation_outcome(token)
    assert outcome is not None and outcome.status == "failed"
    assert outcome.error == "ValueError('script failure')"
    assert str(path) in caplog.text and "line 13" in caplog.text
    assert ctrl.tab_control.has_tab(probe.tab)
    behavior.close(assembly)
    behavior.close(assembly)
    assert probe.calls == ["last", "broken", "first", "hardware", "view released"]
    assert "callback failure" in caplog.text


def test_close_drains_startup_owner_delivery_before_callbacks_and_hardware(
    startup_app, tmp_path
):
    behavior, assembly, ctrl, window, probe = startup_app
    window.destroyed.connect(lambda: probe.calls.append("view released"))
    path = write_script(
        tmp_path,
        "    ctx.devices.register('synthetic', p.driver)\n    ctx.on_close(lambda: (ctx.context.apply_aliases({}, point=ctx.setup.current().point_label), p.calls.append('callback')))\n    p.started.set()\n    p.release.wait()\n    ctx.context.apply_aliases({}, point=ctx.setup.current().point_label)\n    p.calls.append('worker finished')\n",
    )
    ctrl.start_startup(path)
    qt_until(probe.started.is_set, label="startup waiting")
    with pytest.raises(TimeoutError):
        ctrl.close(timeout_ms=0)
    assert probe.calls == []
    probe.release.set()
    behavior.close(assembly)
    assert probe.calls == ["worker finished", "callback", "hardware", "view released"]


@pytest.mark.parametrize(
    "entry, point, restored",
    [
        ("synthetic", None, True),
        ("synthetic", "first", True),
        ("synthetic", "missing", False),
        ("missing", None, False),
    ],
)
def test_default_startup_restores_tabs_only_when_saved_selection_is_ready(
    startup_app, tmp_path, entry, point, restored
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    tab = ctrl.tab_control.new_tab("sample")
    resource = ctrl.cfg_resources.lookup(tab)
    resource.write({("gain",): 0.35})
    authored = resource.input.to_json()
    ctrl.tab_control.close_tab(tab)
    run_default_startup(
        ctrl,
        tmp_path,
        {
            "entry": entry,
            "point": point,
            "tabs": [{"adapter": "sample", "input": authored}],
        },
    )
    tabs = ctrl.tab_control.list_tab_ids()
    if restored:
        assert len(tabs) == 1
        assert ctrl.cfg_resources.lookup(tabs[0]).input.to_json() == authored
        assert ctrl.context_control.current_point_label() == point
    else:
        assert tabs == []


@pytest.mark.parametrize(
    ("extra", "suffix"),
    [
        ({}, ""),
        ({"removed": 1}, "; tabs with fields reset to defaults: 1 (see log)"),
    ],
)
def test_default_startup_summary_counts_tabs_whose_fields_were_reset(
    startup_app, tmp_path, caplog, extra, suffix
):
    _behavior, _assembly, ctrl, window, _probe = startup_app
    window.show()
    run_default_startup(
        ctrl,
        tmp_path,
        {
            "entry": "synthetic",
            "point": "first",
            "tabs": [
                {
                    "adapter": "sample",
                    "input": json.dumps({"data": data, "selections": []}),
                }
                for data in ({"gain": 0.35}, {"gain": 0.4, **extra})
            ],
        },
    )
    assert ComponentDriver(window).status().text == (
        f"Startup: 4 restored, 0 failed, 0 skipped{suffix}"
    )
    assert ("removed" in caplog.text) == bool(extra)


def test_default_startup_summary_ignores_tabs_it_did_not_restore(startup_app, tmp_path):
    _behavior, _assembly, ctrl, window, _probe = startup_app
    window.show()
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    from dataclasses import replace\n"
            "    from pathlib import Path\n"
            "    from zcu_tools.gui.app.measure.default_startup import startup\n"
            "    from zcu_tools.gui.app.measure.services.tab_input import TabInput\n"
            '    ctx.tabs.new_tab(\'sample\', input=TabInput(\'{"data":{"removed":1},"selections":[]}\'))\n'
            f"    startup(replace(ctx, cache_root=Path({str(tmp_path / 'empty')!r})))\n",
        ),
    )
    assert ComponentDriver(window).status().text == (
        "Startup: 0 restored, 0 failed, 0 skipped"
    )


@pytest.fixture
def unopened_ctrl(qapp, tmp_path):
    """A controller with the sample and history adapters and no opened entry."""
    registry = Registry()
    registry.register("sample", SampleAdapter)
    with history_controller(tmp_path, registry=registry) as ctrl:
        yield ctrl


def test_close_saves_other_tabs_beside_a_history_tab_without_a_form(
    unopened_ctrl, tmp_path
):
    history = tmp_path / "history.h5"
    write_native_file(history, tag="test/saving")
    unopened_ctrl.tab_control.open_tab_from_file("history", str(history))
    path = run_default_startup(unopened_ctrl, tmp_path, {})
    tab = unopened_ctrl.tab_control.new_tab("sample")
    unopened_ctrl.cfg_resources.lookup(tab).write({("gain",): 0.35})

    unopened_ctrl.finish_close()

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [tab["adapter"] for tab in saved["tabs"]] == ["sample"]
    assert saved_gains(saved) == [0.35]


def test_close_keeps_the_soc_entry_and_tabs_that_startup_could_not_restore(
    unopened_ctrl, tmp_path, monkeypatch
):
    from zcu_tools import qick_remote

    def refuse(ip: str, port: int):
        raise OSError("offline connection refused")

    monkeypatch.setattr(qick_remote, "make_soc_proxy", refuse)
    session = {
        "soc": {"address": "offline-board", "port": 1234},
        "entry": "missing",
        "point": "p1",
        "tabs": [sample_tab(0.35)],
    }
    path = run_default_startup(unopened_ctrl, tmp_path, session)

    unopened_ctrl.finish_close()

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert {key: saved[key] for key in session} == session


def test_close_keeps_tabs_skipped_for_a_missing_point_before_new_tabs(
    startup_app, tmp_path
):
    behavior, assembly, ctrl, _window, _probe = startup_app
    path = run_default_startup(
        ctrl,
        tmp_path,
        {"entry": "synthetic", "point": "missing", "tabs": [sample_tab(0.35)]},
    )
    ctrl.cfg_resources.lookup(ctrl.tab_control.new_tab("sample")).write(
        {("gain",): 0.4}
    )

    behavior.close(assembly)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert (saved["entry"], saved["point"]) == ("synthetic", "missing")
    assert saved_gains(saved) == [0.35, 0.4]


def test_close_saves_what_was_selected_after_a_failed_restore(
    startup_app, tmp_path, monkeypatch
):
    from zcu_tools import qick_remote

    behavior, assembly, ctrl, _window, probe = startup_app

    def connect(ip: str, port: int):
        if ip == "offline-board":
            raise OSError("offline connection refused")
        return probe.soccfg, probe.soccfg

    monkeypatch.setattr(qick_remote, "make_soc_proxy", connect)
    path = run_default_startup(
        ctrl,
        tmp_path,
        {
            "soc": {"address": "offline-board", "port": 1234},
            "entry": "synthetic",
            "point": "missing",
            "tabs": [sample_tab(0.35)],
        },
        then="    ctx.soc.connect('new-board', 4321)\n    ctx.setup.use_point('first')\n",
    )

    behavior.close(assembly)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["soc"] == {"address": "new-board", "port": 4321}
    assert (saved["entry"], saved["point"], saved["tabs"]) == ("synthetic", "first", [])


def test_close_drops_a_tab_whose_experiment_no_longer_exists(startup_app, tmp_path):
    behavior, assembly, ctrl, _window, _probe = startup_app
    path = run_default_startup(
        ctrl,
        tmp_path,
        {
            "entry": "synthetic",
            "point": "first",
            "tabs": [{**sample_tab(0.2), "adapter": "removed"}, sample_tab(0.35)],
        },
    )

    behavior.close(assembly)

    assert saved_gains(json.loads(path.read_text(encoding="utf-8"))) == [0.35]


def test_startup_selects_global_and_creates_points_in_all_modes(startup_app, tmp_path):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    path = write_script(
        tmp_path,
        "    ctx.setup.new_entry('modes')\n"
        "    ctx.setup.new_point('seed', description='Global copy')\n"
        "    ctx.setup.new_point('blank', mode='empty', description='Blank')\n"
        "    ctx.setup.new_point('copy', mode='clone', clone_from='seed', description='Clone')\n"
        "    ctx.setup.use_point(None)\n",
    )
    token = ctrl.start_startup(path)
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="startup modes",
    )
    outcome = ctrl.operation_control.operation_outcome(token)
    assert outcome is not None and outcome.status == "finished"
    assert ctrl.context_control.current_point_label() is None
    assert ctrl.context_control.get_session_env().readiness.value == "global"
    assert {
        row.label: row.description for row in ctrl.context_control.list_points()
    } == {
        "seed": "Global copy",
        "blank": "Blank",
        "copy": "Clone",
    }


@pytest.mark.parametrize("point", [None, "initial"], ids=["global", "point"])
def test_startup_persists_aliases_in_the_active_document_set(
    startup_app, tmp_path, point
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    before = registry_state()
    try:
        component_registry.register("startup/qubit", QubitSchema)
        path = write_script(
            tmp_path,
            "    ctx.setup.new_entry('created')\n"
            "    ctx.context.add_component('Q1', 'startup/qubit', {'freq': 5.25}, point=None)\n"
            + ("    ctx.setup.new_point('initial')\n" if point is not None else "")
            + "    ctx.context.apply_aliases({'qubit': 'Q1'}, point=ctx.setup.current().point_label)\n",
        )
        token = ctrl.start_startup(path)
        qt_until(
            lambda: ctrl.operation_control.operation_outcome(token) is not None,
            label="entry creation startup",
        )
        outcome = ctrl.operation_control.operation_outcome(token)
        assert outcome is not None and outcome.status == "finished"
        assert ctrl.context_control.current_point_label() == point
        assert capture_focus(ctrl.context_control).value("$qubit.freq") == 5.25
        entry = ResultEntry.open(
            "created",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
        assert entry.aliases(point=point).read().require_valid().aliases == {
            "qubit": "Q1"
        }
        ctrl.entry_control.open_entry(EntryRequest("synthetic"))
        ctrl.entry_control.open_entry(EntryRequest("created"))
        if point is not None:
            ctrl.entry_control.use_point(point)
        assert capture_focus(ctrl.context_control).value("$qubit.freq") == 5.25
    finally:
        restore_registry(before)
        assert registry_state() == before


def test_component_and_alias_facets_commit_through_context_owner(startup_app, tmp_path):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    before = registry_state()
    try:
        component_registry.register("startup/qubit", QubitSchema)
        path = write_script(
            tmp_path,
            "    ctx.context.add_component('Q1', 'startup/qubit', {'freq': 5.25}, point=ctx.setup.current().point_label)\n"
            "    ctx.context.apply_aliases({'qubit': 'Q1'}, point=ctx.setup.current().point_label)\n",
        )
        token = ctrl.start_startup(path)
        qt_until(
            lambda: ctrl.operation_control.operation_outcome(token) is not None,
            label="component startup",
        )
        outcome = ctrl.operation_control.operation_outcome(token)
        assert outcome is not None and outcome.status == "finished"
        assert capture_focus(ctrl.context_control).value("$qubit.freq") == 5.25
        assert "Q1" in inspect_focus(ctrl.context_control).components
    finally:
        restore_registry(before)
        assert registry_state() == before


def test_live_queries_and_close_callback_read_current_not_startup_state(
    startup_app, tmp_path
):
    behavior, assembly, ctrl, _window, probe = startup_app
    path = write_script(
        tmp_path,
        "    from zcu_tools.gui.session.state import DeviceStatus\n"
        "    assert ctx.soc.current() is None\n"
        "    assert ctx.setup.current().entry.name == 'synthetic'\n"
        "    assert ctx.setup.current().point_label == 'first'\n"
        "    assert ctx.tabs.current() == ()\n"
        "    ctx.devices.register('live', p.driver)\n"
        "    row, = ctx.devices.current()\n"
        "    assert (row.name, row.type_name, row.address) == ('live', 'FakeDevice', p.driver.get_info().address)\n"
        "    assert row.status is DeviceStatus.CONNECTED\n"
        "    def closing():\n"
        "        assert ctx.setup.current().point_label == 'later'\n"
        "        assert len(ctx.tabs.current()) == 1\n"
        "        assert ctx.devices.current()[0].status is DeviceStatus.CONNECTED\n"
        "        p.calls.append('snapshot')\n"
        "    ctx.on_close(closing)\n",
    )
    run_script(ctrl, path)
    ctrl.entry_control.new_point(PointCreateRequest("later", "", CommandOrigin("gui")))
    ctrl.tab_control.new_tab("sample")
    behavior.close(assembly)
    assert probe.calls == ["snapshot", "hardware"]


def test_remember_and_connect_non_manual_device_through_known_adapter(
    startup_app, tmp_path
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    from zcu_tools.gui.session.state import DeviceStatus\n"
            "    ctx.devices.remember('offline', 'FakeDevice', 'startup-offline')\n"
            "    row, = ctx.devices.current()\n"
            "    assert (row.name, row.type_name, row.address) == ('offline', 'FakeDevice', 'startup-offline')\n"
            "    assert row.status is DeviceStatus.MEMORY_ONLY\n"
            "    ctx.devices.connect('offline', 'FakeDevice', 'startup-offline')\n"
            "    assert ctx.devices.current()[0].status is DeviceStatus.CONNECTED\n"
            "    try:\n"
            "        ctx.devices.remember('offline', 'FakeDevice', 'replacement')\n"
            "    except RuntimeError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('remember must reject a live identity')\n"
            "    assert ctx.devices.current()[0].address == 'startup-offline'\n",
        ),
    )
    assert ctrl.device_control.get_device_info("offline") is not None


@pytest.mark.parametrize("fails", [False, True])
def test_connection_facets_wait_off_owner_and_publish_only_success(
    startup_app, tmp_path, monkeypatch, fails
):
    from zcu_tools import qick_remote

    _behavior, _assembly, ctrl, _window, probe = startup_app
    owner_id = threading.get_ident()

    def connect(ip: str, port: int):
        assert (ip, port) == ("offline-board", 1234)
        probe.connection_threads.append(threading.get_ident())
        if fails:
            raise OSError("offline connection refused")
        return probe.soccfg, probe.soccfg

    monkeypatch.setattr(qick_remote, "make_soc_proxy", connect)
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    try:\n"
            "        ctx.soc.connect('offline-board', 1234)\n"
            "    except RuntimeError as error:\n"
            "        assert 'offline connection refused' in str(error)\n"
            "        assert ctx.soc.current() is None\n"
            "        p.calls.append('failed')\n"
            "    else:\n"
            "        current = ctx.soc.current()\n"
            "        assert (current.ip, current.port) == ('offline-board', 1234)\n"
            "        ctx.soc.install(p.soccfg, p.soccfg)\n"
            "        assert ctx.soc.current() is None\n"
            "        p.calls.append('connected')\n",
        ),
    )
    assert probe.calls == ["failed" if fails else "connected"]
    assert len(probe.connection_threads) == 1
    assert probe.connection_threads[0] != owner_id


def test_failed_device_connection_propagates_and_retains_memory_row(
    startup_app, tmp_path
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    from zcu_tools.gui.session.state import DeviceStatus\n"
            "    try:\n"
            "        ctx.devices.connect('unknown', 'NoSuchDriver', 'unavailable')\n"
            "    except RuntimeError as error:\n"
            "        assert 'NoSuchDriver' in str(error)\n"
            "    else:\n"
            "        raise AssertionError('unknown driver must not connect')\n"
            "    row, = ctx.devices.current()\n"
            "    assert row.status is DeviceStatus.MEMORY_ONLY and row.error\n",
        ),
    )
    assert ctrl.device_control.get_device_snapshot("unknown").error


def test_handled_script_connection_failure_uses_summary_without_dialog(
    startup_app, tmp_path
):
    _behavior, _assembly, ctrl, window, _probe = startup_app
    window.show()
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    try:\n"
            "        ctx.devices.connect('offline', 'NoSuchDriver', 'none')\n"
            "    except RuntimeError:\n"
            "        ctx.devices.remember('offline', 'NoSuchDriver', 'none')\n"
            "    ctx.summary('Startup: device failed; kept offline')\n",
        ),
    )
    ui = ComponentDriver(window)
    assert ui.dialogs() == ()
    assert ui.status().text == "Startup: device failed; kept offline"


def test_manual_device_failure_still_shows_dialog(startup_app):
    from zcu_tools.gui.session.services.device import ConnectDeviceRequest

    _behavior, _assembly, ctrl, window, _probe = startup_app
    window.show()
    token = ctrl.device_control.start_connect_device(
        ConnectDeviceRequest("NoSuchDriver", "manual", "none")
    )
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="manual device failure",
    )
    ui = ComponentDriver(window)
    assert any(
        dialog.title == "Device operation failed: manual" for dialog in ui.dialogs()
    )
    ui.click("OK")


def test_summary_survives_terminal_and_cache_root_is_available(startup_app, tmp_path):
    _behavior, _assembly, ctrl, window, _probe = startup_app
    window.show()
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    assert ctx.cache_root.is_absolute()\n"
            "    try:\n"
            "        ctx.summary('  ')\n"
            "    except ValueError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('blank summary accepted')\n"
            "    ctx.summary('Restored 2 items; 1 failed')\n",
        ),
    )
    assert ComponentDriver(window).status().text == "Restored 2 items; 1 failed"


def test_tab_input_roundtrip_preserves_expression_selection_and_invalid_draft(
    startup_app, tmp_path
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    original = ctrl.tab_control.new_tab("sample")
    resource = ctrl.cfg_resources.lookup(original)
    resource.write({("gain",): {"expr": "unfinished +"}, ("reps",): "not-an-int"})
    resource.select(("sweep",), {"kind": "center"})
    expected = resource.input.to_json()
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    tab, = ctx.tabs.current()\n"
            "    assert tab.adapter_name == 'sample'\n"
            "    p.tab = ctx.tabs.new_tab(tab.adapter_name, input=tab.input)\n"
            "    assert ctx.tabs.current()[1].input == tab.input\n",
        ),
    )
    restored = ctrl.cfg_resources.lookup(ctrl.tab_control.list_tab_ids()[1])
    assert restored.input.to_json() == expected
    assert restored.preview().errors


def test_new_tab_rejects_bad_input_and_logs_incompatible_paths(
    startup_app, tmp_path, caplog
):
    _behavior, _assembly, ctrl, _window, _probe = startup_app
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    from zcu_tools.gui.app.measure.services.tab_input import TabInput\n"
            "    for adapter, raw, expected in [('missing', '{}', KeyError), ('sample', 'not-json', ValueError), ('sample', '{}', ValueError)]:\n"
            "        try:\n"
            "            ctx.tabs.new_tab(adapter, input=TabInput(raw))\n"
            "        except expected:\n"
            "            pass\n"
            "        else:\n"
            "            raise AssertionError('bad tab admitted')\n"
            "    assert ctx.tabs.current() == ()\n"
            '    ctx.tabs.new_tab(\'sample\', input=TabInput(\'{"data":{"gain":0.35,"removed":1},"selections":[]}\'))\n',
        ),
    )
    assert (
        ctrl.cfg_resources.lookup(ctrl.tab_control.list_tab_ids()[0]).input.data["gain"]
        == 0.35
    )
    assert "discarded" in caplog.text and "removed" in caplog.text


def test_blocking_connections_fast_fail_from_owner_callback(startup_app, tmp_path):
    behavior, assembly, ctrl, _window, probe = startup_app
    run_script(
        ctrl,
        write_script(
            tmp_path,
            "    def closing():\n"
            "        for connect in [lambda: ctx.soc.connect('never', 1234), lambda: ctx.devices.connect('never', 'FakeDevice', 'never')]:\n"
            "            try:\n"
            "                connect()\n"
            "            except RuntimeError as error:\n"
            "                assert 'worker' in str(error)\n"
            "                p.calls.append('rejected')\n"
            "            else:\n"
            "                raise AssertionError('owner connection admitted')\n"
            "        assert ctx.soc.current() is None\n"
            "        assert ctx.devices.current() == ()\n"
            "    ctx.on_close(closing)\n",
        ),
    )
    behavior.close(assembly)
    assert probe.calls == ["rejected", "rejected"]


@pytest.mark.parametrize("selection", ["default", "custom", "clean"])
def test_composition_starts_only_selected_synthetic_script(
    startup_app, tmp_path, qapp, selection
):
    _old_behavior, _old_assembly, _ctrl, _window, probe = startup_app
    default = tmp_path / "default.py"
    custom = tmp_path / "custom.py"
    for path, label in ((default, "default"), (custom, "custom")):
        path.write_text(
            f"import startup_probe as p\ndef startup(ctx):\n    p.calls.append('{label}')\n    p.started.set()\n",
            encoding="utf-8",
        )
    selected = launcher.select_startup_script(
        clean=selection == "clean",
        script=custom if selection == "custom" else None,
        default_script=default,
    )
    behavior = MeasureGuiBehavior(
        synthetic_lab(),
        clean=selection == "clean",
        startup_script=selected,
        project_root=str(tmp_path),
    )
    assembly = behavior.assemble(None)
    assert isinstance(assembly.window, MainWindow)
    window = assembly.window
    try:
        window.show()
        behavior.after_show(assembly)
        delivered = threading.Event()
        if not isinstance(assembly.controller, Controller):
            raise AssertionError("composition needs a Controller")
        assembly.controller.owner_scheduler.post(delivered.set)
        qt_until(delivered.is_set, label="after-show owner turn")
        if selection == "clean":
            assert probe.calls == []
        else:
            qt_until(probe.started.is_set, label="selected script")
            driver = ComponentDriver(window)
            qt_until(
                lambda: driver.status().text == "Startup complete",
                label="startup UI terminal",
            )
            assert probe.calls == [selection]
    finally:
        behavior.close(assembly)
        qapp.processEvents()


def test_programmatic_shutdown_runs_callbacks_before_driver_close(
    startup_app, tmp_path
):
    _behavior, _assembly, ctrl, window, probe = startup_app
    path = write_script(
        tmp_path,
        "    ctx.devices.register('synthetic', p.driver)\n"
        "    ctx.on_close(lambda: p.calls.append('callback'))\n",
    )
    token = ctrl.start_startup(path)
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="shutdown startup",
    )
    window.show()
    window.request_shutdown()
    qt_until(lambda: not window.isVisible(), label="programmatic app shutdown")
    assert probe.calls == ["callback", "hardware"]


@pytest.mark.parametrize("fails", [False, True], ids=["complete", "partial-failure"])
def test_startup_progress_and_run_lock_with_user_input(
    startup_app, tmp_path, qapp, fails
):
    _behavior, _assembly, ctrl, window, probe = startup_app
    # Composition and the external synthetic source barrier are fixture setup.
    # Clicking the real Refresh button makes that source ready, independently
    # of the startup runner's own admission/progress logic.
    soccfg = load_soccfg()
    ctrl.session_services.soc_connection.install_soc(soccfg, soccfg)
    ctrl.tab_control.new_tab("sample")
    window.show()
    refresh = next(
        button
        for button in window.findChildren(QPushButton)
        if button.text() == "Refresh"
    )
    refresh.clicked.connect(probe.release.set)
    path = write_script(
        tmp_path,
        "    ctx.progress('Waiting for synthetic source')\n"
        "    p.started.set()\n"
        "    p.release.wait()\n"
        + ("    raise ValueError('synthetic partial failure')\n" if fails else ""),
    )
    ctrl.start_startup(path)
    qt_until(probe.started.is_set, label="UI startup progress")
    driver = ComponentDriver(window)
    evidence = Path(os.environ.get("STARTUP_UI_EVIDENCE", str(tmp_path))) / (
        "partial-failure" if fails else "complete"
    )
    initial_size = driver.window_size()
    assert driver.status().text == "Waiting for synthetic source"
    assert not driver.observe("Run").enabled
    assert driver.observe("Run").tooltip == "Startup script is running"
    driver.screenshot(evidence / "01-progress.png")
    driver.click("Run")
    assert not driver.observe("Run").enabled
    driver.screenshot(evidence / "02-run-blocked.png")
    driver.click("Refresh")
    if fails:
        qt_until(
            lambda: any(
                dialog.title == "Startup script failed" for dialog in driver.dialogs()
            ),
            label="startup error dialog",
        )
        dialog = next(
            dialog
            for dialog in driver.dialogs()
            if dialog.title == "Startup script failed"
        )
        assert any(
            str(path) in text
            and "line 8" in text
            and "synthetic partial failure" in text
            for text in dialog.texts
        )
        driver.screenshot(evidence / "03-error.png")
        driver.click("OK")
        assert "Startup failed:" in driver.status().text
        assert path.name in driver.status().text
    else:
        qt_until(
            lambda: driver.status().text == "Startup complete",
            label="startup completed UI",
        )
    assert driver.observe("Run").enabled
    driver.screenshot(evidence / "04-unlocked.png")
    assert driver.window_size() == initial_size, (
        "terminal status must not expand the window"
    )
