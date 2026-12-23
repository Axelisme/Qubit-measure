"""The default startup script restores its session file and saves it on close."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.events.tab import TabAddedPayload
from zcu_tools.gui.app.measure.registry import Registry

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._history_form_support import history_controller
from tests.gui.app.measure._load_support import write_native_file
from tests.gui.app.measure._startup_support import run_script, write_script
from tests.gui.app.measure._synthetic import SampleAdapter
from tests.program._profiles import load_soccfg


def write_default_startup(
    tmp_path: Path, saved: Mapping[str, object], then: str = ""
) -> tuple[Path, Path]:
    """Write saved session content and a script that runs the default startup on it.

    then is an optional script body run after it, indented by four spaces. Return
    the script and the session file.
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
    return script, path


def run_default_startup(
    ctrl: Controller, tmp_path: Path, saved: Mapping[str, object], *, then: str = ""
) -> Path:
    """Run the default script on saved session content and return its session file."""
    script, path = write_default_startup(tmp_path, saved, then)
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


@pytest.fixture
def offline_board(monkeypatch):
    """Refuse connections to offline-board and connect any other address offline."""
    from zcu_tools import qick_remote

    def connect(ip: str, port: int):
        if ip == "offline-board":
            raise OSError("offline connection refused")
        soccfg = load_soccfg()
        return soccfg, soccfg

    # The connection service has no injection point; without this it opens a socket.
    monkeypatch.setattr(qick_remote, "make_soc_proxy", connect)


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


@pytest.mark.usefixtures("offline_board")
def test_close_keeps_the_soc_entry_and_tabs_that_startup_could_not_restore(
    unopened_ctrl, tmp_path
):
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


@pytest.mark.usefixtures("offline_board")
def test_close_saves_what_was_selected_after_a_failed_restore(startup_app, tmp_path):
    behavior, assembly, ctrl, _window, _probe = startup_app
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


@pytest.mark.usefixtures("offline_board")
def test_close_forgets_the_failed_soc_once_a_script_installed_another(
    startup_app, tmp_path
):
    behavior, assembly, ctrl, _window, _probe = startup_app
    path = run_default_startup(
        ctrl,
        tmp_path,
        {"soc": {"address": "offline-board", "port": 1234}},
        then="    import startup_probe as p\n    ctx.soc.install(p.soccfg, p.soccfg)\n",
    )

    behavior.close(assembly)

    assert json.loads(path.read_text(encoding="utf-8"))["soc"] is None


def test_closing_during_startup_keeps_tabs_that_were_not_opened_yet(
    startup_app, tmp_path, monkeypatch
):
    from zcu_tools import qick_remote

    behavior, assembly, ctrl, _window, probe = startup_app

    def connect(ip: str, port: int):
        probe.started.set()
        probe.release.wait()
        raise OSError("offline connection refused")

    # The connection service has no injection point; without this it opens a socket.
    monkeypatch.setattr(qick_remote, "make_soc_proxy", connect)
    script, path = write_default_startup(
        tmp_path,
        {
            "soc": {"address": "offline-board", "port": 1234},
            "devices": [
                {"name": "flux", "type_name": "FakeDevice", "address": "offline"}
            ],
            "entry": "synthetic",
            "point": "first",
            "tabs": [sample_tab(0.35), sample_tab(0.4)],
        },
    )
    ctrl.start_startup(script)
    qt_until(probe.started.is_set, label="connecting to the board")
    closed: list[bool] = []
    ctrl.begin_shutdown(lambda: closed.append(True))
    probe.release.set()
    qt_until(lambda: bool(closed), label="shutdown settled")

    behavior.close(assembly)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["soc"] == {"address": "offline-board", "port": 1234}
    assert [device["name"] for device in saved["devices"]] == ["flux"]
    assert (saved["entry"], saved["point"]) == ("synthetic", "first")
    assert saved_gains(saved) == [0.35, 0.4]


def test_closing_between_two_restored_tabs_keeps_their_order(startup_app, tmp_path):
    behavior, assembly, ctrl, _window, _probe = startup_app
    script, path = write_default_startup(
        tmp_path,
        {
            "entry": "synthetic",
            "point": "first",
            "tabs": [sample_tab(0.35), sample_tab(0.4)],
        },
    )
    closed: list[bool] = []

    def close_on_first_tab(_payload: TabAddedPayload) -> None:
        ctrl.begin_shutdown(lambda: closed.append(True))

    subscription = ctrl.get_bus().subscribe(TabAddedPayload, close_on_first_tab)
    ctrl.start_startup(script)
    qt_until(lambda: bool(closed), label="shutdown settled")
    subscription.unsubscribe()

    behavior.close(assembly)

    assert saved_gains(json.loads(path.read_text(encoding="utf-8"))) == [0.35, 0.4]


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
