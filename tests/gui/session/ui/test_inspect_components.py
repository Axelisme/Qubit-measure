"""The shared Inspect composes the real parameter owner and component frontend."""

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QTabWidget, QTreeWidget
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.session.ui.component_tree import ComponentTreeWidget
from zcu_tools.gui.session.ui.inspect_dialog import InspectDialog
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus, inspect_focus
from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.resources.entry.fakes import (
    Lined,
    Profiled,
    register_fakes,
    registry_state,
    restore_registry,
)


class _NoArbNames:
    def list_data_keys(self) -> list[str]:
        return []


@pytest.fixture
def inspector(
    qapp, tmp_path: Path
) -> Generator[tuple[InspectDialog, ContextControlPort]]:
    before = registry_state()
    dialog = None
    try:
        register_fakes()
        component_registry.register("test/lined", Lined)
        component_registry.register("test/profiled", Profiled)
        installed = registry_state()
        entry = ResultEntry.create(
            "entry",
            result_root=tmp_path / "results",
            database_root=tmp_path / "Database",
        )
        bus = BaseEventBus()
        service = ContextService(
            SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
            bus,
            bind_assets=ArbWaveformDatabase.info_at,
        )
        entry.new_point("working")
        service.install_entry(entry)
        service.use_point("working")
        control = service
        dialog = InspectDialog(
            control,
            bus,
            templates={},
            arb_waveforms=_NoArbNames(),
            open_arb_waveforms=lambda: None,
            dialog_presenter=RecordingDialogPresenter(),
        )
        yield dialog, control
        assert registry_state() == installed
    finally:
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()
        restore_registry(before)


def test_parameters_filter_restores_user_expansion_after_refresh(
    inspector, tmp_path: Path
) -> None:
    dialog, control = inspector
    control.add_component(
        "Q1", "fake/drive/a", {"rate": 4300.0}, point=control.current_point_label()
    )
    control.add_component(
        "Q2", "fake/drive/a", {"rate": 4400.0}, point=control.current_point_label()
    )
    dialog.refresh()
    dialog.resize(1000, 760)
    dialog.show()
    ui = ComponentDriver(dialog)
    evidence = Path(os.environ.get("INSPECT_FILTER_EVIDENCE", str(tmp_path)))

    def rows():
        return {
            row.path: row
            for row in ui.visible().tree_rows
            if row.tree_name == "component_tree"
        }

    ui.screenshot(evidence / "parameters-default.png")
    assert set(rows()) == {("general",), ("Q1",), ("Q2",)}
    assert not rows()[("Q1",)].expanded
    ui.expand_tree(("Q1",), object_name="component_tree")
    ui.click("Refresh")
    assert ("Q1", "rate") in rows()
    assert not rows()[("Q2",)].expanded

    assert ui.observe(object_name="inspect.parameters.filter").visible
    ui.enter_text(
        object_name="inspect.parameters.filter", value="q2.RATE", commit=False
    )
    ui.screenshot(evidence / "parameters-filtered.png")
    assert set(rows()) == {("Q2",), ("Q2", "rate")}
    assert rows()[("Q2",)].expanded
    ui.click("Refresh")
    assert set(rows()) == {("Q2",), ("Q2", "rate")}
    ui.enter_text(object_name="inspect.parameters.filter", value="", commit=False)
    assert ("Q1", "rate") in rows()
    assert not rows()[("Q2",)].expanded
    ui.expand_tree(("Q1",), object_name="component_tree")
    ui.press_key(Qt.Key.Key_Left, object_name="component_tree")
    ui.click("Refresh")
    assert not rows()[("Q1",)].expanded
    ui.enter_text(
        object_name="inspect.parameters.filter", value="missing", commit=False
    )
    assert not rows()
    ui.enter_text(object_name="inspect.parameters.filter", value="RATE", commit=False)
    assert ("Q1", "rate") in rows() and ("Q2", "rate") in rows()


def test_open_group_keys_are_added_changed_and_removed_in_the_tree(
    inspector, tmp_path: Path
) -> None:
    dialog, control = inspector
    control.add_component(
        "L1", "test/lined", {"lines": {}}, point=control.current_point_label()
    )
    dialog.refresh()
    dialog.resize(1000, 760)
    dialog.show()
    ui = ComponentDriver(dialog)
    evidence = Path(os.environ.get("INSPECT_OPEN_GROUP_EVIDENCE", str(tmp_path)))

    def shown() -> dict[tuple[str, ...], str]:
        return {
            row.path[1:]: row.columns[1]
            for row in ui.visible().tree_rows
            if row.tree_name == "component_tree" and row.path[0] == "L1"
        }

    def submit(path: tuple[str, ...], value: str, image: str) -> None:
        ui.edit_tree_value(path, object_name="component_tree", value=value)
        ui.screenshot(evidence / image)

    ui.expand_tree(("L1",), object_name="component_tree")
    ui.expand_tree(("L1", "lines"), object_name="component_tree")
    ui.screenshot(evidence / "01-empty.png")
    assert shown() == {
        (): "test/lined",
        ("lines",): "{}",
        ("lines", "ch"): "(unset)",
        ("spare",): "(unset)",
    }

    submit(("L1", "lines"), "{ch: 14, ch_4_5: 2}", "02-added.png")
    assert shown()[("lines", "ch")] == "14"
    assert shown()[("lines", "ch_4_5")] == "2"

    submit(("L1", "lines", "ch_4_5"), "3", "03-changed.png")
    assert shown()[("lines",)] == "{ch: 14, ch_4_5: 3}"

    submit(("L1", "lines"), "{ch: 14, ch_4_5: two}", "04-rejected.png")
    assert capture_focus(control).value("L1.lines") == {"ch": 14, "ch_4_5": 3}

    submit(("L1", "lines"), "{ch: 14}", "05-removed.png")
    assert ("lines", "ch_4_5") not in shown()
    assert capture_focus(control).value("L1.lines") == {"ch": 14}


def test_unset_open_group_takes_keys_while_a_closed_group_is_not_editable(
    inspector, tmp_path: Path
) -> None:
    dialog, control = inspector
    point = control.current_point_label()
    control.add_component("L1", "test/lined", {}, point=point)
    control.add_component("P1", "test/profiled", {"label": "probe"}, point=point)
    dialog.refresh()
    dialog.resize(1000, 760)
    dialog.show()
    ui = ComponentDriver(dialog)
    evidence = Path(os.environ.get("INSPECT_OPEN_GROUP_EVIDENCE", str(tmp_path)))
    for name in ("L1", "P1"):
        ui.expand_tree((name,), object_name="component_tree")

    ui.edit_tree_value(
        ("L1", "spare"), object_name="component_tree", value="{ch_4_5: 2}"
    )
    ui.edit_tree_value(
        ("P1", "routing"), object_name="component_tree", value="{main: {ch: 2}}"
    )
    ui.screenshot(evidence / "06-unset-and-closed.png")

    shown = {row.path: row.columns[1] for row in ui.visible().tree_rows}
    assert shown[("L1", "spare")] == "{ch_4_5: 2}"
    assert shown[("P1", "routing")] == ""
    assert capture_focus(control).value("P1.routing.main") is None


def test_shipped_inspect_refresh_keeps_component_frontend_and_modules_tab(
    inspector,
) -> None:
    dialog, control = inspector
    editor = dialog.findChild(ComponentTreeWidget)
    assert editor is not None
    assert editor.add_component(
        "Q1", "fake/drive/a", {"rate": 4300.0}, point=control.current_point_label()
    )
    dialog.refresh()
    assert dialog.findChild(ComponentTreeWidget) is editor
    tree = editor.findChild(QTreeWidget, "component_tree")
    assert tree is not None
    captured = capture_focus(control)
    assert captured.lookup("Q1.rate").value == 4300.0
    assert editor.edit_parameter("Q1.rate", 4400.0, point=control.current_point_label())
    assert capture_focus(control).lookup("Q1.rate").value == 4400.0
    assert captured.lookup("Q1.rate").value == 4300.0
    tabs = dialog.findChild(QTabWidget)
    assert tabs is not None
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "Parameters",
        "Modules",
        "Aliases",
    ]


@pytest.fixture
def general_ext_ui(inspector, read_only: bool) -> ComponentDriver:
    dialog, control = inspector
    control.set_parameter(
        control.read_context().target,
        "general.ext",
        {
            "note": "global note",
            "calibration": {"offset": 3.5},
            "flags": [True, None],
            "legacy.key": "literal key",
        },
    )
    control.set_parameter(
        capture_focus(control).target,
        "general.ext",
        {
            "note": "point note",
            "calibration": {"offset": 1.25},
            "flags": [False, None],
            "legacy.key": "literal key",
        },
    )
    dialog.set_read_only(read_only=read_only)
    dialog.show()
    return ComponentDriver(dialog)


def _general_values(ui: ComponentDriver) -> dict[tuple[str, ...], str]:
    return {
        row.path[2:]: row.columns[1]
        for row in ui.visible().tree_rows
        if row.tree_name == "component_tree" and row.path[:2] == ("general", "ext")
    }


def _expand_general(ui: ComponentDriver) -> None:
    for path in (("general",), ("general", "ext")):
        if any(row.path == path for row in ui.visible().tree_rows):
            ui.expand_tree(path, object_name="component_tree")


@pytest.mark.parametrize("read_only", [False, True], ids=["editable", "readonly"])
@pytest.mark.parametrize("destination", ["working", "Global"])
def test_general_ext_values_follow_destination_and_edit_policy(
    general_ext_ui: ComponentDriver,
    read_only: bool,
    destination: str,
    tmp_path: Path,
) -> None:
    ui = general_ext_ui
    evidence = Path(os.environ.get("INSPECT_GENERAL_EXT_EVIDENCE", str(tmp_path)))
    evidence /= (
        f"{destination.replace(' ', '-')}-{'readonly' if read_only else 'editable'}"
    )
    ui.choose_option("working", value=destination)
    _expand_general(ui)
    ui.screenshot(evidence / "01-values.png")
    expected_note = "point note" if destination == "working" else "global note"
    assert _general_values(ui).get(("note",)) == expected_note
    assert _general_values(ui).get(("legacy.key",)) == "literal key"
    assert _general_values(ui).get(("flags",)) == (
        "[false, null]" if destination == "working" else "[true, null]"
    )

    ui.expand_tree(("general", "ext", "calibration"), object_name="component_tree")
    ui.screenshot(evidence / "02-nested.png")
    before = "1.25" if destination == "working" else "3.5"
    assert _general_values(ui).get(("calibration", "offset")) == before
    ui.edit_tree_value(
        ("general", "ext", "calibration", "offset"),
        object_name="component_tree",
        value="7.75",
    )
    ui.screenshot(evidence / "03-edited.png")
    expected = before if read_only else "7.75"
    assert _general_values(ui).get(("calibration", "offset")) == expected

    other = "Global" if destination == "working" else "working"
    ui.choose_option(destination, value=other)
    _expand_general(ui)
    ui.screenshot(evidence / "04-other-destination.png")
    assert _general_values(ui).get(("calibration", "offset")) == (
        "3.5" if destination == "working" else "1.25"
    )
    ui.choose_option(other, value=destination)
    ui.click("Refresh")
    ui.screenshot(evidence / "05-refreshed.png")
    assert _general_values(ui).get(("calibration", "offset")) == expected


def test_inspect_template_edits_do_not_change_current_point(inspector) -> None:
    dialog, control = inspector
    editor = dialog.findChild(ComponentTreeWidget)
    assert editor is not None
    assert editor.add_component(
        "Q1", "fake/drive/a", {"rate": 4300.0}, point=control.current_point_label()
    )
    before = inspect_focus(control)
    destination = next(
        combo
        for combo in editor.findChildren(QComboBox)
        if combo.findText("Global") >= 0
    )
    destination.setCurrentText("Global")
    assert editor.add_component(
        "Template", "fake/drive/a", {"rate": 5000.0}, point=None
    )
    dialog.refresh()
    assert "Template" in control.inspect_document(point=None).components
    assert inspect_focus(control) == before
