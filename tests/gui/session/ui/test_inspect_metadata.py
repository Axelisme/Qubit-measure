"""Module metadata editing through Inspect's visible controls."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import ConstWaveformCfg, ModuleMetadata, PulseSpec
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.gui.session.ui.inspect_dialog import InspectDialog
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver

_MODULE_ROW = ("modules", "Q1", "pi")
_WAVEFORM_ROW = ("waveforms", "Q1", "base")
_METADATA_TABLE = "moduleMetadata.rows"
_METADATA_SUMMARY = "moduleMetadata.summary"
PULSE = "Q1.pi"
WAVEFORM = "Q1.base"


class _NoArb:
    def list_data_keys(self) -> list[str]:
        return []


@dataclass(frozen=True)
class _MetadataUI:
    driver: ComponentDriver
    library_path: Path


@pytest.fixture
def metadata_read_only() -> bool:
    return False


@pytest.fixture
def metadata_ui(
    qapp: QApplication,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    metadata_read_only: bool,
) -> Generator[_MetadataUI]:
    metadata: ModuleMetadata = request.param
    entry = ResultEntry.create(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    entry.new_point("point")
    with entry.library("point").edit() as draft:
        draft.set_waveform(WAVEFORM, ConstWaveformCfg(length=0.1))
        draft.set_module(
            PULSE,
            PulseSpec(
                ch=0, nqz=1, freq=100.0, gain=0.25, waveform=WAVEFORM, metadata=metadata
            ),
        )
    bus = BaseEventBus()
    context = ContextService(
        SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
        bus,
        bind_assets=ArbWaveformDatabase.info_at,
    )
    context.install_entry(entry)
    context.use_point("point")
    library_path = next(
        revision.path
        for revision in context.get_file_revisions()
        if revision.document == "library"
    )
    dialog = InspectDialog(
        context,
        bus,
        templates={},
        arb_waveforms=_NoArb(),
        open_arb_waveforms=lambda: None,
        dialog_presenter=RecordingDialogPresenter(),
    )
    dialog.set_read_only(read_only=metadata_read_only)
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()
    ui = ComponentDriver(dialog)
    ui.resize_window(900, 600)
    ui.select_tab("Modules")
    ui.select_tree_row(_MODULE_ROW, object_name="inspect.library")
    try:
        yield _MetadataUI(ui, library_path)
    finally:
        dialog.set_read_only(read_only=True)
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize(
    "metadata_ui",
    [{"fidelity_ci95": [0.9988, 0.9995], "desc": "Calibrated", "fit": {"r2": 0.991}}],
    indirect=True,
)
def test_metadata_summary_edit_and_reopen(metadata_ui: _MetadataUI) -> None:
    ui = metadata_ui.driver
    assert ui.observe(object_name=_METADATA_SUMMARY).text.splitlines() == [
        "desc = Calibrated",
        "fidelity_ci95 = [0.9988, 0.9995]",
        "fit = {r2: 0.991}",
    ]

    ui.click("Edit…")
    popup = ui.dialog(f"Metadata — {PULSE}")
    popup.click("Add")
    assert not popup.observe("OK").enabled
    popup.type_text("note")
    popup.press_key(Qt.Key.Key_Return)
    popup.edit_table_value(
        "", "{seeds: 20, tags: [rb, x180]}", object_name=_METADATA_TABLE, column="Value"
    )
    popup.select_table_row("fit", object_name=_METADATA_TABLE)
    popup.click("Remove")
    popup.click("OK")
    assert not ui.dialogs()

    ui.select_tree_row(_WAVEFORM_ROW, object_name="inspect.library")
    assert not ui.observe(object_name=_METADATA_SUMMARY).visible
    ui.select_tree_row(_MODULE_ROW, object_name="inspect.library")
    summary = "desc = Calibrated\nfidelity_ci95 = [0.9988, 0.9995]\nnote = {seeds: 20, tags: [rb, x180]}"
    assert ui.observe(object_name=_METADATA_SUMMARY).text == summary
    ui.enter_text(object_name="form.input.gain", value="0.5")
    ui.select_tree_row(_WAVEFORM_ROW, object_name="inspect.library")
    ui.select_tree_row(_MODULE_ROW, object_name="inspect.library")
    assert ui.observe(object_name="form.input.gain").text == "0.5"
    assert ui.observe(object_name=_METADATA_SUMMARY).text == summary


@pytest.mark.parametrize("metadata_ui", [{"note\n": "before\nafter"}], indirect=True)
def test_metadata_summary_escapes_line_breaks(metadata_ui: _MetadataUI) -> None:
    ui = metadata_ui.driver
    assert ui.observe(object_name=_METADATA_SUMMARY).text.splitlines() == [
        r'"note\n" = "before\nafter"'
    ]


@pytest.mark.parametrize(
    "metadata_ui", [{"desc": "Original", "trial": 0}], indirect=True
)
def test_metadata_popup_marks_invalid_rows_and_recovers(
    metadata_ui: _MetadataUI,
) -> None:
    ui = metadata_ui.driver
    ui.click("Edit…")
    popup = ui.dialog(f"Metadata — {PULSE}")
    popup.edit_table_value("trial", "desc", object_name=_METADATA_TABLE, column="Key")
    error_name = "moduleMetadata.errors"
    error = popup.observe(object_name=error_name).text
    assert "Row 1: Duplicate key" in error
    assert "Row 2: Duplicate key" in error
    assert not popup.observe("OK").enabled
    popup.click_table_cell(1, 0, object_name=_METADATA_TABLE)
    popup.press_key(Qt.Key.Key_F2, object_name=_METADATA_TABLE)
    popup.type_text("trial")
    popup.press_key(Qt.Key.Key_Return)

    for value, reason in [
        ("[1,", "Invalid YAML"),
        ("{fit: [.inf]}", "metadata['trial']['fit'][0]"),
        ("{1: true}", "nonempty string key"),
        ("2026-12-05", "got date"),
        ("!!int not-an-integer", "Invalid YAML"),
    ]:
        popup.click_table_cell(1, 1, object_name=_METADATA_TABLE)
        popup.press_key(Qt.Key.Key_F2, object_name=_METADATA_TABLE)
        popup.type_text(value)
        popup.press_key(Qt.Key.Key_Return)
        assert reason in popup.observe(object_name=error_name).text
        assert not popup.observe("OK").enabled
    popup.click_table_cell(1, 1, object_name=_METADATA_TABLE)
    popup.press_key(Qt.Key.Key_F2, object_name=_METADATA_TABLE)
    popup.press_key(Qt.Key.Key_Backspace)
    popup.press_key(Qt.Key.Key_Return)
    assert popup.observe("OK").enabled
    popup.click("OK")
    assert (
        ui.observe(object_name=_METADATA_SUMMARY).text
        == "desc = Original\ntrial = null"
    )


@pytest.mark.parametrize("metadata_ui", [{"desc": "Original"}], indirect=True)
@pytest.mark.parametrize("dismiss", ["cancel", "escape", "close"])
def test_metadata_popup_dismissal_does_not_change_summary(
    metadata_ui: _MetadataUI, dismiss: str
) -> None:
    ui = metadata_ui.driver
    ui.click("Edit…")
    popup = ui.dialog(f"Metadata — {PULSE}")
    popup.edit_table_value(
        "Original", "Unsaved", object_name=_METADATA_TABLE, column="Value"
    )
    if dismiss == "cancel":
        popup.click("Cancel")
    elif dismiss == "escape":
        popup.click_table_cell(0, 1, object_name=_METADATA_TABLE)
        popup.press_key(Qt.Key.Key_F2, object_name=_METADATA_TABLE)
        popup.type_text("Still typing")
        popup.press_key(Qt.Key.Key_Escape)
    else:
        popup.close_window()
    assert not ui.dialogs()
    ui.select_tree_row(_WAVEFORM_ROW, object_name="inspect.library")
    ui.select_tree_row(_MODULE_ROW, object_name="inspect.library")
    assert ui.observe(object_name=_METADATA_SUMMARY).text == "desc = Original"


@pytest.mark.parametrize("metadata_ui", [{"desc": "Original"}], indirect=True)
@pytest.mark.parametrize("metadata_read_only", [True])
def test_read_only_inspect_shows_metadata_without_editing(
    metadata_ui: _MetadataUI,
) -> None:
    ui = metadata_ui.driver
    assert ui.observe(object_name=_METADATA_SUMMARY).text == "desc = Original"
    assert not ui.observe("Edit…").enabled


@pytest.mark.parametrize("metadata_ui", [{"desc": "Original"}], indirect=True)
def test_metadata_popup_keeps_draft_after_a_rejected_write(
    metadata_ui: _MetadataUI,
) -> None:
    ui = metadata_ui.driver
    # Change the target file as an external writer would, after this draft opens.
    path = metadata_ui.library_path
    ui.click("Edit…")
    popup = ui.dialog(f"Metadata — {PULSE}")
    popup.edit_table_value(
        "Original", "Revised", object_name=_METADATA_TABLE, column="Value"
    )
    path.write_text(path.read_text() + "\n# External change\n")
    popup.click("OK")
    assert popup.observe(object_name="moduleMetadata.errors").visible
    assert (
        "revision mismatch" in popup.observe(object_name="moduleMetadata.errors").text
    )
    assert popup.table_rows(object_name=_METADATA_TABLE)[0].columns == (
        "desc",
        "Revised",
    )
    popup.click("Cancel")
    assert ui.observe(object_name=_METADATA_SUMMARY).text == "desc = Original"
