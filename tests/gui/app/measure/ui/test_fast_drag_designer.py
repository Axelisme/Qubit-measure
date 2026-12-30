"""FAST-DRAG designer in the Measure window: drafts, designs, files and waveforms."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fast_drag import AvoidLine
from zcu_tools.gui.app.measure.ui.fast_drag_avoid_table import AvoidTable
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.context_types import EntryRequest
from zcu_tools.resources.fast_drag_design_file import load_fast_drag_design_file

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._offline_app import offline_controller

_TITLE = "FAST-DRAG designer"
_TABLE = "fast_drag.avoid"
_INPUTS = ("duration", "carrier", "c1", "c2", "c3", "c4", "beta")


class DesignerHost:
    """An offline session whose main window can be restarted on a chosen draft."""

    def __init__(self, root: Path) -> None:
        self.controller = offline_controller(root)
        self.cache = root / "cache" / "gui" / "fast_drag_designer.json"
        self.cache.parent.mkdir(parents=True)
        self.window: MainWindow | None = None

    def start(self, **draft: object) -> ComponentDriver:
        """Open the designer in a new main window, from draft if any field is given."""
        self.stop()
        if draft:
            self.cache.write_text(json.dumps(draft, default=asdict), encoding="utf-8")
        self.window = MainWindow(self.controller, templates=lambda: {})
        self.window.show()
        return self.open()

    def open(self) -> ComponentDriver:
        assert self.window is not None
        main = ComponentDriver(self.window)
        main.select_menu("More ▾", (f"{_TITLE}…",))
        return main.dialog(_TITLE)

    def stop(self) -> None:
        if self.window is not None:
            self.window.dispose()
            QApplication.processEvents()

    def new_entry(self, name: str) -> Path:
        """Create and open an entry; return its design directory."""
        self.controller.entry_control.new_entry(EntryRequest(name))
        directory = self.controller.context_control.get_fast_drag_designs_path()
        assert directory is not None
        return directory


@pytest.fixture
def host(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[DesignerHost]:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path / "cache"))
    host = DesignerHost(tmp_path)
    yield host
    host.controller.close()
    host.stop()


def _text(designer: ComponentDriver, name: str) -> str:
    return designer.text_input(object_name=f"fast_drag.{name}").text


def _rows(designer: ComponentDriver) -> list[tuple[str, ...]]:
    return [row.columns for row in designer.table_rows(object_name=_TABLE)]


def _draft(designer: ComponentDriver) -> tuple[object, ...]:
    """Every visible input, then every avoid row."""
    return (*(_text(designer, name) for name in _INPUTS), *_rows(designer))


def _edit_cell(ui: ComponentDriver, row: int, column: int, value: str) -> None:
    ui.click_table_cell(row, column, object_name=_TABLE, double_click=True)
    ui.press_key(Qt.Key.Key_A, modifiers=Qt.KeyboardModifier.ControlModifier)
    ui.press_key(Qt.Key.Key_Backspace)
    ui.type_text(value)
    ui.press_key(Qt.Key.Key_Return)


def test_edits_redraw_and_the_draft_survives_closing_and_restart(
    host: DesignerHost,
) -> None:
    designer = host.start()
    assert not designer.observe("設計").enabled
    blank, drawn = [0, 0, 0], [3, 2, 2]
    for carrier, curves in (("5100", drawn), ("", blank), ("100001", blank)):
        designer.enter_text("載頻 (MHz)", carrier)
        assert [axis.visible_curves for axis in designer.plots().axes] == curves
        for button in ("新增", "設計"):
            assert designer.observe(button).enabled is (curves == drawn), carrier
    designer.enter_text("載頻 (MHz)", "5100")

    designer.enter_text("時長 (ns)", "95")
    assert designer.plots().axes[0].xlim == (0.0, 95.0)
    for caption, value in (("β (ns)", "-7"), ("c₂", "0.25")):
        before = designer.plots()
        designer.enter_text(caption, value)
        assert designer.plots() != before, caption
    designer.press_key(Qt.Key.Key_Up, object_name="fast_drag.harmonics")
    assert designer.observe(object_name="fast_drag.c4").visible

    designer.click("新增")
    designer.click("新增")
    _edit_cell(designer, 0, 3, "2")
    assert _rows(designer) == [("5100", "3", "1", "2"), ("5100", "3", "1", "1")]
    assert [len(axis.annotations) for axis in designer.plots().axes[1:]] == [1, 1]
    designer.click_table_cell(1, 0, object_name=_TABLE)
    designer.click("刪除選取列")
    assert [len(axis.annotations) for axis in designer.plots().axes[1:]] == [0, 1]

    draft = _draft(designer)
    assert draft == ("95", "5100", "1", "0.25", "0", "0", "-7", _rows(designer)[0])
    designer.close_window()
    assert _draft(host.open()) == draft
    assert _draft(host.start()) == draft


def test_design_fills_the_shape_and_warns_at_the_beta_bound(host: DesignerHost) -> None:
    designer = host.start(
        duration="80",
        carrier="5100",
        beta="7",
        avoid=[AvoidLine(5112.5, 1.25, 1, 1), AvoidLine(5105, 0.25, 1, 2)],
    )
    before = designer.plots()
    designer.click("設計")
    status = designer.status().text
    assert status.startswith("設計完成") and "清單外" not in status
    assert _text(designer, "beta") != "7"
    assert (_text(designer, "c2"), _text(designer, "c3")) != ("0", "0")
    assert designer.plots() != before

    designer = host.start(
        duration="80", carrier="0", weights=["1"], avoid=[AvoidLine(-6.25, 0, 1, 2)]
    )
    designer.click("設計")
    assert "清單外" in designer.status().text
    assert float(_text(designer, "beta")) == pytest.approx(-80.0)


def test_avoid_rows_keep_valid_values_and_scroll_past_eight(qapp: QApplication) -> None:
    table = AvoidTable()
    table.append(5100.0)
    table.show()
    ui = ComponentDriver(table)
    for column, typed, kept in (
        (3, "7", "2"),
        (3, "-5", "1"),
        (0, "abc", "5100"),
        (0, "", "5100"),
        (1, "100001", "3"),
        (1, "1.25", "1.25"),
    ):
        _edit_cell(ui, 0, column, typed)
        assert _rows(ui)[0][column] == kept, typed

    for _ in range(7):
        table.append(5100.0)
    eight = table.height()
    table.append(5100.0)
    assert (table.height(), len(table.lines()), len(_rows(ui))) == (eight, 9, 8)
    for _ in range(2):
        ui.click_table_cell(0, 0, object_name=_TABLE)
        table.remove_selected()
    assert table.height() < eight and len(_rows(ui)) == 7
    table.dispose()
    table.close()
    table.deleteLater()


def test_a_field_that_is_not_a_number_is_named(host: DesignerHost) -> None:
    designer = host.start(carrier="5100")
    # Each field is read before the ones already broken.
    for caption in ("β (ns)", "c₁", "時長 (ns)"):
        designer.enter_text(caption, "abc")
        assert designer.status().text == f"{caption} 必須是數字"


def test_designs_save_beside_each_other_and_load_without_writing(
    host: DesignerHost,
) -> None:
    designer = host.start(
        duration="80.13",
        carrier="4772.093",
        weights=["1.0", "0.0", "0.0", "0.125"],
        beta="-2.5",
        avoid=[AvoidLine(4712.5, 2.5, 1, 2)],
    )
    assert not designer.observe("存設計檔…").enabled
    foreign = host.new_entry("other")
    designer.click("存設計檔…")
    directory = host.new_entry("current")
    saved = _draft(designer)
    designer.click("存設計檔…")
    first = directory / "fast_drag_80p13ns_4772p093MHz.json"
    second = directory / "fast_drag_80p13ns_4772p093MHz_2.json"
    assert first.name in designer.status().text
    designer.enter_text("β (ns)", "5")
    designer.click("存設計檔…")
    assert second.name in designer.status().text
    assert load_fast_drag_design_file(first).beta_ns == -2.5
    assert load_fast_drag_design_file(second).beta_ns == 5

    designer.enter_text("載頻 (MHz)", "5100")
    designer.click_table_cell(0, 0, object_name=_TABLE)
    designer.click("刪除選取列")
    edited = _draft(designer)
    host.controller.control_identity.connect("remote", "remote", "owner")
    assert not designer.observe("存設計檔…").enabled
    files = (host.cache, first, second)
    before = [path.read_bytes() for path in files]
    designer.choose_file(
        "載入設計檔…", foreign / first.name, chooser_title="載入設計檔"
    )
    assert str(directory) in designer.status().text
    assert _draft(designer) == edited
    designer.choose_file("載入設計檔…", first, chooser_title="載入設計檔")
    assert _draft(designer) == saved
    assert designer.plots().axes[0].xlim == (0.0, 80.13)
    assert [path.read_bytes() for path in files] == before
    assert set(directory.iterdir()) == {first, second}


def test_registering_a_waveform_never_replaces_one(host: DesignerHost) -> None:
    def register() -> None:
        designer.click("註冊波形")
        prompt = designer.dialog("註冊波形")
        assert prompt.focused_input().text == name
        prompt.click("OK")

    name = "fast_drag_80p13ns_4772p093MHz"
    assets = host.controller.arb_waveforms
    identity = host.controller.control_identity
    designer = host.start(duration="80.13", carrier="4772.093", beta="7")
    assert not designer.observe("註冊波形").enabled
    host.new_entry("current")
    identity.connect("remote", "remote", "owner")
    assert not designer.observe("註冊波形").enabled
    assert designer.observe("設計").enabled
    identity.reclaim_local()

    register()
    assert name in designer.status().text
    first = assets.load_data(name)
    assert first.recipe is not None and first.recipe.segments[0].formula
    designer.enter_text("β (ns)", "-7")
    register()
    assert f"{name}_2" in designer.status().text
    assert set(assets.list_data_keys()) == {name, f"{name}_2"}
    assert (assets.load_data(name).qdata == first.qdata).all()
    assert (assets.load_data(f"{name}_2").qdata != first.qdata).any()
