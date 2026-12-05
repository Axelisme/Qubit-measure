"""Operator-facing FAST-DRAG designer interactions in Measure's named window."""

from collections.abc import Callable
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.remote.dialogs import DialogName
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.control_identity import ControlIdentity
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.services.arb_waveform import ArbWaveformService
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.fast_drag_design_file import load_fast_drag_design_file
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure.ui._main_window_fakes import (
    MainWindowControlFactory,
    apply_window_defaults,
    mock_ctrl,
)

_TITLE = "FAST-DRAG designer"
_TABLE = "fast_drag.avoid"


@pytest.fixture(autouse=True)
def isolate_designer_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path / "cache"))


def _open(main: ComponentDriver) -> ComponentDriver:
    main.select_menu("More ▾", (f"{_TITLE}…",))
    return main.dialog(_TITLE)


def _open_and_commit_carrier(main: ComponentDriver, evidence: Path) -> ComponentDriver:
    main.menu_actions("More ▾", evidence=evidence / "01-more.png")
    designer = _open(main)
    designer.screenshot(evidence / "01-open.png")
    assert not designer.observe("新增").enabled
    assert not designer.observe("設計").enabled
    assert all(axis.visible_curves == 0 for axis in designer.plots().axes)

    designer.enter_text("載頻 (MHz)", "100001")
    assert not designer.observe("新增").enabled
    assert not designer.observe("設計").enabled

    designer.enter_text("載頻 (MHz)", "0")
    designer.screenshot(evidence / "01-carrier-committed.png")
    assert designer.observe("新增").enabled
    assert designer.observe("設計").enabled
    assert [axis.visible_curves for axis in designer.plots().axes] == [3, 2, 2]
    return designer


def _rows(designer: ComponentDriver) -> tuple[tuple[str, ...], ...]:
    return tuple(row.columns for row in designer.table_rows(object_name=_TABLE))


def _replace_focused(designer: ComponentDriver, value: str) -> None:
    designer.press_key(Qt.Key.Key_A, modifiers=Qt.KeyboardModifier.ControlModifier)
    if value:
        designer.type_text(value)
    else:
        designer.press_key(Qt.Key.Key_Backspace)


def _edit_avoid_table(designer: ComponentDriver, evidence: Path) -> None:
    designer.enter_text("載頻 (MHz)", "5100")
    designer.click("新增")
    assert _rows(designer) == (("5100", "3", "1", "1"),)
    designer.click_table_cell(0, 3, object_name=_TABLE)
    designer.press_key(Qt.Key.Key_F2, object_name=_TABLE)
    _replace_focused(designer, "7")
    assert designer.focused_input().text == "7"
    assert len(designer.plots().axes[1].annotations) == 1
    assert not designer.plots().axes[2].annotations
    designer.press_key(Qt.Key.Key_Return)
    assert _rows(designer) == (("5100", "3", "1", "2"),)
    assert not designer.plots().axes[1].annotations
    assert len(designer.plots().axes[2].annotations) == 1

    designer.click_table_cell(0, 0, object_name=_TABLE, double_click=True)
    _replace_focused(designer, "abc")
    assert designer.focused_input().text in ("", "5100")
    _replace_focused(designer, "")
    designer.press_key(Qt.Key.Key_Return)
    assert _rows(designer)[0][0] == "5100"

    designer.click_table_cell(0, 1, object_name=_TABLE)
    designer.type_text("100001", object_name=_TABLE)
    assert designer.focused_input().text == "100001"
    designer.press_key(Qt.Key.Key_Tab)
    assert _rows(designer)[0][1] == "3"
    designer.press_key(Qt.Key.Key_Escape)  # Tab may open the adjacent cell editor.
    designer.click_table_cell(0, 0, object_name=_TABLE)
    designer.type_text("5080", object_name=_TABLE)
    designer.press_key(Qt.Key.Key_Return)
    assert _rows(designer) == (("5080", "3", "1", "2"),)
    designer.screenshot(evidence / "02-edit-table.png")


def test_avoid_table_stops_growing_at_eight_rows(
    browser_host: MainWindow, tmp_path: Path
) -> None:
    designer = _open(ComponentDriver(browser_host))
    designer.enter_text("載頻 (MHz)", "5100")
    for _ in range(8):
        designer.click("新增")
    assert len(_rows(designer)) == 8
    eight_rows = designer.observe(object_name=_TABLE).bounds
    designer.click("新增")
    assert designer.observe(object_name=_TABLE).bounds == eight_rows
    assert len(_rows(designer)) == 8
    designer.screenshot(tmp_path / "scrolling-table.png")
    designer.click_table_cell(0, 0, object_name=_TABLE)
    designer.click("刪除選取列")
    assert len(_rows(designer)) == 8
    designer.click_table_cell(0, 0, object_name=_TABLE)
    designer.click("刪除選取列")
    assert len(_rows(designer)) == 7
    assert designer.observe(object_name=_TABLE).bounds != eight_rows


def _edit_cell(designer: ComponentDriver, row: int, col: int, value: str) -> None:
    designer.click_table_cell(row, col, object_name=_TABLE, double_click=True)
    _replace_focused(designer, value)
    designer.press_key(Qt.Key.Key_Return)


def _design_and_edit_preview(designer: ComponentDriver, evidence: Path) -> None:
    designer.enter_text("時長 (ns)", "80")
    _edit_cell(designer, 0, 0, "5112.5")
    _edit_cell(designer, 0, 1, "1.25")
    _edit_cell(designer, 0, 3, "-5")
    designer.click("新增")
    _edit_cell(designer, 1, 0, "5105")
    _edit_cell(designer, 1, 1, "0.25")
    _edit_cell(designer, 1, 3, "2")
    designer.enter_text("β (ns)", "7")
    before_design = designer.plots()
    designer.screenshot(evidence / "03-beta-before-design.png")
    designer.click("設計")
    designer.screenshot(evidence / "03-design.png")
    status = designer.status().text
    assert status.startswith("設計完成")
    assert "清單外" not in status
    assert float(designer.text_input(object_name="fast_drag.beta").text) != 7.0
    assert _rows(designer) == (
        ("5112.5", "1.25", "1", "1"),
        ("5105", "0.25", "1", "2"),
    )
    assert any(
        float(designer.text_input(object_name=f"fast_drag.{name}").text) != 0
        for name in ("c2", "c3")
    )
    designed = designer.plots()
    assert designed.axes[1].annotations != before_design.axes[1].annotations
    assert designed.axes[2].annotations != before_design.axes[2].annotations

    designer.enter_text("β (ns)", "-7", commit=False)
    assert designer.plots() == designed
    designer.press_key(Qt.Key.Key_Return, object_name="fast_drag.beta")
    assert designer.plots() != designed
    assert designer.text_input(object_name="fast_drag.beta").text == "-7"
    designer.enter_text("c₂", "0.25", commit=False)
    manual = designer.plots()
    designer.press_key(Qt.Key.Key_Return, object_name="fast_drag.c2")
    assert designer.plots() != manual

    designer.enter_text("時長 (ns)", "95", commit=False)
    assert designer.plots().axes[0].xlim == (0.0, 80.0)
    designer.press_key(Qt.Key.Key_Return, object_name="fast_drag.duration")
    assert designer.plots().axes[0].xlim == (0.0, 95.0)
    before_arrow = designer.plots().axes[1].xlim
    spin = designer.observe(object_name="fast_drag.harmonics")
    assert spin.bounds is not None
    x, y, width, height = spin.bounds
    designer.click_at(x + width - 7, y + height // 4)
    assert designer.observe(object_name="fast_drag.c4").visible
    assert designer.plots().axes[1].xlim != before_arrow
    assert designer.text_input(object_name="fast_drag.c2").text == "0.25"
    assert designer.text_input(object_name="fast_drag.beta").text == "-7"
    designer.screenshot(evidence / "03-manual.png")


@pytest.fixture
def designer_session() -> tuple[BaseEventBus, ContextService, ArbWaveformService]:
    bus = BaseEventBus()
    state = SessionState(SessionEnv(parameters=None, soc=None, soccfg=None))
    context = ContextService(state, bus, bind_assets=ArbWaveformDatabase.info_at)
    return bus, context, ArbWaveformService(state)


@pytest.fixture
def example_entry(tmp_path: Path) -> ResultEntry:
    return ResultEntry.create(
        "example", result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )


@pytest.fixture
def designer_authority(
    main_window_control_factory: MainWindowControlFactory,
) -> ControlIdentity:
    return main_window_control_factory()


@pytest.fixture
def make_measure_window(
    qapp: QApplication,
    main_window_control_factory: MainWindowControlFactory,
    designer_session: tuple[BaseEventBus, ContextService, ArbWaveformService],
    designer_authority: ControlIdentity,
) -> Callable[[], MainWindow]:
    bus, context, assets = designer_session

    def make() -> MainWindow:
        ctrl = apply_window_defaults(mock_ctrl(main_window_control_factory))
        ctrl.control_identity = designer_authority
        ctrl.get_bus.return_value = bus
        ctrl.context_control = context
        ctrl.get_session_env.side_effect = context.get_session_env
        ctrl.arb_waveforms = assets
        host = MainWindow(
            ctrl, templates=lambda: {}, dialog_presenter=RecordingDialogPresenter()
        )
        main_window_control_factory.own(host)
        host.show()
        qapp.processEvents()
        return host

    return make


def _inputs(designer: ComponentDriver) -> tuple[str, ...]:
    return tuple(
        designer.text_input(object_name=f"fast_drag.{name}").text
        for name in ("duration", "carrier", "c1", "c2", "c3", "c4", "beta")
    )


def test_designer_operator_workflow(
    make_measure_window: Callable[[], MainWindow], tmp_path: Path
) -> None:
    host = make_measure_window()
    main = ComponentDriver(host)
    designer = _open_and_commit_carrier(main, tmp_path)
    _edit_avoid_table(designer, tmp_path)
    _design_and_edit_preview(designer, tmp_path)
    expected_inputs = _inputs(designer)
    expected_rows = _rows(designer)

    designer.close_window()
    main.screenshot(tmp_path / "06-closed.png")
    assert all(dialog.title != _TITLE for dialog in main.dialogs())
    designer = _open(main)
    designer.screenshot(tmp_path / "06-reopened.png")
    assert _inputs(designer) == expected_inputs
    assert _rows(designer) == expected_rows

    host.dispose()
    restarted = _open(ComponentDriver(make_measure_window()))
    restarted.screenshot(tmp_path / "06-restarted.png")
    assert restarted.observe(object_name="fast_drag.c4").visible
    assert _inputs(restarted) == expected_inputs
    assert _rows(restarted) == expected_rows
    assert restarted.plots().axes[0].xlim == (0.0, 95.0)


def test_design_warns_when_beta_reaches_the_bound(
    make_measure_window: Callable[[], MainWindow], tmp_path: Path
) -> None:
    designer = _open(ComponentDriver(make_measure_window()))
    designer.enter_text("時長 (ns)", "80")
    designer.enter_text("載頻 (MHz)", "0")
    for _ in range(2):
        designer.press_key(Qt.Key.Key_Down, object_name="fast_drag.harmonics")
    designer.click("新增")
    _edit_cell(designer, 0, 0, "-6.25")
    _edit_cell(designer, 0, 1, "0")
    _edit_cell(designer, 0, 3, "2")
    designer.screenshot(tmp_path / "01-before-design.png")

    designer.click("設計")
    designer.screenshot(tmp_path / "02-design-warning.png")
    status = designer.status().text
    assert status.startswith("設計完成")
    assert "清單外" in status
    assert float(
        designer.text_input(object_name="fast_drag.beta").text
    ) == pytest.approx(-80.0)


def test_register_waveform_creates_formula_asset_without_replacing_it(
    make_measure_window: Callable[[], MainWindow],
    designer_session: tuple[BaseEventBus, ContextService, ArbWaveformService],
    example_entry: ResultEntry,
    tmp_path: Path,
    designer_authority: ControlIdentity,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, context, assets = designer_session
    designer = _open(ComponentDriver(make_measure_window()))
    designer.enter_text("時長 (ns)", "80.13")
    designer.enter_text("載頻 (MHz)", "4772.093")
    designer.enter_text("β (ns)", "7")
    assert not designer.observe("註冊波形").enabled
    assert designer.observe("設計").enabled
    designer.screenshot(tmp_path / "04-no-entry.png")

    context.install_entry(example_entry)
    assert designer.observe("註冊波形").enabled
    designer_authority.connect("remote-client", "remote", "owner")
    assert not designer.observe("註冊波形").enabled
    assert designer.observe("設計").enabled
    assert [axis.visible_curves for axis in designer.plots().axes] == [3, 2, 2]
    designer.screenshot(tmp_path / "04-read-only.png")
    designer_authority.reclaim_local()

    stem = "fast_drag_80p13ns_4772p093MHz"
    _accept_waveform_name(designer, stem, tmp_path / "04-name.png")
    assert stem in designer.status().text
    waveform = assets.load_data(stem)
    recipe = waveform.recipe
    assert recipe is not None
    assert recipe.render_samples_per_us == 10_000
    assert recipe.segments[0].formula
    designer.screenshot(tmp_path / "04-registered.png")

    designer.enter_text("β (ns)", "-7")
    _accept_waveform_name(designer, stem, tmp_path / "04-name-again.png")
    assert f"{stem}_2" in designer.status().text
    assert set(assets.list_data_keys()) == {stem, f"{stem}_2"}
    assert (assets.load_data(stem).qdata == waveform.qdata).all()
    assert (assets.load_data(f"{stem}_2").qdata != waveform.qdata).any()
    designer.screenshot(tmp_path / "04-registered-again.png")

    list_data_keys = assets.list_data_keys
    repository = ArbWaveformDatabase(assets.root_path())

    def list_with_late_asset() -> list[str]:
        keys = list_data_keys()
        repository.create_from_formula("custom_drag", recipe, overwrite=False)
        return keys

    # The port has no hook between the designer's listing and write. Publish as
    # another writer after the returned snapshot, leaving the real writer active.
    with monkeypatch.context() as publication:
        publication.setattr(assets, "list_data_keys", list_with_late_asset)
        _accept_waveform_name(
            designer, stem, tmp_path / "04-custom-name.png", new_name="custom_drag"
        )
    assert "custom_drag_2" in designer.status().text
    assert assets.load_data("custom_drag").recipe == recipe
    assert (
        assets.load_data("custom_drag_2").recipe == assets.load_data(f"{stem}_2").recipe
    )
    designer.screenshot(tmp_path / "04-registered-custom.png")


def _accept_waveform_name(
    designer: ComponentDriver,
    default: str,
    evidence: Path,
    *,
    new_name: str | None = None,
) -> None:
    designer.click("註冊波形")
    prompt = designer.dialog("註冊波形")
    assert prompt.focused_input().text == default
    if new_name is not None:
        _replace_focused(prompt, new_name)
    prompt.screenshot(evidence)
    prompt.click("OK")


def _author_design_to_save(designer: ComponentDriver) -> None:
    designer.enter_text("時長 (ns)", "80.13")
    designer.enter_text("載頻 (MHz)", "4772.093")
    designer.press_key(Qt.Key.Key_Up, object_name="fast_drag.harmonics")
    designer.click("新增")
    _edit_cell(designer, 0, 0, "4712.5")
    _edit_cell(designer, 0, 1, "2.5")
    _edit_cell(designer, 0, 2, "0.75")
    _edit_cell(designer, 0, 3, "2")
    designer.enter_text("c₄", "0.125")
    designer.enter_text("β (ns)", "-2.5")


def test_save_and_load_design_round_trips_fields_without_writing_on_load(
    make_measure_window: Callable[[], MainWindow],
    designer_session: tuple[BaseEventBus, ContextService, ArbWaveformService],
    example_entry: ResultEntry,
    tmp_path: Path,
    designer_authority: ControlIdentity,
) -> None:
    _, context, assets = designer_session
    designer = _open(ComponentDriver(make_measure_window()))
    directory = example_entry.fast_drag_designs_path
    assert not designer.observe("存設計檔…").enabled
    assert not directory.exists()
    context.install_entry(example_entry)
    _author_design_to_save(designer)
    expected_inputs = tuple(map(float, _inputs(designer)))
    expected_rows = _rows(designer)

    assert designer.observe("存設計檔…").enabled
    designer.click("存設計檔…")
    original = directory / "fast_drag_80p13ns_4772p093MHz.json"
    assert original.name in designer.status().text
    before = original.read_bytes()
    designer.screenshot(tmp_path / "05-saved.png")

    designer.enter_text("β (ns)", "5")
    designer.click("存設計檔…")
    duplicate = directory / "fast_drag_80p13ns_4772p093MHz_2.json"
    assert duplicate.name in designer.status().text
    assert load_fast_drag_design_file(duplicate).beta_ns == 5
    assert original.read_bytes() == before
    designer.screenshot(tmp_path / "05-saved-again.png")

    designer.enter_text("時長 (ns)", "90")
    designer.enter_text("載頻 (MHz)", "5100")
    designer.press_key(Qt.Key.Key_Down, object_name="fast_drag.harmonics")
    designer.click_table_cell(0, 0, object_name=_TABLE)
    designer.click("刪除選取列")
    assert not designer.observe(object_name="fast_drag.c4").visible
    assert not _rows(designer)
    designer_authority.connect("remote-client", "remote", "owner")
    assert not designer.observe("存設計檔…").enabled
    assert designer.observe("載入設計檔…").enabled
    designer.screenshot(tmp_path / "05-before-read-only-load.png")

    cache = tmp_path / "cache" / "gui" / "fast_drag_designer.json"
    cache_before = cache.read_bytes()
    duplicate_before = duplicate.read_bytes()
    designer.choose_file(
        "載入設計檔…",
        original,
        chooser_title="載入設計檔",
        evidence=tmp_path / "05-chooser.png",
    )
    assert designer.observe(object_name="fast_drag.c4").visible
    assert tuple(map(float, _inputs(designer))) == expected_inputs
    assert _rows(designer) == expected_rows
    assert designer.plots().axes[0].xlim == (0.0, 80.13)
    assert designer.observe("設計").enabled
    assert set(directory.iterdir()) == {original, duplicate}
    assert (
        original.read_bytes() == before and duplicate.read_bytes() == duplicate_before
    )
    assert cache.read_bytes() == cache_before
    assert not assets.list_data_keys()
    designer.screenshot(tmp_path / "05-loaded-read-only.png")


def test_designer_named_window_can_open_in_read_only_measure(
    make_measure_window: Callable[[], MainWindow],
    designer_authority: ControlIdentity,
) -> None:
    host = make_measure_window()
    designer_authority.connect("remote-client", "remote", "owner")
    name = DialogName.FAST_DRAG_DESIGNER
    host.open_dialog(name)
    assert name in host.list_open_dialogs()
    assert host.take_dialog_screenshot(name).startswith(b"\x89PNG")
    host.close_dialog(name)
    assert name not in host.list_open_dialogs()
