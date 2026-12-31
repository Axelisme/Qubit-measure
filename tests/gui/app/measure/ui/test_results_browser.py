"""The Results browser window: browse saved runs, compare them and load one."""

import json
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import ExperimentResolution
from zcu_tools.gui.app.measure.services.load import LoadTabResultOutcome
from zcu_tools.gui.app.measure.services.results_index import (
    ResultEntryBatch,
    ResultsIndex,
    scan_results,
)
from zcu_tools.gui.app.measure.services.results_index_owner import ResultsScanState
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.app.measure.ui.results_browser import ResultsBrowserWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import NativeSaveSession
from tests.gui.app.measure._saved_runs import CFG, png, save_run, write_native
from tests.gui.app.measure.ui._results_browser_support import (
    GALLERY,
    cards,
    click_figure,
    clipboard,
    figure_action,
    figures,
    navigation,
    navigation_path,
    picture,
    wait_for_results,
)

_FIRST, _SECOND = "20261021T010000Z-aaaaaa", "20261022T010000Z-bbbbbb"
_COMPARISON = "results.comparison_table"


class BrowserHost:
    """The browser window on its own. A case plays the scan and answers Load."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.resolved: list[str | None] = []
        self.resolution = ExperimentResolution("saving", None)
        self.opened: list[tuple[str, str]] = []
        self.failure: Exception | None = None
        self.deliver: Callable[[ResultsScanState], None] = lambda state: None
        ctrl = MagicMock(spec=Controller)
        ctrl.get_project_root.return_value = str(root)
        ctrl.query_results.side_effect = AssertionError("Opening must not scan")
        ctrl.watch_results_index.side_effect = self._watch
        ctrl.resolve_experiment.side_effect = self._resolve
        ctrl.tab_control.open_tab_from_file.side_effect = self._open
        self.window = ResultsBrowserWindow(ctrl)
        self.window.show()
        self.ui = ComponentDriver(self.window)

    def _watch(
        self, listener: Callable[[ResultsScanState], None]
    ) -> Callable[[], None]:
        self.deliver = listener
        listener(ResultsScanState(ResultsIndex(self.root, ())))
        return lambda: None

    def _resolve(self, experiment: str | None) -> ExperimentResolution:
        self.resolved.append(experiment)
        return self.resolution

    def _open(self, adapter: str, path: str) -> LoadTabResultOutcome:
        if self.failure is not None:
            raise self.failure
        self.opened.append((adapter, path))
        return LoadTabResultOutcome("loaded", path, "SavedReadout", None, False)

    def scan(self) -> ComponentDriver:
        self.deliver(ResultsScanState(scan_results(self.root), "ready"))
        QApplication.processEvents()
        return self.ui

    def text(self, name: str) -> str:
        return self.ui.observe(object_name=f"results.{name}").text

    def select(self, *path: str) -> None:
        """Click one navigation row, unfolding the rows above it."""
        for depth in range(1, len(path)):
            self.ui.expand_tree(
                navigation_path(self.ui, path[:depth]), object_name="results.navigation"
            )
        self.ui.select_tree_row(
            navigation_path(self.ui, path), object_name="results.navigation"
        )

    def rows(self, tree: str) -> set[tuple[str, ...]]:
        shown = self.ui.visible().tree_rows
        return {row.columns for row in shown if row.tree_name == f"results.{tree}"}

    def copy_json(self, tree: str, *path: str) -> str:
        """Choose Copy JSON on one row of a details tree."""
        self.ui.select_tree_row(path, object_name=f"results.{tree}")
        self.ui.invoke_context_action(action="Copy JSON", object_name=f"results.{tree}")
        return clipboard().text()


@pytest.fixture
def host(qapp: QApplication, tmp_path: Path) -> Iterator[BrowserHost]:
    browser, copied = BrowserHost(tmp_path), clipboard().text()
    clipboard().setText("nothing copied yet")
    yield browser
    clipboard().setText(copied)
    browser.window.dispose()
    browser.window.deleteLater()
    qapp.processEvents()


@pytest.fixture
def browser(host: BrowserHost) -> BrowserHost:
    """Three runs. Entries alpha and beta share a run name, point and experiment."""
    yellow, cyan = png("yellow"), png("cyan")
    several = {f"plot-{i}.png": cyan if i % 2 else yellow for i in range(8)}
    for entry, point, name, day, saved in (
        ("alpha", "p1", _FIRST, 21, several),
        ("alpha", "p2", _SECOND, 22, {"plot-0.png": yellow}),
        ("beta", "p1", _FIRST, 23, several),
    ):
        # Just past midnight here, and the day before as the file records it.
        west = timezone(timedelta(hours=-12))
        at = datetime(2026, 10, day, 0, 30).astimezone(west).isoformat()
        save_run(host.root, entry, name, point=point, started_at=at, figures=saved)
    host.scan()
    return host


def test_entries_arrive_without_disturbing_what_the_user_set_up(
    host: BrowserHost,
) -> None:
    ui = host.ui
    assert host.text("index_status") == "Indexing results…"
    assert host.text("focus") == "All results · 0 runs"
    for entry, experiment in (("alpha", "b"), ("beta", "a"), ("beta", "b")):
        name = f"{experiment}-000001"
        save_run(
            host.root, entry, name, experiment=experiment, figures={"f.png": png("red")}
        )
    batches: list[ResultEntryBatch] = []
    final = scan_results(host.root, on_entry=batches.append)
    part = ResultsIndex(host.root, batches[0].runs, database_root=final.database_root)
    host.deliver(ResultsScanState(part, "indexing", 1, 2))
    assert host.text("index_status") == "Indexing results: 1 / 2 entries · 1 runs"

    ui.enter_text(value="q2", object_name="results.search")
    ui.select_combo("b", object_name="results.experiment")
    figure_action(ui, 0, "Add to comparison")
    ui.select_tab("Gallery")
    host.select("alpha")
    ui.press_key(Qt.Key.Key_Left, object_name="results.navigation")
    assert set(navigation(ui)) == {("alpha",)}
    ui.close_window()
    host.window.show()
    host.deliver(ResultsScanState(final, "ready", 2, 2))

    assert host.text("index_status") == "Index ready: 3 runs · 0 issues"
    assert host.text("search") == "q2" and host.text("experiment") == "b"
    assert host.text("visible_count") == "2 / 3 runs"
    assert host.text("focus") == "alpha · 1 runs"
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison (1)")
    paths = set(navigation(ui))
    assert ("alpha", "p1") not in paths, "A folded entry must stay folded"
    assert {("alpha",), ("beta",), ("beta", "p1"), ("beta", "p1", "b")} <= paths


def test_both_groupings_keep_entries_apart(browser: BrowserHost) -> None:
    ui = browser.ui
    for grouping, middle in (
        ("Experiment → point", ("mux/readout", "p1")),
        ("Point → experiment", ("p1", "mux/readout")),
    ):
        ui.select_combo(grouping, object_name="results.group")
        captions = navigation(ui)
        assert {path for path in captions if len(path) == 1} == {("alpha",), ("beta",)}
        assert captions["alpha", *middle] == (
            "alpha  (2)",
            "mux/readout  (2)" if middle[0] == "mux/readout" else "p1  (1)",
            "p1  (1)" if middle[1] == "p1" else "mux/readout  (1)",
        )
        for entry, runs in (("alpha", 2), ("beta", 1)):
            browser.select(entry)
            assert browser.text("focus") == f"{entry} · {runs} runs"
            browser.select(entry, *middle)
            assert "1 runs" in browser.text("focus")
            browser.select(entry, *middle, "aaaaaa  ·  00:30:00")
            assert browser.text("focus") == f"{_FIRST} · 1 runs"
            assert f"{entry} / p1" in figures(ui)[0][1]
    browser.select("alpha", "p1")
    assert browser.text("focus") == "alpha / p1 · 1 runs"


def test_filters_narrow_the_tree_the_gallery_and_the_count(
    browser: BrowserHost,
) -> None:
    ui = browser.ui
    save_run(browser.root, "alpha", "other-cccccc", experiment="t1", summary={"x": 1})
    (browser.root / "Database/alpha/runs/bare").mkdir()
    browser.scan()
    assert browser.text("visible_count") == "5 / 5 runs"
    ui.select_combo("t1", object_name="results.experiment")
    assert browser.text("visible_count") == "1 / 5 runs"
    assert ("alpha", "p1", "t1") in navigation(ui) and ("beta",) not in navigation(ui)
    assert max(map(len, navigation(ui))) == 3, "Run lists stay folded"
    ui.select_combo("mux/readout", object_name="results.experiment")
    assert len(figures(ui)) == 3
    ui.enter_text(value=" BBBBBB ", object_name="results.search")
    assert browser.text("visible_count") == "1 / 5 runs"
    assert [_SECOND in tip for _, tip in figures(ui)] == [True]
    ui.enter_text(value="", object_name="results.search")

    assert not ui.observe(object_name="results.date_from").enabled
    ui.click("Filter by date")
    assert browser.text("visible_count") == "3 / 5 runs"
    for field, day, shown in (
        ("date_from", 22, 2),
        ("date_from", 21, 3),
        ("date_to", 21, 1),
        ("date_from", 22, 0),
    ):
        ui.open_calendar(object_name=f"results.{field}")
        ui.choose_calendar_day(day)
        assert browser.text(field) == f"2026-10-{day}"
        assert browser.text("visible_count") == f"{shown} / 5 runs", (field, day)
    assert "From date must not follow To date" in browser.text("feedback")
    assert not figures(ui)
    ui.click("Filter by date")
    assert browser.text("visible_count") == "3 / 5 runs"
    assert not browser.text("feedback")


def test_unreadable_items_are_listed_with_their_reasons(host: BrowserHost) -> None:
    outside = host.root / "outside"
    outside.mkdir()
    healthy = save_run(host.root, "good", "healthy")
    broken = host.root / "Database" / "broken"
    broken.symlink_to(outside, target_is_directory=True)
    for name, docs in (("no-cfg", {"metadata": {}}), ("no-metadata", {"cfg": {}})):
        healthy.with_name(name).mkdir()
        write_native(healthy.with_name(name), **docs)
    analysis = healthy.with_name("no-analysis") / "analysis"
    analysis.mkdir(parents=True)
    (analysis / "bad.json").write_text("{", encoding="utf-8")
    ui = host.scan()
    issues = ui.observe(object_name="results.issues")
    assert issues.visible and issues.text == "Cannot index: broken"
    assert str(broken) in issues.tooltip and "escapes" in issues.tooltip
    ui.enter_text(value="healthy", object_name="results.search")
    assert ui.observe(object_name="results.issues").visible
    assert host.text("visible_count") == "1 / 4 runs"
    ui.enter_text(value="", object_name="results.search")

    # Copy JSON has the whole reason: the temporary path fills the shortened row.
    for run, tree, section, reason in (
        ("no-cfg", "details", "Cfg error", "'cfg' not found"),
        ("no-metadata", "details", "Metadata error", "'metadata' not found"),
        ("no-analysis", "analysis", "bad.json", "Invalid JSON"),
    ):
        host.select(
            "good",
            "Global / unknown",
            "Unknown experiment",
            f"{run[-6:]}  ·  Unknown time",
        )
        ui.select_tab("Analysis" if tree == "analysis" else "Metadata / cfg")
        assert reason in host.copy_json(tree, section), run


def test_a_group_shows_one_figure_per_run_and_a_run_shows_all(
    browser: BrowserHost,
) -> None:
    ui = browser.ui
    assert [caption for caption, _ in figures(ui)] == [
        f"mux/readout · {run}\n{place} · 2026-10-{day} 00:30:00"
        for run, place, day in (
            ("aaaaaa", "alpha / p1", 21),
            ("bbbbbb", "alpha / p2", 22),
            ("aaaaaa", "beta / p1", 23),
        )
    ]
    left, right, below = cards(ui)[1]
    assert left.size() == right.size() and left.y() == right.y() < below.y()
    colour, shape = picture(ui, 0)
    assert colour == "#ffff00" and shape == pytest.approx(400 / 220, rel=0.03)

    click_figure(ui, 1)
    assert browser.text("focus") == f"{_SECOND} · 1 runs"
    assert browser.text("current_figure") == "Current figure: plot-0.png"
    assert [caption for caption, _ in figures(ui)] == ["plot-0.png"]
    assert cards(ui)[1][0].width() > 1.8 * left.width()
    ui.click("All results")
    click_figure(ui, 0)
    assert len(cards(ui)[1]) == 8
    for _ in range(4):
        ui.press_key(Qt.Key.Key_PageDown, object_name=GALLERY)
    assert "plot-7.png" in [caption for caption, _ in figures(ui)]


def test_a_run_without_figures_is_reached_from_the_tree(host: BrowserHost) -> None:
    (host.root / "Database/bare/runs/unknown").mkdir(parents=True)
    ui = host.scan()
    host.select(
        "bare", "Global / unknown", "Unknown experiment", "nknown  ·  Unknown time"
    )
    assert host.text("focus") == "unknown · 1 runs"
    assert host.text("current_figure") == "Current figure: none"
    assert not figures(ui) and ui.observe("No figures in this selection").visible
    assert {("point", "—"), ("experiment", "—"), ("time", "—")} <= host.rows("details")
    load = ui.observe("Load into analysis tab")
    assert (load.enabled, load.tooltip) == (False, "No data.h5 in this saved run")


def test_only_figures_on_screen_are_decoded(
    host: BrowserHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    red = png("red")
    for number in range(40):
        saved = host.root / f"Database/many/runs/run-{number:06d}/figures/plot.png"
        saved.parent.mkdir(parents=True)
        saved.write_bytes(red)
    reads: list[str] = []
    original = ResultsIndex.read_figure

    def read(index: ResultsIndex, key: str, selector: str) -> bytes:
        reads.append(key)
        return original(index, key, selector)

    # The screen looks the same however many hidden figures were decoded.
    monkeypatch.setattr(ResultsIndex, "read_figure", read)
    ui = host.scan()
    first = figures(ui)
    assert 0 < len(reads) <= len(first) < 10
    for page in range(20):
        ui.press_key(Qt.Key.Key_PageDown, object_name=GALLERY)
        if page == 1:
            assert not {*first} & {*figures(ui)}
            assert len(reads) < 30
    assert len(set(reads)) == 40
    reads.clear()
    for _ in range(20):
        ui.press_key(Qt.Key.Key_PageUp, object_name=GALLERY)
    assert figures(ui) == first and reads, "Old previews are not kept for ever"


def test_history_returns_to_each_earlier_screen(browser: BrowserHost) -> None:
    ui = browser.ui

    def screen() -> tuple[str, str, int]:
        return (
            browser.text("focus"),
            browser.text("current_figure").removeprefix("Current figure: "),
            len(cards(ui)[1]),
        )

    assert not ui.observe("Back").enabled and not ui.observe("Forward").enabled
    ui.enter_text(value="Q2", object_name="results.search")
    home = ("All results · 3 runs", "none", 3)
    first = (f"{_FIRST} · 1 runs", "plot-0.png", 8)
    second = (f"{_FIRST} · 1 runs", "plot-1.png", 8)
    click_figure(ui, 0)
    click_figure(ui, 1)
    ui.press_key(Qt.Key.Key_Escape)
    assert screen() == second
    for button, expected in (
        ("Back", first),
        ("Back", home),
        ("Forward", first),
        ("Forward", second),
        ("All results", home),
        ("Back", second),
    ):
        ui.click(button)
        assert screen() == expected, button
        assert browser.text("search") == "Q2"
    assert browser.rows("details") >= {("entry", "alpha")}
    browser.select("beta")
    assert not ui.observe("Forward").enabled, "A new visit drops what was ahead"
    ui.click("Back")
    assert screen() == second


def test_a_figure_opens_large_until_dismissed(browser: BrowserHost) -> None:
    ui = browser.ui
    click_figure(ui, 0)

    def bounds(name: str) -> tuple[int, int, int, int]:
        found = ui.observe(object_name=f"results.{name}").bounds
        assert found is not None
        return found

    def outside() -> None:
        x, y, _, _ = bounds("lightbox")
        ui.click_at(x + 2, y + 2)

    dismissals: list[Callable[[], None]] = [
        lambda: ui.press_key(Qt.Key.Key_Escape),
        outside,
        lambda: ui.click(object_name="results.lightbox.caption"),
        ui.close_window,
    ]
    for number, dismiss in enumerate(dismissals):
        browser.window.show()
        shown = number % 2
        click_figure(ui, shown)
        assert browser.text("lightbox.caption") == f"aaaaaa / plot-{shown}.png"
        assert ui.image_center_colour(object_name="results.lightbox.image") == (
            "#00ffff" if shown else "#ffff00"
        )
        ui.click(object_name="results.lightbox.image")
        assert ui.observe(object_name="results.lightbox").visible
        dismiss()
        assert not ui.observe(object_name="results.lightbox").visible, number
    browser.window.show()
    assert not ui.observe(object_name="results.lightbox").visible
    click_figure(ui, 1)
    for size in ((1400, 850), (1200, 1000)):
        ui.resize_window(*size)
        assert bounds("lightbox") == bounds("content")
        _, _, width, height = bounds("lightbox.image")
        _, _, area_width, area_height = bounds("lightbox.area")
        assert width / height == pytest.approx(400 / 220, rel=0.01)
        assert min(area_width - width, area_height - height) in (0, 1)


def test_details_shorten_long_values_but_copy_them_whole(
    browser: BrowserHost,
) -> None:
    ui = browser.ui
    click_figure(ui, 0)
    assert browser.rows("details") >= {
        ("cfg_type", str(CFG["cfg_type"])),
        ("frequency", "5100.0"),
        ("branch", '{"leaf": "bounded"}'),
        ("long", f"{'x' * 200} …"),
    }
    assert json.loads(browser.copy_json("details", "Cfg values")) == CFG["values"]
    ui.select_tab("Analysis")
    assert browser.rows("analysis") >= {("freq", "5100.0"), ("n_iter", "12")}
    # A row inside a section copies that whole section.
    parameters = browser.copy_json("analysis", "Parameters · analysis.json", "n_iter")
    assert json.loads(parameters) == {"n_iter": 12}


def test_a_figure_menu_copies_its_path_or_its_picture(browser: BrowserHost) -> None:
    ui = browser.ui
    click_figure(ui, 0)
    figure_action(ui, 1, "Copy path")
    path = browser.root / f"Database/alpha/runs/{_FIRST}/figures/plot-1.png"
    assert clipboard().text() == str(path)
    assert browser.text("feedback") == f"Copied path: {path}"
    figure_action(ui, 1, "Copy image")
    copied = clipboard().image()
    assert (copied.width(), copied.height()) == (400, 220)
    assert copied.pixelColor(200, 110).name() == "#00ffff"
    assert browser.text("feedback") == "Copied image: plot-1.png"


def test_pinned_runs_are_compared_side_by_side(browser: BrowserHost) -> None:
    ui = browser.ui
    figure_action(ui, 1, "Add to comparison")
    assert ui.tabs("Gallery").current == "Comparison (1)"
    run = ("alpha", "p1", "mux/readout", "aaaaaa  ·  00:30:00")
    browser.select(*run)
    for _ in range(2):
        ui.invoke_context_action(
            action="Add to comparison",
            object_name="results.navigation",
            tree_path=navigation_path(ui, run),
        )
        assert browser.text("pin_count") == "Pinned runs: 2", "A run is pinned once"
    assert [row.columns[:3] for row in ui.table_rows(object_name=_COMPARISON)] == [
        ("alpha", "p2", "mux/readout"),
        ("alpha", "p1", "mux/readout"),
    ]
    assert "bbbbbb" in browser.text("compare.header.0")
    assert "aaaaaa" in browser.text("compare.header.1")
    assert browser.text("compare.row.1") == "plot-1.png"
    assert browser.text("compare.missing.1.0") == "—"

    ui.resize_window(1400, 1400)
    ui.click(object_name="results.compare.image.1.1")
    assert browser.text("lightbox.caption") == "aaaaaa / plot-1.png"
    assert ui.image_center_colour(object_name="results.lightbox.image") == "#00ffff"
    ui.press_key(Qt.Key.Key_Escape)
    ui.click(object_name="results.compare.missing.1.0")
    assert not ui.observe(object_name="results.lightbox").visible

    ui.click(object_name="results.compare.header.0", double_click=True)
    assert ui.tabs("Gallery").current == "Gallery"
    assert browser.text("focus") == f"{_SECOND} · 1 runs"
    ui.click("Back")
    assert browser.text("focus") == f"{_FIRST} · 1 runs"
    ui.select_tab("Comparison (2)")
    ui.select_table_row("p1", object_name=_COMPARISON, double_click=True)
    assert browser.text("focus") == f"{_FIRST} · 1 runs"
    ui.select_tab("Comparison (2)")
    ui.click(object_name="results.compare.remove.0")
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison (1)")
    assert "aaaaaa" in browser.text("compare.header.0")
    ui.click("Clear comparison")
    assert ui.tabs("Gallery").captions == ("Gallery", "Comparison")
    assert ui.table_rows(object_name=_COMPARISON) == ()


def test_the_gallery_never_shows_a_figure_that_was_replaced(
    browser: BrowserHost,
) -> None:
    ui = browser.ui
    saved = browser.root / f"Database/alpha/runs/{_FIRST}/figures"
    click_figure(ui, 0)
    (saved / "plot-0.png").write_bytes(png("magenta"))
    ui.click("Back")
    assert picture(ui, 0)[0] == "#ff00ff"
    click_figure(ui, 0)
    (saved / "plot-1.png").write_bytes(b"not a picture")
    click_figure(ui, 1)
    assert figures(ui)[1][0] == "plot-1.png\nCannot decode saved PNG"
    # The same pictures behind a link: nothing but the path check can tell.
    saved.rename(browser.root / "outside")
    saved.symlink_to(browser.root / "outside", target_is_directory=True)
    click_figure(ui, 0)
    caption = figures(ui)[0][0]
    assert caption.startswith("plot-0.png\n") and "escapes indexed root" in caption
    assert not ui.observe(object_name="results.lightbox").visible
    assert browser.text("current_figure") == "Current figure: plot-0.png"


def test_the_comparison_refuses_to_open_a_figure_that_moved(
    browser: BrowserHost,
) -> None:
    ui = browser.ui
    figure_action(ui, 0, "Add to comparison")
    saved = browser.root / f"Database/alpha/runs/{_FIRST}/figures"
    saved.rename(browser.root / "outside")
    saved.symlink_to(browser.root / "outside", target_is_directory=True)
    cell = "results.compare.image.0.0"
    ui.click(object_name=cell)
    assert not ui.observe(object_name="results.lightbox").visible
    feedback = browser.text("feedback")
    assert feedback.startswith("Cannot open saved figure:")
    assert "plot-0.png" in feedback and "escapes indexed root" in feedback
    assert ui.image_center_colour(object_name=cell) == "#ffff00"


def test_load_opens_exactly_the_chosen_run_or_says_why_not(
    browser: BrowserHost,
) -> None:
    ui, load = browser.ui, "Load into analysis tab"
    button = ui.observe(load)
    assert (button.enabled, button.tooltip) == (False, "Select a run")
    data = browser.root / "Database/alpha/runs"
    other = ("alpha", "p2", "mux/readout", "bbbbbb  ·  00:30:00")
    browser.select(*other)
    ui.click("All results")
    click_figure(ui, 0)
    assert browser.resolved == [], "Browsing never asks which experiment this is"
    ui.click(load)
    assert browser.opened == [("saving", str(data / _FIRST / "data.h5"))]
    assert browser.text("feedback") == f"Loaded history: {browser.opened[0][1]}"

    def load_from_tree() -> None:
        ui.invoke_context_action(
            action=load,
            object_name="results.navigation",
            tree_path=navigation_path(ui, other),
        )

    load_from_tree()
    assert browser.opened[1:] == [("saving", str(data / _SECOND / "data.h5"))]
    browser.resolution = ExperimentResolution(None, "two adapters match")
    ui.click(load)
    assert browser.text("feedback") == "Cannot open analysis tab: two adapters match"
    browser.resolution = ExperimentResolution("saving", None)
    browser.failure = ValueError("unreadable data")
    ui.click(load)
    assert browser.text("feedback") == "Cannot open analysis tab: unreadable data"
    browser.failure = None

    browser.window.set_writable(writable=False)
    button = ui.observe(load)
    assert not button.enabled and "Local control is required" in button.tooltip
    load_from_tree()
    browser.window.set_writable(writable=True)
    database = browser.root / "Database"
    database.rename(browser.root / "moved")
    database.symlink_to(browser.root / "moved", target_is_directory=True)
    ui.click(load)
    assert browser.text("feedback") == (
        "Cannot open analysis tab: Database source changed. "
        "Restart Measure GUI to browse the current source."
    )
    assert len(browser.opened) == 2


def test_the_main_window_shows_the_loaded_tab_and_drops_a_failed_one(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    qapp: QApplication,
) -> None:
    session, ctrl, window, _ = live_ui
    session.save()
    saved = session.native_data_path.parent / "figures" / "saved.png"
    saved.parent.mkdir()
    saved.write_bytes(png("yellow"))
    ctrl.add_view(window)
    window.show()
    main = ComponentDriver(window)
    before = set(ctrl.tab_control.list_tab_ids())
    main.click("Results browser…")
    ui = main  # One driver reads both windows: the browser is the main window's child.
    wait_for_results(ui)
    click_figure(ui, 0)
    ui.click("Load into analysis tab")
    assert qapp.activeWindow() is window
    tabs = main.tabs("saving")
    assert len(tabs.captions) == 2 and tabs.current == tabs.captions[-1]

    session.native_data_path.write_bytes(b"not a native container")
    main.click("Results browser…")
    ui.click("Load into analysis tab")
    feedback = ui.observe(object_name="results.feedback").text
    assert feedback.startswith("Cannot open analysis tab: Could not read the data file")
    assert main.tabs("saving") == tabs
    for tab_id in set(ctrl.tab_control.list_tab_ids()) - before:
        ctrl.tab_control.close_tab(tab_id)
