"""Recover Analyze and Save through visible controls after a failed final draw."""

from collections.abc import Iterator
from pathlib import Path
from threading import Event

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis, AnalyzeRequest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.plotting.explicit import QtPlotHost
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.plotting.plots import Plots

from tests.experiment._saving_support import SavingCfg, SavingResult
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import (
    PaneParams,
    PaneSummary,
    SavingAdapter,
)
from tests.program._profiles import load_soccfg


@pytest.fixture
def preview_failure_window(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[MainWindow, Event]]:
    complete = Event()
    original_refresh = QtPlotHost.refresh

    def refresh(host: QtPlotHost, figure: Figure, *, final: bool = False) -> None:
        if final and figure.get_label() == "synthetic run":
            raise RuntimeError("synthetic final draw failed")
        original_refresh(host, figure, final=final)

    # The window fixes its Qt host; replace only the Run's final refresh with a failure.
    monkeypatch.setattr(QtPlotHost, "refresh", refresh)

    def acquire(
        cfg: SavingCfg, *, context: RunContext
    ) -> RunRecord[SavingCfg, SavingResult]:
        record = SavingAdapter.run(cfg, context=context)
        figure, axes = context.plots.subplots(num="measurement")
        figure.set_label("synthetic run")
        axes.plot(record.result.frequency, record.result.signal.real, label="Signal")
        axes.legend()
        figure.show()
        complete.wait()
        return record

    def analyze(
        req: AnalyzeRequest[RunRecord[SavingCfg, SavingResult], PaneParams],
        *,
        plots: Plots,
    ) -> PaneSummary:
        _, axes = plots.subplots(num="fit")
        result = req.run_result.result
        axes.plot(result.frequency, result.signal.real, label="Recovered analysis")
        axes.legend()
        return PaneSummary()

    registry = Registry()
    registry.register(
        "synthetic-recovery",
        Adapter(
            spec=SavingAdapter.spec,
            make_form=SavingAdapter.make_form,
            run=acquire,
            guide=None,
            analysis=Analysis(
                fn=analyze, options=lambda source, env: PaneParams(), writeback=None
            ),
        ),
    )
    soccfg = load_soccfg()
    ctrl = Controller(
        State(SessionEnv(parameters=None, soc=soccfg, soccfg=soccfg)),
        registry,
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
    )
    ctrl.session_services.soc_connection.install_soc(soccfg, soccfg)
    window = MainWindow(ctrl, templates=lambda: {})
    ctrl.add_view(window)
    ctrl.entry_control.new_entry(EntryRequest("recovery"))
    ctrl.entry_control.new_point(PointCreateRequest("point", "", CommandOrigin("gui")))
    window.show()
    qapp.processEvents()
    try:
        yield window, complete
    finally:
        complete.set()
        ctrl.close()
        window.dispose()
        qapp.processEvents()


def test_failed_final_draw_clears_preview_but_keeps_analyze_and_save_available(
    preview_failure_window: tuple[MainWindow, Event], tmp_path: Path
) -> None:
    window, complete = preview_failure_window
    driver = ComponentDriver(window)
    driver.select_menu("New Tab ▾", ("synthetic-recovery",))
    driver.screenshot(tmp_path / "01-ready.png")
    driver.click("Run")
    qt_until(lambda: driver.legends().texts == ("Signal",), label="live Run figure")
    driver.screenshot(tmp_path / "02-running.png")
    driver.select_tab("Data")
    assert driver.observe(object_name="dataFigureView/run/measurement").visible
    driver.screenshot(tmp_path / "03-live-data-preview.png")

    complete.set()
    qt_until(lambda: bool(driver.dialogs()), label="failed terminal dialog")
    driver.screenshot(tmp_path / "04-failed-data-preview.png")
    (notice,) = driver.dialogs()
    assert notice.title == "Run failed"
    assert (
        "Measurement data was retained in this tab. Save it to keep it on disk. "
        "Cause: synthetic final draw failed" in "\n".join(notice.texts)
    )
    assert driver.observe(object_name="previewEmpty_run").visible
    assert driver.observe("Save All").enabled
    driver.dialog("Run failed").click("OK")
    driver.screenshot(tmp_path / "05-ready-to-save.png")

    driver.select_tab("Analysis")
    assert driver.observe("Analyze").enabled
    driver.screenshot(tmp_path / "06-analysis-ready.png")
    assert any(widget.text.lower() == "gain:" for widget in driver.visible().widgets)
    driver.click("Analyze")
    qt_until(
        lambda: (
            driver.observe("Analyze").enabled
            and driver.legends().texts == ("Recovered analysis",)
        ),
        label="recovered analysis terminal",
    )
    assert not driver.dialogs()
    driver.screenshot(tmp_path / "07-analyzed.png")
    driver.select_tab("Data")
    driver.screenshot(tmp_path / "08-ready-to-save-analysis.png")
    driver.click("Save All")
    assert driver.status().text.startswith("Saved ")
    driver.screenshot(tmp_path / "09-saved.png")
