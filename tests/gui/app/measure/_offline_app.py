"""The launched Measure window on a synthetic board, with one experiment tab."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.context import RunContext
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    Guide,
    PostAnalysis,
)
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.plotting.plots import Plots
from zcu_tools.simulators.environment import white_noise

from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._app_launch import LaunchedMeasureApp, launched_measure_app
from tests.gui.app.measure._native_save_support import AnalysisSavingAdapter
from tests.program._profiles import load_soccfg

EXPERIMENT = "offline"


def draw(plots: Plots, *names: str) -> None:
    """Show one labelled line figure per name, so its legend identifies it."""
    for name in names:
        figure, axes = plots.subplots(num=name)
        axes.plot([0, 1, 2], [0, 1, 0], label=name)
        axes.legend()
        figure.show()


def experiment(
    *,
    run_figures: Callable[[Plots], object] = lambda plots: None,
    analysis: Analysis[Any, Any, Any, Any] | None = None,
    post_analysis: PostAnalysis[Any, Any, Any, Any, Any] | None = None,
    guide: Guide | None = None,
) -> Adapter[Any, Any, Any, Any, Any, Any]:
    """Declare an experiment that acquires offline and draws with run_figures."""

    def run(cfg: Any, *, context: RunContext) -> Any:
        run_figures(context.plots)
        return AnalysisSavingAdapter.run(cfg, context=context)

    return Adapter(
        spec=AnalysisSavingAdapter.spec,
        make_form=AnalysisSavingAdapter.make_form,
        run=run,
        guide=guide,
        analysis=analysis,
        post_analysis=post_analysis,
    )


def offline_controller(root: Path, registry: Registry | None = None) -> Controller:
    """Return a real controller over root with no board, view or open entry.

    The caller closes it. Omitting registry gives an empty catalog.
    """
    return Controller(
        State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        registry if registry is not None else Registry(),
        None,
        BaseEventBus(),
        project_root=str(root),
        progress_transport=DirectProgressTransport(),
    )


@contextmanager
def offline_app(
    qapp: QApplication, tmp_path: Path, adapter: Adapter[Any, Any, Any, Any, Any, Any]
) -> Generator[tuple[LaunchedMeasureApp, ComponentDriver, str]]:
    """Launch with a synthetic board and adapter's tab open; yield its tab id."""
    registry = Registry()
    registry.register(EXPERIMENT, adapter)
    with launched_measure_app(qapp, tmp_path, registry=registry) as app:
        ctrl = app.controller
        ctrl.entry_control.new_entry(EntryRequest("offline"))
        ctrl.entry_control.new_point(PointCreateRequest("p", "", CommandOrigin("gui")))
        board = white_noise(load_soccfg(), std_adc=1.0, seed=1, routes=((0, 0),))
        ctrl.session_services.soc_connection.install_soc(board.soc, board.soccfg)
        tab_id = ctrl.tab_control.new_tab(EXPERIMENT)
        app.window.resize(1280, 800)
        flow = ComponentDriver(app.window)
        flow.click("Close")
        # Offscreen Qt has no window manager to do this, and shortcuts need it.
        app.window.activateWindow()
        try:
            yield app, flow, tab_id
        finally:
            board.devices.close_all_devices()


def previewed(flow: ComponentDriver) -> list[str]:
    """Return "stage/name" for each figure whose View button is on the Data page."""
    prefix = "dataFigureView/"
    return [
        widget.object_name.removeprefix(prefix)
        for widget in flow.visible().widgets
        if widget.object_name.startswith(prefix)
    ]


def press(flow: ComponentDriver, button: str) -> None:
    """Click button and wait until its operation has finished."""
    flow.click(button)
    wait_enabled(flow, button)


def wait_enabled(flow: ComponentDriver, button: str) -> None:
    """Wait until button is on screen and usable, with its page up to date."""
    qt_until(
        lambda: any(w.text == button and w.enabled for w in flow.visible().widgets),
        label=f"{button} enabled",
    )
    # Rows added to a visible page appear with the next event.
    QApplication.processEvents()
