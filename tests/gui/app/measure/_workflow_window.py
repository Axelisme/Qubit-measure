"""The main window with synthetic workflows, driven as a user would."""

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from threading import Event

from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.widgets.dialog_presenter import DialogRefStore, QtDialogPresenter

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._offline_app import offline_controller
from tests.gui.app.measure._synthetic import SampleAdapter
from tests.gui.app.measure._workflow_ask import (
    Native,
    asking,
    prepare_session,
    registration,
)


@workflow("timed", "Wait in two branches until stopped")
async def timed(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
    with env.child("left"), env.child("right"):
        await env.wait_until(env.started_at + timedelta(days=1))


class WorkflowWindow(ComponentDriver):
    """Drive the workflow tabs of window, whose real controller is ctrl."""

    def __init__(self, ctrl: Controller, window: MainWindow) -> None:
        super().__init__(window)
        self.ctrl = ctrl
        self.window = window
        self.control = ctrl.workflow_control()

    def switch_family(self) -> str:
        """Change between experiment and workflow tabs; return the choice's caption."""
        caption = next(
            action.text
            for action in self.menu_actions("More ▾")
            if action.object_name == "main.more.workflow"
        )
        self.select_menu("More ▾", (caption,))
        return caption

    def open(self, name: str) -> None:
        """Open a tab of the shown family from New Tab."""
        self.select_menu("New Tab ▾", (name,))

    def text(self, object_name: str) -> str | None:
        """Read a named widget of the shown tab, or None when it is not on screen."""
        shown = (w for w in self.visible().widgets if w.object_name == object_name)
        return next((widget.text for widget in shown), None)

    def value(self) -> str | None:
        """Read the value field of the shown Plan or Tunables page."""
        return self.text("form.input.value")

    def enter_value(self, value: str) -> None:
        self.enter_text(object_name="form.input.value", value=value)

    def commands(self) -> dict[str, bool]:
        """Map each run command on screen to whether it is enabled."""
        names = ("Refresh", "Defaults", "Start", "Stop")
        return {w.text: w.enabled for w in self.visible().widgets if w.text in names}

    def start(self, lifecycle: str) -> None:
        self.click("Start")
        self.wait(lifecycle)

    def wait(self, lifecycle: str) -> None:
        """Wait until the shown tab reports lifecycle."""
        qt_until(
            lambda: self.text("workflow.status") == lifecycle,
            label=f"workflow {lifecycle}",
        )

    def wait_question(self, point: int) -> None:
        qt_until(
            lambda: f'"point": {point}' in (self.text("workflow.ask") or ""),
            label=f"question {point} on screen",
        )


def workflow_window(qapp: QApplication, tmp_path: Path) -> Iterator[WorkflowWindow]:
    """Show workflow tabs offering timed and asking, then stop and drain their runs."""
    registry = Registry()
    registry.register("experiment", SampleAdapter)
    ctrl = offline_controller(tmp_path, registry)
    prepare_session(ctrl.session_services, tmp_path)
    control = ctrl.workflow_control()
    control.configure((registration(timed), asking()))
    window = MainWindow(
        ctrl,
        templates=lambda: {},
        dialog_presenter=QtDialogPresenter(
            DialogRefStore(), non_modal_notifications=True
        ),
    )
    ctrl.add_view(window)
    window.refresh_context_panel()
    window.show()
    qapp.processEvents()
    destroyed = Event()
    window.destroyed.connect(destroyed.set)
    flow = WorkflowWindow(ctrl, window)
    flow.switch_family()
    try:
        yield flow
    finally:
        # close() drains but does not cancel a wait or Ask left by a failed assertion.
        for tab in control.tabs():
            if tab.busy and tab.run_id is not None:
                control.stop(tab.run_id)
        ctrl.close()
        if not destroyed.is_set():
            window.dispose()
        qapp.processEvents()
