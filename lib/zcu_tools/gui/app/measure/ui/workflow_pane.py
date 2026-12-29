"""Driving workflow pane: render owner drafts and forward commands to the facet.

Visible run controls (Start follows run_admission; Refresh, Defaults and Plan stay
usable while another tab runs):

============================  ==============
Run state                     Controls
============================  ==============
Idle or terminal              Refresh, Defaults, Start
Running                       Stop
Waiting for an Ask answer     Stop
Pending or stopping           Stop
============================  ==============

Answer stays in Ask. Ask appears for a pending question or the latest retained
exchange, selects new questions, and keeps accepted/cancelled exchanges visible.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from pydantic import JsonValue, TypeAdapter
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.experiment.workflows import Actor
from zcu_tools.gui.app.measure.services.operation_gate import OperationKind
from zcu_tools.gui.app.measure.services.workflow_control import (
    WorkflowTabSnapshot,
)
from zcu_tools.gui.app.measure.services.workflow_run import QuestionExchange
from zcu_tools.gui.app.measure.services.workflow_tab import FormKind
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel, FormState
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.widgets.form import FormEditor
from zcu_tools.gui.widgets.selectable_text import make_label_selectable

from .run_admission import blocked_reason, config_notice
from .tab_defaults import DEFAULTS_MESSAGE, DEFAULTS_TITLE
from .workflow_figures import WorkflowFigures

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.gui.widgets.dialog_presenter import DialogPresenter

logger = logging.getLogger(__name__)

# Failures of the commands shared with an experiment tab open a dialog there too.
_DIALOG_TITLES = {
    "Refresh": "Refresh sources failed",
    "Defaults": "Reset config failed",
    "Start": "Start failed",
}


class WorkflowPane(QWidget):
    """Show Plan, Tunables and Ask for one facet-owned tab.

    The facet owns capture, lowering, tunables binding and run/lease lifetime.
    controller supplies the shared RUN gate and owner scheduler. tab_id names
    an open facet tab. dialog_presenter asks before discarding either draft and
    reports a failed Refresh, Defaults or Start.
    Call refresh on owner-loop polls and dispose after accepted close, before
    destroying Qt children. Rejected closes must leave the pane intact.
    """

    def __init__(
        self,
        controller: Controller,
        tab_id: str,
        parent: QWidget,
        *,
        dialog_presenter: DialogPresenter,
    ) -> None:
        super().__init__(parent)
        self._dialog_presenter = dialog_presenter
        self._ctrl = controller
        self._control = controller.workflow_control()
        self._tab_id = tab_id
        self._writable = True
        self._scope = LifetimeScope(self)
        self._editor_scopes: dict[FormKind, LifetimeScope] = {}
        self._editors: dict[FormKind, FormEditor[FormModel]] = {}
        self._states: dict[FormKind, FormState[FormModel]] = {}
        self._envs: dict[FormKind, FormEnv] = {}
        self._editing: dict[FormKind, bool] = {}
        self._ask_pending = False
        self._question_request_id: str | None = None
        self._pages: dict[FormKind, QVBoxLayout] = {}
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        left = QWidget(splitter)
        column = QVBoxLayout(left)
        self._subtabs = QTabWidget(left)
        self._add_form_page("plan", "Plan")
        self._add_form_page("tunables", "Tunables")
        self._add_ask_page()
        column.addWidget(self._subtabs, 1)
        self._cfg_notice = QLabel(left)
        self._cfg_notice.setObjectName("workflow.cfg_error")
        self._cfg_notice.setWordWrap(True)
        self._add_feedback(left, column)
        column.addWidget(self._cfg_notice)
        actions = QHBoxLayout()
        self._buttons: dict[str, QPushButton] = {}
        for caption in ("Refresh", "Defaults", "Start", "Stop"):
            button = QPushButton(caption, left)
            if caption == "Defaults":
                self._scope.connect(button.clicked, self._confirm_defaults)
            else:
                self._scope.connect(
                    button.clicked,
                    lambda _checked=False, command=caption: self._command(command),
                )
            self._buttons[caption] = button
            actions.addWidget(button)
        column.addLayout(actions)
        self._figures = WorkflowFigures(
            controller.owner_scheduler, lambda: self._control.plots(tab_id), splitter
        )
        splitter.addWidget(left)
        splitter.addWidget(self._figures)
        splitter.setSizes([420, 780])
        layout.addWidget(splitter)
        self._scope.add_cleanup(self._figures.dispose)
        self._control.set_plot_host(tab_id, self._figures)
        self._scope.add_cleanup(
            self._control.subscribe(self._scope.callback(self.refresh))
        )
        self._scope.add_cleanup(self._dispose_editors)
        self.refresh()

    def _add_feedback(self, parent: QWidget, column: QVBoxLayout) -> None:
        self._command_error: str | None = None
        self._command_notice: str | None = None
        self._terminal_error_run_id: str | None = None
        self._message = QLabel(parent)
        self._message.setObjectName("workflow.message")
        self._message.setWordWrap(True)
        make_label_selectable(self._message)
        column.addWidget(self._message)
        self._status = QLabel("idle", parent)
        self._status.setObjectName("workflow.status")
        make_label_selectable(self._status)
        column.addWidget(self._status)
        self._live_paths = QLabel(parent)
        self._live_paths.setObjectName("workflow.live_paths")
        self._live_paths.setToolTip("Where the workflow is now, one path per branch")
        self._live_paths.setWordWrap(True)
        make_label_selectable(self._live_paths)
        column.addWidget(self._live_paths)

    def _add_ask_page(self) -> None:
        page = QWidget(self._subtabs)
        layout = QVBoxLayout(page)
        self._ask_page = page
        self._question_label = QLabel("No question pending.", page)
        self._question_label.setObjectName("workflow.ask")
        self._question_label.setWordWrap(True)
        make_label_selectable(self._question_label)
        layout.addWidget(self._question_label)
        self._answer_schema = QLabel(page)
        self._answer_schema.setObjectName("workflow.answer_schema")
        self._answer_schema.setWordWrap(True)
        make_label_selectable(self._answer_schema)
        layout.addWidget(self._answer_schema)
        layout.addWidget(QLabel("Answer JSON", page))
        self._answer_input = QLineEdit(page)
        self._answer_input.setObjectName("workflow.answer")
        self._answer_input.setPlaceholderText(
            "Enter an object matching the answer schema"
        )
        layout.addWidget(self._answer_input)
        self._answer_button = QPushButton("Answer", page)
        self._scope.connect(
            self._answer_button.clicked, lambda: self._command("Answer")
        )
        layout.addWidget(self._answer_button)
        self._answer_status = QLabel(page)
        self._answer_status.setObjectName("workflow.answer_status")
        self._answer_status.setWordWrap(True)
        make_label_selectable(self._answer_status)
        layout.addWidget(self._answer_status)
        layout.addStretch()
        page.hide()

    def _add_form_page(self, kind: FormKind, caption: str) -> None:
        page = QWidget(self._subtabs)
        column = QVBoxLayout(page)
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        body = QWidget(scroll)
        self._pages[kind] = QVBoxLayout(body)
        scroll.setWidget(body)
        column.addWidget(scroll)
        if kind == "tunables":
            button = QPushButton("Apply", page)
            self._scope.connect(button.clicked, lambda: self._command("Apply"))
            self._apply = button
            column.addWidget(button)
            self._discard = QPushButton("Discard", page)
            self._scope.connect(self._discard.clicked, lambda: self._command("Discard"))
            column.addWidget(self._discard)
        self._subtabs.addTab(page, caption)

    def _bind_form(self, kind: FormKind, *, editable: bool) -> None:
        state = self._control.form_state(self._tab_id, kind)
        env = self._control.form_env(self._tab_id, kind)
        editor = self._editors.get(kind)
        if editor is None or self._states.get(kind) is not state:
            if editor is not None:
                self._editor_scopes[kind].close()
                self._pages[kind].removeWidget(editor)
                editor.hide()
                editor.deleteLater()
            editor = FormEditor(state, env, self)
            lifetime = LifetimeScope()
            lifetime.add_cleanup(editor.detach)
            self._editor_scopes[kind] = lifetime
            self._pages[kind].addWidget(editor)
            self._editors[kind] = editor
            self._states[kind] = state
            self._envs[kind] = env
            self._editing.pop(kind, None)
            lifetime.connect(editor.errors_changed, self._refresh_start)
            if kind == "tunables":
                lifetime.add_cleanup(
                    state.subscribe(lifetime.callback(self._refresh_discard))
                )
                lifetime.connect(editor.errors_changed, self._refresh_discard)
        elif self._envs[kind] is not env:
            editor.refresh(env)
            self._envs[kind] = env
        if self._editing.get(kind) != editable:
            editor.set_editing_enabled(enabled=editable)
            self._editing[kind] = editable

    def _refresh_discard(self) -> None:
        state = self._states["tunables"]
        self._discard.setEnabled(
            self._editing.get("tunables", False)
            and (
                state.is_dirty
                or self._editors["tunables"].local_parse_errors() is not None
            )
        )

    def _refresh_start(self) -> None:
        errors = [editor.errors() for editor in self._editors.values()]
        count = sum(shown.count for shown in errors if shown is not None)
        self._cfg_notice.setText(config_notice(count))
        self._cfg_notice.setVisible(count > 0)
        leases = {lease.kind for lease in self._ctrl.get_hardware_gate_presence()}
        reason = blocked_reason(
            self._control.start_admission(self._tab_id),
            count,
            startup_active=OperationKind.STARTUP in leases,
            run_active=self._ctrl.has_active_run_lease(),
        )
        self._buttons["Start"].setEnabled(self._writable and not reason)
        self._buttons["Start"].setToolTip(reason)

    def set_writable(self, *, writable: bool) -> None:
        """Set local command availability; the next refresh applies it to controls."""
        self._writable = writable

    def refresh(self) -> None:
        """Read native status and current draft identity; never execute engine work."""
        if self._scope.closed:
            return
        snapshot = next(
            (s for s in self._control.tabs() if s.tab_id == self._tab_id), None
        )
        if snapshot is None:
            return
        self._project(snapshot)

    def _project(self, snapshot: WorkflowTabSnapshot) -> None:
        status = snapshot.status
        lifecycle = "pending" if snapshot.busy else "idle"
        if status is not None:
            lifecycle = status.lifecycle
        self._status.setText(lifecycle)
        self._live_paths.setText("" if status is None else "\n".join(status.live_paths))
        self._live_paths.setVisible(status is not None)
        writable = self._writable
        idle = writable and not snapshot.busy
        self._bind_form("plan", editable=idle)
        self._bind_form(
            "tunables",
            editable=writable and (idle or lifecycle in {"running", "waiting"}),
        )
        self._project_controls(snapshot, lifecycle, idle=idle)
        self._refresh_discard()
        self._project_feedback(snapshot)
        self._project_question(snapshot)

    def _project_feedback(self, snapshot: WorkflowTabSnapshot) -> None:
        # A failed author script reports through status; error covers the producer.
        failure, status = snapshot.error, snapshot.status
        if status is not None and status.lifecycle == "failed":
            failure = status.reason
        failed_run_id = snapshot.run_id if failure is not None else None
        if failed_run_id is not None and failed_run_id != self._terminal_error_run_id:
            # New terminal delivery supersedes local feedback; polls do not.
            self._command_error = None
            self._command_notice = None
        self._terminal_error_run_id = failed_run_id
        self._message.setText(
            self._command_error or failure or self._command_notice or ""
        )

    def _project_controls(
        self, snapshot: WorkflowTabSnapshot, lifecycle: str, *, idle: bool
    ) -> None:
        writable = self._writable
        accepted = snapshot.status is not None and snapshot.run_id is not None
        for caption in ("Refresh", "Defaults", "Start"):
            self._buttons[caption].setVisible(not snapshot.busy)
        self._buttons["Refresh"].setEnabled(idle)
        self._buttons["Defaults"].setEnabled(idle)
        self._refresh_start()
        self._buttons["Stop"].setVisible(snapshot.busy)
        self._buttons["Stop"].setEnabled(snapshot.busy)
        self._apply.setEnabled(
            writable and accepted and lifecycle in {"running", "waiting"}
        )

    def _project_question(self, snapshot: WorkflowTabSnapshot) -> None:
        question = snapshot.pending_question
        pending = question is not None
        exchange = snapshot.last_exchange
        ask_index = self._subtabs.indexOf(self._ask_page)
        if pending or exchange is not None:
            if ask_index < 0:
                self._subtabs.addTab(self._ask_page, "Ask")
        elif ask_index >= 0:
            self._subtabs.removeTab(ask_index)
            self._ask_page.hide()
        if question is not None and self._question_request_id != question["request_id"]:
            self._question_request_id = question["request_id"]
            self._answer_input.setText("{}")
            self._subtabs.setCurrentWidget(self._ask_page)
        if exchange is not None:
            self._show_exchange(exchange)
        self._ask_pending = pending
        enabled = self._writable and pending
        self._answer_input.setEnabled(enabled)
        self._answer_button.setEnabled(enabled)

    def _show_exchange(self, exchange: QuestionExchange) -> None:
        question = exchange.question
        self._question_label.setText(
            f"{question['question_type']}\n"
            + json.dumps(question["question"], ensure_ascii=False, indent=2)
        )
        self._answer_schema.setText(
            "Answer schema: "
            + json.dumps(question["answer_schema"], ensure_ascii=False)
        )
        if exchange.answer is not None:
            self._answer_input.setText(json.dumps(exchange.answer, ensure_ascii=False))
        self._answer_status.setText(
            {
                "waiting": "等待回答",
                "answered": "已回答",
                "cancelled": "提問已取消",
            }[exchange.state]
        )

    def select_form(self, form: FormKind) -> None:
        """Show the Plan or Tunables page."""
        self._subtabs.setCurrentIndex(("plan", "tunables").index(form))

    def focus_question(self) -> None:
        """Show the pending Ask after badge navigation, without submitting anything."""
        if self._ask_pending:
            self._subtabs.setCurrentWidget(self._ask_page)

    def _confirm_defaults(self) -> None:
        decide = self._scope.callback(self._defaults_decided)
        self._dialog_presenter.confirm_async(
            self,
            DEFAULTS_TITLE,
            DEFAULTS_MESSAGE,
            on_decision=lambda confirmed: decide(confirmed=confirmed),
        )

    def _defaults_decided(self, *, confirmed: bool) -> None:
        if confirmed and self._writable:
            self._command("Defaults")

    def _command(self, command: str) -> None:
        self._command_notice = None
        try:
            error = self._submit(command)
        except Exception as exc:
            logger.exception("Workflow UI command failed: %s", command)
            error = str(exc)
        title = _DIALOG_TITLES.get(command)
        self._command_error = error if title is None else None
        self.refresh()
        if title is not None and error is not None:
            self._dialog_presenter.critical(self, title, error)

    def _submit(self, command: str) -> str | None:
        snapshot = next(s for s in self._control.tabs() if s.tab_id == self._tab_id)
        run_id = snapshot.run_id
        if command == "Refresh":
            self._control.prepare_forms(self._tab_id)
        elif command == "Defaults":
            self._control.reset_forms(self._tab_id)
        elif command == "Start":
            result = self._control.start(
                self._tab_id,
                plan_errors=self._editors["plan"].local_parse_errors(),
                tunables_errors=self._editors["tunables"].local_parse_errors(),
            )
            return (
                "; ".join(result.messages.values())
                if isinstance(result, FormErrors)
                else None
            )
        elif command == "Discard":
            self._control.discard_tunables(self._tab_id)
            self._editors["tunables"].discard_local_text()
        elif run_id is None:
            raise RuntimeError("Workflow has not started")
        elif command == "Stop":
            if self._ctrl.control_identity.status().holder != "gui":
                self._ctrl.control_identity.reclaim_local()
            self._control.stop(run_id)
        elif command == "Answer":
            answer = TypeAdapter(JsonValue).validate_json(self._answer_input.text())
            if self._question_request_id is None:
                raise RuntimeError("No rendered question to answer")
            self._control.answer(run_id, answer, request_id=self._question_request_id)
        elif command == "Apply":
            return self._apply_tunables(run_id)
        else:
            raise ValueError(f"Unknown workflow command: {command}")
        return None

    def _apply_tunables(self, run_id: str) -> str | None:
        result = self._control.apply_tunables(
            run_id,
            actor=Actor("user", "gui"),
            local_errors=self._editors["tunables"].local_parse_errors(),
        )
        if isinstance(result, FormErrors):
            return "; ".join(result.messages.values())
        self._command_notice = f"Applied revision {result.revision}"
        return None

    def _dispose_editors(self) -> None:
        for lifetime in self._editor_scopes.values():
            lifetime.close()

    def dispose(self) -> None:
        """Detach owner/editor subscriptions and redraw timers before Qt deletion.

        The caller must first close the facet tab or drain its producer. This
        does not stop work, close hardware or drain the shared session.
        Failure propagates and retains pending cleanup for a later dispose call;
        the caller must keep Qt children alive until disposal succeeds.
        """
        self._scope.close()
