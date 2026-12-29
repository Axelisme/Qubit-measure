"""Public workflow commands over headless per-tab owners, shared by GUI and MCP."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from zcu_tools.core.script_protocol import Answer
from zcu_tools.experiment.stop_signal import CancelResult
from zcu_tools.experiment.workflows import (
    Actor,
    CommittedRecord,
    RunMismatch,
    RunStatus,
    TunablesSnapshot,
    WorkflowPlots,
)
from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormInput,
    FormModel,
    FormPath,
    FormState,
)
from zcu_tools.gui.form_adapter import DraftOp, apply_ops, view
from zcu_tools.gui.session.services.build import SessionServices
from zcu_tools.gui.session.state import SessionState
from zcu_tools.plotting.plots import PlotHost

from .guard import AdmissionDecision
from .tab_input import StartupWorkflow, TabInput, WorkflowDrafts
from .workflow_attachment import Attachment
from .workflow_run import PendingQuestion, QuestionExchange
from .workflow_tab import FormKind, WorkflowTab, WorkflowTabPort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkflowTabSnapshot:
    """tab_id is stable per open; name may repeat; run_id/token are absent before Start.

    status is native acceptance, not submission. busy includes pending owner
    delivery and Ask lease ownership. error is the last producer failure text,
    or None when no failure was delivered. pending_question is the detached
    answerable Ask envelope, or None outside a delivered unanswered Ask.
    last_exchange retains the latest per-run question and accepted answer facts.
    """

    tab_id: str
    name: str
    run_id: str | None
    operation_id: int | None
    status: RunStatus | None
    busy: bool
    error: str | None
    pending_question: PendingQuestion | None = None
    last_exchange: QuestionExchange | None = None


@dataclass(frozen=True)
class WorkflowDraftEdit:
    """Whether authored input changed, and all current logical Form errors."""

    changed: bool
    errors: FormErrors | None


def _restore(tab: WorkflowTabPort, drafts: WorkflowDrafts) -> tuple[FormPath, ...]:
    """Overlay drafts on a new tab; return what its forms no longer accept."""
    dropped: list[FormPath] = []
    saved: tuple[tuple[FormKind, TabInput], ...] = (
        ("plan", drafts.plan),
        ("tunables", drafts.tunables),
    )
    for form, text in saved:
        state = tab.form_state(form)
        authored = FormInput.from_json(state.input.model, text.form_json)
        paths = state.restore_input(authored, tab.form_env(form))
        dropped.extend((form, *path) for path in paths)
    return tuple(dropped)


class WorkflowControlFacet:
    """Own the tab registry and route commands to headless workflow owners.

    Use on the session owner thread. configure supplies caller registrations;
    open creates independent drafts, never widgets. Run commands target native
    run_id; tab/form commands target tab_id. Unknown names/tabs raise KeyError,
    stale runs raise RunMismatch. Subscribers observe registry/delivery changes
    on-owner and must unsubscribe before destroying children. This facet never
    closes hardware or drains the caller's session. Ask continuations use the
    retained worker/operation; this owner never executes author code inline.
    """

    def __init__(
        self,
        state: SessionState,
        services: SessionServices,
    ) -> None:
        """Borrow one existing session/state pair."""
        self._state = state
        self._services = services
        self._factories: dict[str, Callable[[str], WorkflowTabPort]] = {}
        self._tabs: dict[str, WorkflowTabPort] = {}
        self._dropped: dict[str, tuple[FormPath, ...]] = {}
        self._next_id = 0
        self._listeners: list[Callable[[], None]] = []

    def configure[C](self, registrations: Sequence[Attachment[C]]) -> None:
        """Replace idle catalog; reject open tabs, empty/duplicate declarations.

        Native generic pairing is captured in factories, not erased by casts.
        No widgets, files or hardware are created. Existing tabs must first close.
        """
        if self._tabs:
            raise RuntimeError("Close workflow tabs before replacing registrations")
        if not registrations:
            raise ValueError("Workflow registrations must be nonempty")
        factories: dict[str, Callable[[str], WorkflowTabPort]] = {}
        for registration in registrations:
            if registration.name in factories:
                raise ValueError(f"Duplicate workflow name: {registration.name}")
            factories[registration.name] = self._factory(registration)
        self._factories = factories
        self._notify()

    def _factory[C](
        self, attachment: Attachment[C]
    ) -> Callable[[str], WorkflowTabPort]:
        return lambda tab_id: WorkflowTab(
            attachment, self._state, self._services, self._notify, tab_id=tab_id
        )

    def names(self) -> tuple[str, ...]:
        """Return registration names in caller order; empty until configure."""
        return tuple(self._factories)

    def open(self, name: str, *, drafts: WorkflowDrafts | None = None) -> str:
        """Create independent captured drafts for name and return a stable tab_id.

        drafts overlays saved input on the fresh defaults. Paths the current
        forms no longer accept are logged and kept in dropped_input_paths.
        Malformed drafts raise ValueError and open nothing.
        """
        tab_id = f"workflow-{self._next_id + 1}"
        tab = self._factories[name](tab_id)
        dropped = () if drafts is None else _restore(tab, drafts)
        if dropped:
            logger.warning(
                "Workflow %s discarded incompatible input paths: %s", name, dropped
            )
        self._dropped[tab_id] = dropped
        self._next_id += 1
        self._tabs[tab_id] = tab
        self._notify()
        return tab_id

    def read_inputs(self) -> tuple[StartupWorkflow, ...]:
        """Copy every open tab's name and drafts in opening order, without I/O."""
        return tuple(
            StartupWorkflow(
                tab.name,
                WorkflowDrafts(
                    plan=TabInput(tab.form_state("plan").input.to_json()),
                    tunables=TabInput(tab.form_state("tunables").input.to_json()),
                ),
            )
            for tab in self._tabs.values()
        )

    def dropped_input_paths(self, tab_id: str) -> tuple[FormPath, ...]:
        """Return the saved paths open discarded, each led by "plan" or "tunables"."""
        return self._dropped[tab_id]

    def has_tab(self, tab_id: str) -> bool:
        """Check whether tab_id names an open workflow without reading run state."""
        return tab_id in self._tabs

    def close(self, tab_id: str) -> bool:
        """Release an idle tab; return False without mutation while busy.

        The pane must retain itself on False. After True it can dispose its own
        callbacks/timers/editors before deleting children. No session drain,
        cancel, disconnect or Qt deletion occurs. Release errors retain the tab.
        """
        tab = self._tabs[tab_id]
        if tab.busy:
            return False
        tab.release()
        del self._tabs[tab_id], self._dropped[tab_id]
        self._notify()
        return True

    def tabs(self) -> tuple[WorkflowTabSnapshot, ...]:
        """Project opened tabs in insertion order without rendering or hardware I/O."""
        return tuple(
            WorkflowTabSnapshot(
                key,
                tab.name,
                tab.run.run_id,
                tab.run.operation_id,
                tab.run.status(),
                tab.busy,
                tab.error,
                None
                if tab.run.run_id is None
                else tab.run.pending_question(tab.run.run_id),
                tab.run.last_exchange,
            )
            for key, tab in self._tabs.items()
        )

    def subscribe(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Observe committed tab/control changes; return an idempotent unsubscribe."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            try:
                listener()
            except Exception:
                logger.exception("Workflow observer failed")

    def _run_tab(self, run_id: str) -> WorkflowTabPort:
        for tab in self._tabs.values():
            if tab.run.run_id == run_id:
                return tab
        raise RunMismatch(run_id, None)

    def start_admission(self, tab_id: str) -> AdmissionDecision:
        """Read whether tab_id could start now, without evaluating its drafts.

        Reason codes, in first-failure order: no_active_context (no open entry),
        no_context (tab opened before an entry and not refreshed since), no_soc,
        tab_busy. message is the shared tooltip and error text. Draft errors come
        from start instead, and the hardware gate still owns competing work.
        Unknown tabs raise KeyError.
        """
        return self._tabs[tab_id].start_admission()

    def start(
        self,
        tab_id: str,
        *,
        plan_errors: FormErrors | None = None,
        tunables_errors: FormErrors | None = None,
        before_submit: Callable[[], None] | None = None,
    ) -> int | FormErrors:
        """Run both current drafts; return pending token or directed form errors.

        Use the sources the tab already holds, like an experiment Run; prepare_forms
        and reset_forms replace them. Each accepted Start gets a new run ID, which
        tabs() reports as soon as the token returns. plan_errors and tunables_errors
        are renderer-local errors that block submission. A busy tab raises
        InvalidRunState; any other start_admission denial raises GuardError with
        the same reason and message. Form errors come before no_soc, as in Run.
        before_submit runs once these checks pass, before the hardware gate; if
        it raises, nothing starts.
        The session hardware gate arbitrates experiments and every workflow tab.
        Native/source/admission failures propagate without accepting draft bases.
        """
        return self._tabs[tab_id].start(
            plan_errors=plan_errors,
            tunables_errors=tunables_errors,
            before_submit=before_submit,
        )

    def status(self, run_id: str) -> RunStatus | None:
        """Read native state; None means this target is still pending acceptance."""
        return self._run_tab(run_id).run.status()

    def cancel(
        self, run_id: str, scope: str = "workflow", *, expected: int | None = None
    ) -> CancelResult:
        """Match one scope in the explicit native run, acknowledging without drain."""
        result = self._run_tab(run_id).run.cancel(run_id, scope, expected=expected)
        self._notify()
        return result

    def stop(self, run_id: str) -> RunStatus | None:
        """Request Stop; pending work releases ownership only on owner delivery.

        Control I/O failure ends as failed teardown, not cancellation. The original
        error propagates; worker drain runs author cleanup before terminal delivery.
        """
        result = self._run_tab(run_id).run.stop(run_id)
        self._notify()
        return result

    def form_state(self, tab_id: str, form: FormKind) -> FormState[FormModel]:
        """Borrow the unique draft for FormEditor; never retain it past tab close."""
        return self._tabs[tab_id].form_state(form)

    def form_env(self, tab_id: str, form: FormKind) -> FormEnv:
        """Read that draft's fixed source capture, not a fresh session snapshot."""
        return self._tabs[tab_id].form_env(form)

    def prepare_forms(self, tab_id: str) -> None:
        """Read devices and refresh sources for an open, idle tab without dropping input.

        Unknown tab IDs raise KeyError; a busy tab raises InvalidRunState.
        OperationConflictError (device_busy) reports occupied hardware, and
        FailedPreconditionError (device_read_failed) reports a failed read.
        Source capture propagates context errors such as ContextSourceUnavailableError,
        or ValueError for missing or unsupported cached device info. No active
        context is required. Failures leave both drafts and their sources unchanged.
        """
        self._tabs[tab_id].prepare_forms()

    def reset_forms(self, tab_id: str) -> None:
        """Read devices and reset both drafts for an open, idle tab to fresh defaults.

        Like prepare_forms, this raises KeyError for an unknown tab, InvalidRunState
        for a busy tab, OperationConflictError for occupied hardware, or
        FailedPreconditionError for a failed read. Source capture errors (such as
        ContextSourceUnavailableError or ValueError) and default-building errors
        propagate. Failures leave both drafts and their sources unchanged. A
        successful reset replaces both drafts without changing past runs.
        """
        self._tabs[tab_id].reset_forms()

    def edit_draft(
        self, tab_id: str, form: FormKind, ops: Sequence[DraftOp]
    ) -> WorkflowDraftEdit:
        """Install ordered logical ops and return change plus full logical Form errors.

        tab_id names an open owner and form selects its plan or tunables draft.
        Unknown tabs raise KeyError; a busy plan raises RuntimeError before edits.
        The first structural/option/path refusal raises LogicalEditError and keeps
        the ops before it. Ordinary invalid values
        remain editable. No source recapture, lowering or native submission occurs.
        """
        tab = self._tabs[tab_id]
        if tab.busy and form == "plan":
            raise RuntimeError("Workflow plan is locked during a run")
        state, env = tab.form_state(form), tab.form_env(form)
        changed = apply_ops(state, ops, env, on_change=self._notify)
        return WorkflowDraftEdit(changed, view(state.input, state.preview(env)).errors)

    def discard_tunables(self, tab_id: str) -> None:
        """Restore a tab's latest accepted tunables without native publication.

        Before Start, restore the captured form base. Unknown tabs raise KeyError.
        The driving renderer must separately discard its local invalid text.
        """
        self._tabs[tab_id].discard_tunables()
        self._notify()

    def tunables(self, run_id: str) -> TunablesSnapshot:
        """Read detached native values and revision after acceptance."""
        return self._run_tab(run_id).tunables(run_id)

    def apply_tunables(
        self,
        run_id: str,
        batch: Sequence[DraftOp] | None = None,
        *,
        actor: Actor,
        local_errors: FormErrors | None = None,
    ) -> TunablesSnapshot | FormErrors:
        """Submit the run's shared draft after applying any ordered logical batch.

        None uses the parsed GUI draft and optional renderer-local errors. An
        empty batch submits the current draft. Returns native revision/values or
        Form errors; stale run and pending acceptance raise. A refused op raises
        LogicalEditError, keeps the ops before it in the draft and submits nothing.
        """
        try:
            return self._run_tab(run_id).run.apply_tunables(
                run_id,
                batch,
                actor=actor,
                local_errors=local_errors,
            )
        finally:
            # A refused batch may still have changed the draft.
            self._notify()

    def records(self, run_id: str, *, since: int = 0) -> tuple[CommittedRecord, ...]:
        """Read committed summaries strictly after since; never scan saved files."""
        return self._run_tab(run_id).records(run_id, since)

    def set_plot_host(self, tab_id: str, host: PlotHost) -> None:
        """Attach a driving PlotHost while idle; caller retains it through delivery."""
        self._tabs[tab_id].set_plot_host(host)

    def plots(self, tab_id: str) -> WorkflowPlots | None:
        """Read retained native presentation for a driving widget; None before Start."""
        return self._tabs[tab_id].plots

    def figures(self, run_id: str) -> tuple[str, ...]:
        """Read retained names for an accepted run; no rendering or hardware I/O."""
        tab = self._run_tab(run_id)
        tab.tunables(run_id)
        return () if tab.plots is None else tuple(tab.plots.figures())

    def figure_png(self, run_id: str, name: str) -> bytes:
        """Render a named retained figure on owner; unknown name raises KeyError."""
        tab = self._run_tab(run_id)
        tab.tunables(run_id)
        if tab.plots is None:
            raise RuntimeError("Run plots have been released")
        return render_figure_reading_png(tab.plots.figures()[name])

    def pending_question(self, run_id: str) -> PendingQuestion | None:
        """Read a detached question/type/schema envelope, or None outside Ask.

        The original worker remains pending while the question is answerable.
        Reads do not consume it, execute author code or change selection. Stale
        run targets raise RunMismatch.
        """
        return self._run_tab(run_id).run.pending_question(run_id)

    def answer(
        self, run_id: str, answer: Answer | JsonValue, *, request_id: str
    ) -> int:
        """Deliver the rendered question ID under the original token and exclusion lease.

        Engine matches request_id before parsing JSON fields. Stale or absent
        questions raise QuestionMismatch with the current pending ID. Invalid
        fields/model types raise ValidationError/TypeError without consumption.
        Stale run targets raise RunMismatch. Return the same pending token as
        Start, not terminal completion. Author code stays on its original worker;
        no new Execute or Runner continuation follows.
        """
        result = self._run_tab(run_id).run.answer(run_id, answer, request_id=request_id)
        self._notify()
        return result
