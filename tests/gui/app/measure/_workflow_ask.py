"""Synthetic workflows and the offline session they start from."""

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from zcu_tools.core.script_protocol import Answer, Question
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.experiment.workflows.declaration import WorkflowScript
from zcu_tools.gui.app.measure.services.workflow_attachment import WorkflowAttachment
from zcu_tools.gui.form import FormEnv, FormModel
from zcu_tools.gui.session.services.build import SessionServices
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import load_soccfg


class Values(FormModel):
    value: int = 1


class Native(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: int


class Decision(Answer):
    value: int


class Choose(Question[Decision]):
    # Deliberately collide with envelope metadata: authored fields stay nested.
    question_type: str = "authored evidence"
    point: int = 1


type Registration = WorkflowAttachment[Native, Native, None, Values, Values, None]


def registration(
    script: WorkflowScript[Native, Native, None, None],
    *,
    plan_model: type[Values] = Values,
    knobs_model: type[Values] = Values,
    on_start: Callable[[FormEnv, RunSnapshot], None] = lambda env, snapshot: None,
) -> Registration:
    """Register script with forms that lower to their value field.

    on_start receives the sources and snapshot each Start hands to the plan.
    """

    def plan_to_cfg(form: Values, env: FormEnv, snapshot: RunSnapshot) -> Native:
        on_start(env, snapshot)
        return Native(value=form.value)

    return WorkflowAttachment(
        script=script,
        plan_model=plan_model,
        knobs_model=knobs_model,
        plan_to_cfg=plan_to_cfg,
        knobs_to_cfg=lambda form: Native(value=form.value),
        seed=lambda plan, form: None,
    )


def asking(on_finish: Callable[[], None] = lambda: None) -> Registration:
    """Ask as many questions as the plan's value, then commit the last answer.

    on_finish runs on the author's worker however the script ends.
    """

    @workflow("asking", "Synthetic retained-worker Ask")
    async def script(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
        try:
            answer = None
            for point in range(1, plan.value + 1):
                answer = await env.ask(Choose(point=point))
            if answer is not None:
                env.commit(Native(value=answer.value))
        finally:
            on_finish()

    return registration(script)


def prepare_session(services: SessionServices, root: Path) -> None:
    """Open entry "synthetic" at point "source" and connect a synthetic board."""
    entry = ResultEntry.create(
        "synthetic", result_root=root / "result", database_root=root / "database"
    )
    entry.new_point("source", description="synthetic")
    open_entry(services, root)
    connect_board(services)


def open_entry(services: SessionServices, root: Path) -> None:
    """Install the entry prepare_session created, at its point "source"."""
    entry = ResultEntry.open(
        "synthetic", result_root=root / "result", database_root=root / "database"
    )
    services.context.install_entry(entry)
    services.context.use_point("source")


def connect_board(services: SessionServices) -> None:
    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    services.soc_connection.install_soc(board.soc, board.soccfg)
