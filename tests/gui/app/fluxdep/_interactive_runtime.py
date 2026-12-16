"""Owner-loop tests decide when an interactive job delivers its result."""

from collections.abc import Callable
from dataclasses import dataclass

from zcu_tools.gui.session.ports import BackgroundError


@dataclass(frozen=True)
class InteractiveJob:
    work: Callable[[], object]
    on_done: Callable[[object], None]
    on_error: Callable[[BackgroundError], None]

    def complete(self) -> None:
        self.on_done(self.work())


class InteractiveQueue:
    def __init__(self) -> None:
        self.jobs: list[InteractiveJob] = []

    def submit(
        self,
        work: Callable[[], object],
        on_done: Callable[[object], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        self.jobs.append(InteractiveJob(work, on_done, on_error))
