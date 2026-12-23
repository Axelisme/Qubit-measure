"""Keyword-aware callbacks retain each definition's cfg/options/result pairing."""

from typing import Protocol

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots

from .types import AnalyzeRequest, PostAnalyzeRequest


class RunHook[I: ConfigBase, C: ConfigBase, R](Protocol):
    """Adapt admitted input and return the actual experiment cfg and result."""

    def __call__(self, inp: I, /, *, context: RunContext) -> RunRecord[C, R]:
        """Convert input to experiment cfg and acquire with keyword-only context.

        Return a RunRecord containing the actual cfg passed to the experiment,
        or cfg=None when unavailable. context supplies acquisition resources and
        cancellation/progress. Failures propagate to the operation host, which
        attaches acquisition evidence and owns partial results and settlement.
        """
        ...


class AnalyzeHook[C: ConfigBase, R, O, A](Protocol):
    """Analyze one retained source with the edited generated options."""

    def __call__(
        self, req: AnalyzeRequest[RunRecord[C, R], O], /, *, plots: Plots
    ) -> A:
        """Compute from req's retained source, edited options and fixed parameters.

        plots is the operation's figure host. Return a dataclass instance,
        pydantic model or Mapping, or None for figures-only output. Failures
        propagate; the host adopts successful output and preserves previous
        output on failure.
        """
        ...


class PostAnalyzeHook[
    C: ConfigBase,
    R,
    A,
    O,
    P,
](Protocol):
    """Analyze the committed primary result and its retained raw source."""

    def __call__(
        self, req: PostAnalyzeRequest[RunRecord[C, R], A, O], /, *, plots: Plots
    ) -> P:
        """Compute from req's retained source, primary and edited post options.

        req also carries fixed parameters; plots belongs to this operation.
        Return a dataclass instance, pydantic model or Mapping, or None for
        figures-only output. Callback failures propagate; adoption and
        previous-output retention are host-owned.
        """
        ...
