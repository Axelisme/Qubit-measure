"""Stateless experiment declarations shared by GUI and Notebook callers."""

from typing import Any, ClassVar, Generic, TypeVar

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.plotting.plots import Plots

from .context import RunContext
from .records import RunRecord
from .run_spec import RunSpec

T_Result = TypeVar("T_Result")
T_Config = TypeVar("T_Config", bound=ConfigBase)


class Experiment(Generic[T_Result, T_Config]):
    """Declare acquisition and optional analysis without retaining run state.

    Subclasses implement run and whichever analysis stages they support.
    Unimplemented operations raise NotImplementedError. RUN_SPEC declares
    the experiment identity and Native major 4 storage contract.
    Hosts own records, plots, hardware lifetimes and file paths.
    """

    #: Named-array persistence declaration, or None without persistence.
    RUN_SPEC: ClassVar[RunSpec[Any, Any] | None] = None

    def run(self, cfg: T_Config, /, *, context: RunContext) -> T_Result:
        """Acquire a Result from positional cfg using this operation's context.

        The caller owns context hardware and plots. Subclasses define their
        device requirements, cancellation and partial-result behavior.
        """
        raise NotImplementedError("Experiment must implement run")

    def analyze(
        self, source: RunRecord[T_Config, T_Result], options: Any, *, plots: Plots
    ) -> Any:
        """Analyze an explicit record with experiment-specific options and plots.

        Subclasses define options and output types, including whether cfg=None
        is accepted. The base provides no analysis or retained result.
        """
        raise NotImplementedError("Experiment does not implement analyze")

    def post_analyze(
        self,
        source: RunRecord[T_Config, T_Result],
        primary: Any,
        options: Any,
        *,
        plots: Plots,
    ) -> Any:
        """Derive a second analysis from this record and its primary analysis.

        Subclasses define primary/options/output types and publish to plots.
        The base provides no post-analysis or retained result.
        """
        raise NotImplementedError("Experiment does not implement post_analyze")


def persistence_spec(
    core: type[Experiment[T_Result, T_Config]],
) -> RunSpec[T_Result, T_Config] | None:
    """Return the core's typed declaration, or None if saving is unsupported."""
    return core.RUN_SPEC
