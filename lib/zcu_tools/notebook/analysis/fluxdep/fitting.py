"""Notebook flux-dependent search entry and spectrum refinement."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from typing import Literal, overload

from IPython.display import Image, display
from matplotlib.figure import Figure

from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import (
    ParamBounds,
    SearchExecution,
    SpectrumPoints,
    refine_params,
    search_database,
)
from zcu_tools.plotting.fluxdep import make_search_diagnostic_figure


@overload
def search_in_database(
    points: Sequence[SpectrumPoints],
    datapath: str,
    transitions: TransitionDict,
    EJb: tuple[float, float],
    ECb: tuple[float, float],
    ELb: tuple[float, float],
    *,
    n_jobs: int = 1,
    plot: Literal[True] = True,
) -> tuple[tuple[float, float, float], Figure]: ...


@overload
def search_in_database(
    points: Sequence[SpectrumPoints],
    datapath: str,
    transitions: TransitionDict,
    EJb: tuple[float, float],
    ECb: tuple[float, float],
    ELb: tuple[float, float],
    *,
    n_jobs: int = 1,
    plot: Literal[False],
) -> tuple[tuple[float, float, float], None]: ...


# tolerated: The notebook wrapper accepts the three independent parameter bounds separately.
def search_in_database(  # noqa: PLR0913
    points: Sequence[SpectrumPoints],
    datapath: str,
    transitions: TransitionDict,
    EJb: tuple[float, float],
    ECb: tuple[float, float],
    ELb: tuple[float, float],
    *,
    n_jobs: int = 1,
    plot: bool = True,
) -> tuple[tuple[float, float, float], Figure | None]:
    """Find refined EJ/EC/EL in GHz and optionally display the diagnostic figure.

    Group selected points by source spectrum. datapath is the HDF5 database,
    transitions selects candidate lines, and EJb/ECb/ELb are GHz intervals.
    n_jobs is the most Numba threads to use, limited to the configured count
    (nonpositive selects all of them).
    With plot=False return None instead of the figure and do not display it.
    Empty data, no feasible fit, and interruptions propagate from search_database.
    """
    result = search_database(
        points,
        datapath,
        transitions,
        ParamBounds(EJ=EJb, EC=ECb, EL=ELb),
        execution=SearchExecution(n_jobs=n_jobs),
    )
    fig: Figure | None = None
    if plot:
        fig = make_search_diagnostic_figure(result)
        image = BytesIO()
        fig.savefig(image, format="png")
        display(Image(data=image.getvalue()))
    return result.params, fig


def fit_spectrum(
    points: Sequence[SpectrumPoints],
    init_params: tuple[float, float, float],
    transitions: TransitionDict,
    param_b: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> tuple[float, float, float]:
    """Refine a nearby (EJ, EC, EL) initial guess in GHz.

    Supply selected points grouped by spectrum, allowed transitions with their
    GHz offsets, and (lower, upper) GHz bounds for each parameter in that order.
    Return the refined parameters in GHz, unchanged if fewer than ten points
    are explained at the start. Invalid inputs and interruptions propagate.
    """
    return refine_params(points, init_params, transitions, ParamBounds(*param_b)).params
