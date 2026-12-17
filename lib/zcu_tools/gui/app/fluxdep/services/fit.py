"""Search a precomputed fluxonium database using selected points per spectrum.

Record the refined (EJ, EC, EL) and diagnostics on State.

Qt-free and synchronous. ``FluxDepSearchOwner`` runs the computation in a worker
and publishes the result on the State owner. The worker can inject a
Qt-signalling ``BaseProgressBar`` factory via ``use_pbar_factory``. Without
one, ``search_database`` uses its tqdm default.

The search kernel and its numeric result are shared with the Notebook wrapper.
The GUI owns diagnostic rendering after recording the result.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.models import TransitionDict, transitions_with_freqs
from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    ParamBounds,
    SearchExecution,
    SpectrumPoints,
    search_database,
    spectrum_points,
)
from zcu_tools.analysis.fluxdep.search_models import (
    transition_requires_levels,
    validate_transition_levels,
)
from zcu_tools.gui.app.fluxdep.state import (
    FluxDepState,
    PipelineStage,
    SearchRenderFrame,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.progress_bar import BaseProgressBar, use_pbar_factory

from ..database import read_fluxdep_database_info
from .store import SelectionService

logger = logging.getLogger(__name__)

PbarFactory = Callable[..., BaseProgressBar]


@dataclass(frozen=True)
class SearchInput:
    """Detached numeric input, captured on the State owner before worker use.

    search_db is the HDF5 database filename. points contains the detached selected
    coordinates and scan information for each contributing spectrum. transitions is a deep copy with
    optional r_f/sample_f GHz values injected. bounds holds EJ/EC/EL GHz limits.
    render_frame owns the same capture's copied source backgrounds/calibration
    for the Show overlay, retained with the recorded result until cleared.
    session_revision identifies the work present when the original was captured.
    The arrays and transition lists belong to this snapshot, never live State.
    """

    search_db: str
    points: tuple[SpectrumPoints, ...]
    transitions: TransitionDict
    bounds: ParamBounds
    # Owner-captured dependency graph/counters, including zero-point sources.
    stages: tuple[PipelineStage, ...]
    render_frame: SearchRenderFrame
    session_revision: int = 0


class FitService:
    """Database-search fit over the selected cross-spectrum point cloud."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state
        self._selection = SelectionService(state)

    # --- inputs ----------------------------------------------------------

    def set_params(
        self,
        search_db: str,
        bounds: ParamBounds,
        transitions: TransitionDict,
        r_f: float | None,
        sample_f: float | None,
    ) -> None:
        """Validate transition choices, then replace inputs and clear results.

        Unknown categories raise InvalidInputError before I/O. Nonempty pairs
        and dynamic categories (even empty) read DB metadata to validate levels;
        basic empty categories do not require a file. I/O errors propagate.
        Missing transition frequencies remain search-time validation.
        """
        try:
            needs_levels = transition_requires_levels(transitions)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc
        if needs_levels:
            levels = read_fluxdep_database_info(search_db).levels
            try:
                validate_transition_levels(transitions, levels)
            except ValueError as exc:
                raise InvalidInputError(str(exc)) from exc
        self._state.set_fit_params(search_db, bounds, transitions, r_f, sample_f)

    # --- derived ---------------------------------------------------------

    def selected_pointcloud(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The selected joint (flux, freq) cloud for plotting without attribution.

        Use the current region masks in spectrum order. Points use the current
        per-spectrum alignment. Raise
        FailedPreconditionError (spectrum_not_aligned) if points lack alignment.
        """
        kept = self._selection.kept_points()
        fluxs, freqs = self._selection.derive_pointcloud()
        if not kept:
            return fluxs, freqs
        mask = np.concatenate(tuple(kept.values()))
        return fluxs[mask], freqs[mask]

    # --- search ----------------------------------------------------------

    def capture_search(self) -> SearchInput:
        """Capture detached inputs on the State owner.

        Rejects foreign threads, missing database path and empty selected cloud.
        Kernel validation of bounds, transitions and database contents happens
        during compute_search.
        FailedPreconditionError reasons are no_search_db, spectrum_not_aligned
        or no_selected_points.
        Foreign threads raise RuntimeError.
        """
        self._state.assert_owner_thread()
        fit = self._state.fit
        if not fit.search_db:
            raise FailedPreconditionError(
                "no database path set (call set_params first)",
                reason_code="no_search_db",
            )
        kept = self._selection.kept_points()
        if not any(mask.any() for mask in kept.values()):
            raise FailedPreconditionError(
                "no selected points to fit (select points first)",
                reason_code="no_selected_points",
            )
        render_frame = self._state.capture_render_frame()
        points = spectrum_points(
            {name: render_frame.spectrums[name].spectrum for name in kept},
            np.concatenate(tuple(kept.values())),
        )
        return SearchInput(
            search_db=fit.search_db,
            points=points,
            transitions=deepcopy(
                transitions_with_freqs(fit.transitions, fit.r_f, fit.sample_f)
            ),
            bounds=ParamBounds(EJ=fit.EJb, EC=fit.ECb, EL=fit.ELb),
            stages=self._state.pipeline_snapshot(),
            render_frame=render_frame,
            session_revision=self._state.session_revision,
        )

    def compute_search(
        self,
        inputs: SearchInput,
        *,
        pbar_factory: PbarFactory | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> DatabaseSearchResult:
        """Compute from explicit detached inputs without reading or writing State.

        inputs comes from capture_search on the owner. Safe on a worker thread;
        result carries numeric diagnostics, never a Figure. pbar_factory installs
        worker progress (None uses tqdm). cancel_requested is a quick thread-safe
        predicate; True at a kernel checkpoint raises SearchCancelled without a
        result. None disables cancellation. Other kernel failures propagate.
        In-flight HDF5/Numba work may delay the next cancellation checkpoint.
        """

        def _run() -> DatabaseSearchResult:
            return search_database(
                inputs.points,
                inputs.search_db,
                inputs.transitions,
                inputs.bounds,
                execution=SearchExecution(
                    n_jobs=min(4, os.process_cpu_count() or 1),
                    cancel_requested=cancel_requested,
                ),
            )

        if pbar_factory is not None:
            with use_pbar_factory(pbar_factory):
                result = _run()
        else:
            result = _run()

        logger.debug("compute_search: params=%s", result.params)
        return result

    def record_result(self, result: DatabaseSearchResult, inputs: SearchInput) -> None:
        """Publish a computed result with its same captured SearchInput, on owner.

        Separated from ``compute_search`` so the heavy search can run on a worker
        thread while this single State write happens on the Qt main thread, per
        the main-thread State invariant. ``search_database`` raises if no
        candidate is feasible, so a ``DatabaseSearchResult`` here always carries a real
        result. inputs is the exact detached capture used to compute result;
        the result carries the original normalized-flux/GHz coordinates and the
        capture carries graph versions. A mismatched point count raises ValueError;
        direct late publication remains marked stale, not refreshed. The search
        operation owner guards delivery before invoking this method.
        """
        self._state.set_search_result(
            result,
            sum(group.fluxs.size for group in inputs.points),
            inputs.stages,
            inputs.render_frame,
        )
        logger.debug("record_result: params=%s", result.params)
