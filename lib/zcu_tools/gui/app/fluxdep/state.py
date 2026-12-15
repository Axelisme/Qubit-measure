"""Passive state container for fluxdep-gui — shared by Controller and services.

Holds the analysis pipeline's state: the loaded-and-annotated spectrum
collection, the active spectrum and the cross-spectrum selection.
``VersionTable`` tracks which inputs changed after a search captured its data.
Workers compute from detached inputs; only the State owner writes results.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    validate_min_distance,
    validate_region_mask,
)
from zcu_tools.analysis.fluxdep.line_state import require_distinct_lines
from zcu_tools.analysis.fluxdep.models import (
    DeviceSnapshotValue,
    NativePoints,
    SpectrumResult,
    TransitionDict,
)
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult, ParamBounds
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickState
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.gui.app.analysis_project import spectrum_display_name
from zcu_tools.gui.app.analysis_project.entry import AnalysisTarget
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.owner import OwnerThreadGuard

# Re-export the shared counter type. Fluxdep owns the keys documented below.
from zcu_tools.gui.version_table import (
    VersionTable as VersionTable,  # (re-export)
)
from zcu_tools.simulate import value2flux

logger = logging.getLogger(__name__)

SpecType = Literal["OneTone", "TwoTone"]

# Spectrum leaf keys use retire on removal so reusable names do not repeat
# versions. Collection/global keys live for this State's lifetime.
SPECTRUM_SET_VERSION_KEY = "spectrums:__set__"
SELECTION_VERSION_KEY = "selection"
PROJECT_VERSION_KEY = "project"
FIT_VERSION_KEY = "fit"


def default_transitions() -> TransitionDict:
    """Return fresh Direct transitions that need neither ``r_f`` nor ``sample_f``."""
    return TransitionDict({"transitions": [(0, 1), (0, 2), (1, 2), (1, 3)]})


# Transition categories that require r_f / sample_f to be present (the model
# raises if a category here is used without the corresponding frequency key).
_R_F_CATEGORIES = ("blue side", "red side", "mirror blue", "mirror red")


def transitions_need_r_f(transitions: TransitionDict) -> bool:
    """Whether any present category needs ``r_f`` (blue/red side, mirror blue/red)."""
    return any(transitions.get(name) for name in _R_F_CATEGORIES)


def transitions_need_sample_f(transitions: TransitionDict) -> bool:
    """Whether any present category needs ``sample_f`` (anything with 'mirror')."""
    return any("mirror" in name and transitions.get(name) for name in transitions)


def spectrum_version_key(name: str) -> str:
    """Per-spectrum version key (``spectrum:<name>``)."""
    return f"spectrum:{name}"


@dataclass(frozen=True)
class AlignmentPublication:
    """Alignment values and provenance published with the mapped spectrum axis.

    flux_half and flux_int are half/integer positions in native device units;
    nonfinite or coincident positions raise ValueError on construction.
    flux_period is the positive native-device span of one flux quantum.
    inherited_from is the spectrum name supplying untouched alignment, or None
    for directly/manual/auto-aligned values. State commits this carrier with its
    raw flux array under a single spectrum version bump.
    """

    flux_half: float
    flux_int: float
    flux_period: float
    inherited_from: str | None = None

    def __post_init__(self) -> None:
        require_distinct_lines(self.flux_half, self.flux_int)


@dataclass
class SpectrumEntry:
    """One loaded-and-annotated spectrum (≈ analysis.fluxdep.models.SpectrumResult + edit state).

    ``flux_half`` / ``flux_int`` / ``flux_period`` are per-spectrum: each spectrum
    is aligned on its own (the values may be *inherited* as an initial guess from
    an already-loaded spectrum, then fine-tuned). ``aligned`` / ``points_completed``
    gate the pipeline stage shown for this spectrum; completion includes zero
    points. name is the collection identity: the source's absolute realpath
    or the restored checkpoint group name. spec_type selects OneTone or
    TwoTone tooling. raw holds native device values, normalized flux, GHz
    frequency and complex signals; points holds only native device values
    and GHz frequencies. flux_half/flux_int are native device positions of half/integer
    flux; flux_period is the device span of one flux quantum. aligned means
    alignment is committed; alignment_seeded means the scalars can seed a picker.
    device/unit identify the scanned axis (unnamed_device/native for external
    files). device_snapshot preserves optional acquisition values and units;
    these never add to the per-spectrum affine alignment.
    """

    name: str
    spec_type: SpecType
    raw: SpectrumData  # dev_values / fluxs / freqs / signals(complex)
    points: NativePoints
    flux_half: float = 0.0
    flux_int: float = 0.0
    flux_period: float = 1.0
    device: str = "unnamed_device"
    unit: str = "native"
    device_snapshot: dict[str, DeviceSnapshotValue] | None = None
    aligned: bool = False
    points_completed: bool = False  # A result was committed, including zero points.
    # True when flux_half/int are a meaningful initial guess (inherited from
    # another spectrum or already aligned), so the line-picker should seed from
    # them rather than its centre/edge defaults.
    alignment_seeded: bool = False
    # Source of the published alignment, or None for direct/manual alignment.
    inherited_from: str | None = None
    # True means selected on the raw (device, GHz) grid; None means unpublished.
    region_mask: NDArray[np.bool_] | None = None
    # Published OneTone threshold and peak indices; v2 does not store this.
    onetone_state: OneTonePickState | None = None
    # Published TwoTone settings, native-grid mask and brush; v2 omits these.
    twotone_state: TwoTonePickState | None = None

    @property
    def can_seed_alignment(self) -> bool:
        """Whether committed or seeded alignment may be inherited by a new spectrum."""
        return self.aligned or self.alignment_seeded

    @property
    def point_count(self) -> int:
        """Number of available annotated points, independent of stage completion."""
        return int(self.points["freqs"].size)

    def point_fluxs(self) -> NDArray[np.float64]:
        """Map annotated points to reduced flux in their stored order.

        Use the stored half position and signed period. Callers requiring a
        published alignment must check ``aligned`` before using the mapping.
        """
        return value2flux(self.points["dev_values"], self.flux_half, self.flux_period)


def spectrum_result_from_entry(entry: SpectrumEntry) -> SpectrumResult:
    """Project a loaded GUI spectrum into the analysis and checkpoint format.

    Use the entry's nonzero native period and half-flux position for the
    affine mapping. Recompute reduced point fluxs for the v2 payload and share
    the other arrays without copying. Preserve a recorded device snapshot,
    including an empty one, and omit None.
    """
    result = SpectrumResult(
        type=entry.spec_type,
        offset=0.5 - entry.flux_half / entry.flux_period,
        period=entry.flux_period,
        device=entry.device,
        unit=entry.unit,
        spectrum=entry.raw,
        points={**entry.points, "fluxs": entry.point_fluxs()},
    )
    if entry.device_snapshot is not None:
        result["device_snapshot"] = entry.device_snapshot
    return result


@dataclass(frozen=True)
class SearchSpectrumBackground:
    """Detached background and calibration from one search capture.

    spectrum owns the copied processed spectrum, including normalized-flux/GHz
    axes and affine calibration. aligned records whether calibration was
    published and may supply the device axis. Both retain their capture values
    regardless of later source or alignment publication.
    """

    spectrum: SpectrumResult
    aligned: bool


@dataclass(frozen=True)
class SearchRenderFrame:
    """Backgrounds belonging to one search's original normalized-flux cloud.

    spectrums maps source names to detached backgrounds in capture insertion
    order, including zero-point sources. The first aligned background supplies
    the device secondary axis. Capture owns the arrays; result publication copies
    them again. The recorded frame lives and is cleared with search attribution.
    """

    spectrums: dict[str, SearchSpectrumBackground]


@dataclass
class SelectionState:
    """Stable downsample threshold remembered across selector sessions.

    Filter masks live on each SpectrumEntry. A newly opened selector's brush
    selection starts from their published brush masks (all-selected without one).
    """

    min_distance: float = 0.0


@dataclass(frozen=True)
class PipelineStage:
    """One captured node in the app's fit dependency graph.

    name is an internal unique node ID, not a spectrum identifier. version_key
    names a counter in State's VersionTable; version records its captured value.
    inputs names direct upstream nodes in the same snapshot. label is the
    human-readable downstream invalidation target. reason describes a changed
    input using its identity, while display_reason overrides it in the GUI.
    Multiple per-spectrum mask nodes reuse the global selection counter.
    """

    name: str
    version_key: str
    version: int
    inputs: tuple[str, ...]
    label: str
    reason: str
    display_reason: str | None = None


@dataclass
class FitState:
    """Database-search fit inputs and result (the v2 pipeline tail).

    The inputs (``search_db`` / bounds / ``transitions`` / ``r_f`` /
    ``sample_f``) parameterise ``search_database``; the result
    (``params`` = (EJ, EC, EL)) is filled by a search. All of it is a
    process-lifetime singleton on State — one fit per session — so its version
    key (``fit``) is never dropped, only bumped.

    ``transitions`` is a ``TransitionDict`` (TypedDict, accessed with ``[...]``).
    """

    search_db: str = ""
    EJb: tuple[float, float] = (2.0, 15.0)
    ECb: tuple[float, float] = (0.2, 2.0)
    ELb: tuple[float, float] = (0.1, 2.0)
    transitions: TransitionDict = field(default_factory=default_transitions)
    # None means "not provided" (distinct from 0.0); a transition category that
    # needs one (blue/red side → r_f, mirror → sample_f) must have it set.
    r_f: float | None = None
    sample_f: float | None = None
    params: tuple[float, float, float] | None = None  # (EJ, EC, EL)

    # Recorded kernel diagnostics/attribution; None for params-only publication.
    result: DatabaseSearchResult | None = None
    # Detached original normalized-flux/GHz search coordinates, in attribution order.
    # Empty for params-only publication; kernel result.fluxs is modulo-one instead.
    result_fluxs: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    result_freqs: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    # Captured search graph/counters, never refreshed at numeric publication.
    input_stages: tuple[PipelineStage, ...] = ()
    # Same-capture backgrounds/calibration; None only without a recorded search.
    render_frame: SearchRenderFrame | None = None

    @property
    def has_result(self) -> bool:
        """Whether params exist, independent of freshness or recorded quality."""
        return self.params is not None


class FluxDepState:
    """Passive GUI state container for the fluxdep analysis pipeline."""

    def __init__(self, project: AnalysisTarget | None = None) -> None:
        self._owner_guard = OwnerThreadGuard()
        self.project: AnalysisTarget | None = project
        self.spectrums: dict[str, SpectrumEntry] = {}
        self.active_spectrum: str | None = None
        self.selection: SelectionState = SelectionState()
        self.fit: FitState = FitState()
        self.version = VersionTable()

    # ------------------------------------------------------------------
    # Spectrum collection (services write these on the Qt main thread).
    # ------------------------------------------------------------------

    def put_spectrum(self, entry: SpectrumEntry) -> None:
        """Insert the caller's entry and bump its spectrum, pipeline and set versions.

        An existing name or incoming region mask raises ValueError without
        changing the entry, state or versions.
        """
        self._assert_owner()
        if entry.name in self.spectrums:
            raise ValueError(f"Spectrum {entry.name!r} already exists")
        if entry.region_mask is not None:
            raise ValueError("a new spectrum entry cannot carry a region mask")
        self.spectrums[entry.name] = entry
        self.version.bump(spectrum_version_key(entry.name))
        self.version.bump(f"__pipeline:alignment:{entry.name}")
        self.version.bump(f"__pipeline:points:{entry.name}")
        self.version.bump(SPECTRUM_SET_VERSION_KEY)
        logger.debug("put_spectrum: name=%r", entry.name)

    @property
    def has_unaligned_points(self) -> bool:
        """Whether any nonempty spectrum's points lack a published alignment."""
        return any(
            entry.point_count > 0 and not entry.aligned
            for entry in self.spectrums.values()
        )

    def get_spectrum(self, name: str) -> SpectrumEntry:
        """Return the live entry for an opaque literal name, on the owner thread.

        The returned entry is not copied. Unknown names raise InvalidInputError
        with reason unknown_spectrum; foreign threads raise RuntimeError.
        Neither failure changes State or versions.
        """
        self._assert_owner()
        try:
            return self.spectrums[name]
        except KeyError as exc:
            raise InvalidInputError(
                f"no spectrum named {name!r}", reason_code="unknown_spectrum"
            ) from exc

    def remove_spectrum(self, name: str) -> None:
        """Remove ``name`` and retire only its exact spectrum version key.

        Unknown names raise InvalidInputError (unknown_spectrum) without mutation.
        The removed key reads as 0; reloading the same name continues above its
        previous live version.
        The collection version advances, and an active removed name is cleared.
        Discards the region mask with the spectrum.
        """
        self._assert_owner()
        self.get_spectrum(name)
        del self.spectrums[name]
        self.version.retire(spectrum_version_key(name))
        self.version.bump(SPECTRUM_SET_VERSION_KEY)
        if self.active_spectrum == name:
            self.active_spectrum = None
        logger.debug("remove_spectrum: name=%r", name)

    def set_active(self, name: str | None) -> None:
        """Select an existing literal name, or clear selection with None.

        Owner-thread command. Unknown names raise InvalidInputError
        (unknown_spectrum) without changing active selection or versions.
        """
        self._assert_owner()
        if name is not None:
            self.get_spectrum(name)
        self.active_spectrum = name

    def set_alignment(
        self,
        name: str,
        alignment: AlignmentPublication,
        new_fluxs: NDArray[np.float64],
    ) -> None:
        """Commit alignment scalars and the mapped spectrum axis together.

        On the owner thread, replace raw fluxs with finite 1-D ``new_fluxs``
        matching raw dev_values. Preserve native points, picking completion and
        the Filter region. alignment carries scalars and the current source.
        Unknown name raises KeyError; an invalid axis raises ValueError before
        any mutation.
        """
        self._assert_owner()
        entry = self.spectrums[name]
        raw_fluxs = np.asarray(new_fluxs, dtype=np.float64)
        if raw_fluxs.ndim != 1 or raw_fluxs.shape != entry.raw["dev_values"].shape:
            raise ValueError("new_fluxs must match raw dev_values shape")
        if not np.all(np.isfinite(raw_fluxs)):
            raise ValueError("mapped fluxs must be finite")
        entry.raw["fluxs"] = raw_fluxs
        self.spectrums[name] = replace(
            entry,
            flux_half=alignment.flux_half,
            flux_int=alignment.flux_int,
            flux_period=alignment.flux_period,
            inherited_from=alignment.inherited_from,
            aligned=True,
            alignment_seeded=True,
        )
        self.version.bump(spectrum_version_key(name))
        self.version.bump(f"__pipeline:alignment:{name}")

    def set_points(
        self,
        name: str,
        points: NativePoints,
        page_state: OneTonePickState | TwoTonePickState,
    ) -> None:
        """Commit native points and their picker snapshot, including zero points.

        Preserve the published Filter region. Bump spectrum and point versions.
        Both picker types retain their state with the result. Unknown name raises KeyError;
        a snapshot from the wrong picker raises ValueError before writing.
        """
        self._assert_owner()
        entry = self.spectrums[name]
        onetone = isinstance(page_state, OneTonePickState)
        if onetone != (entry.spec_type == "OneTone"):
            raise ValueError(f"picker state does not match {entry.spec_type} spectrum")
        self.spectrums[name] = replace(
            entry,
            points=points,
            points_completed=True,
            onetone_state=page_state
            if isinstance(page_state, OneTonePickState)
            else None,
            twotone_state=page_state
            if isinstance(page_state, TwoTonePickState)
            else None,
        )
        self.version.bump(spectrum_version_key(name))
        self.version.bump(f"__pipeline:points:{name}")

    def set_page_state(
        self, name: str, page_state: OneTonePickState | TwoTonePickState
    ) -> None:
        """Update the TwoTone brush tools without changing published points or versions.

        With no saved picker state on a restored result, page_state also
        supplies the default params and grid mask for opening the picker.
        Raise KeyError for an unknown name and ValueError for a non-TwoTone
        request or a spectrum without a published result.
        """
        self._assert_owner()
        entry = self.spectrums[name]
        if (
            entry.spec_type != "TwoTone"
            or not entry.points_completed
            or not isinstance(page_state, TwoTonePickState)
        ):
            raise ValueError("brush settings require a published TwoTone result")
        published = entry.twotone_state
        if published is not None:
            page_state = replace(
                published, width=page_state.width, mode=page_state.mode
            )
        self.spectrums[name] = replace(entry, twotone_state=page_state)

    def set_selection(
        self, regions: Mapping[str, NDArray[np.bool_]], min_distance: float
    ) -> None:
        """Publish detached, raw-grid regions by spectrum name on the owner thread.

        Unmentioned regions are unchanged. The distance is the nonnegative,
        finite threshold for joint normalized downsampling. Unknown names or
        invalid grids/distances fail before changing State or versions. Bump
        SELECTION_VERSION_KEY once on success.
        """
        self._assert_owner()
        validate_min_distance(min_distance)
        updates: dict[str, SpectrumEntry] = {}
        for name, region in regions.items():
            entry = self.get_spectrum(name)
            validate_region_mask(
                region, (entry.raw["dev_values"].size, entry.raw["freqs"].size)
            )
            updates[name] = replace(entry, region_mask=region.copy())
        self.spectrums.update(updates)
        self.selection = SelectionState(min_distance=min_distance)
        self.version.bump(SELECTION_VERSION_KEY)

    def set_project(self, project: AnalysisTarget | None) -> None:
        self._assert_owner()
        self.project = project
        self.version.bump(PROJECT_VERSION_KEY)

    def set_fit_params(
        self,
        search_db: str,
        bounds: ParamBounds,
        transitions: TransitionDict,
        r_f: float | None,
        sample_f: float | None,
    ) -> None:
        """Record the search inputs; clears any stale result.

        Changing the inputs invalidates a prior search result (it was for the old
        parameters), so ``params`` resets to None — a downstream reader never
        sees a result that disagrees with the inputs it reads.
        """
        self._assert_owner()
        self.fit = FitState(
            search_db=search_db,
            EJb=bounds.EJ,
            ECb=bounds.EC,
            ELb=bounds.EL,
            transitions=transitions,
            r_f=r_f,
            sample_f=sample_f,
        )
        self.version.bump(FIT_VERSION_KEY)
        self.version.bump("__pipeline:fit-inputs")

    def set_fit_result(self, params: tuple[float, float, float]) -> None:
        """Publish params-only EJ/EC/EL GHz on current inputs, without quality.

        Owner-thread only. Capture current dependencies for this numeric-only
        result. Advance result availability, never the fit-input counter.
        Clears previous search attribution/cloud and quality.
        """
        self._assert_owner()
        self.fit = replace(
            self.fit,
            params=params,
            result=None,
            result_fluxs=np.empty(0),
            result_freqs=np.empty(0),
            render_frame=None,
            input_stages=self.pipeline_snapshot(),
        )
        self.version.bump(FIT_VERSION_KEY)

    def capture_render_frame(self) -> SearchRenderFrame:
        """Copy all published source backgrounds/calibrations on the owner thread.

        Returns a detached normalized-flux/GHz frame in source insertion order,
        including empty sampled sources. No inputs or versions change. Foreign
        threads raise RuntimeError. Later State mutation cannot alter this frame.
        """
        self._assert_owner()
        return SearchRenderFrame(
            {
                name: SearchSpectrumBackground(
                    spectrum=deepcopy(spectrum_result_from_entry(entry)),
                    aligned=entry.aligned,
                )
                for name, entry in self.spectrums.items()
            }
        )

    def set_search_result(
        self,
        result: DatabaseSearchResult,
        fluxs: NDArray[np.float64],
        freqs: NDArray[np.float64],
        stages: tuple[PipelineStage, ...],
        render_frame: SearchRenderFrame,
    ) -> None:
        """Publish full kernel result with its original captured inputs, on owner.

        fluxs/freqs are same-order 1-D normalized-flux/GHz coordinates, before
        kernel modulo-one wrapping. Copy them so later capture-array edits cannot
        change plotted attribution. stages is the same capture's immutable graph.
        render_frame holds the same capture's backgrounds and calibration; copy
        it so later capture edits cannot change the recorded visualization.
        Never re-read live inputs or reset captured counters. Late direct
        publications retain their true stale reasons; the operation owner refuses
        changed dependencies before this call. Shape mismatches raise ValueError
        without publication. Result publication does not advance input versions.
        """
        self._assert_owner()
        if (
            fluxs.ndim != 1
            or freqs.shape != fluxs.shape
            or result.transition_indices.shape != fluxs.shape
            or result.outlier_mask.shape != fluxs.shape
        ):
            raise ValueError("captured coordinates must match kernel attribution shape")
        self.fit = replace(
            self.fit,
            params=result.params,
            result=result,
            result_fluxs=fluxs.copy(),
            result_freqs=freqs.copy(),
            input_stages=stages,
            render_frame=deepcopy(render_frame),
        )
        self.version.bump(FIT_VERSION_KEY)

    def pipeline_snapshot(self) -> tuple[PipelineStage, ...]:
        """Capture fit dependencies on alignment, Filter masks and membership.

        The masks depend on native points, not alignment. Reuses fit,
        collection and selection counters. Alignment and points have private
        stage counters because spectrum counters also guard contexts.
        Includes zero-point sources. Owner-thread only; does not mutate State.
        """
        self._assert_owner()
        stages: list[PipelineStage] = []
        alignments: list[str] = []
        masks: list[str] = []
        for name in self.spectrums:
            display_name = spectrum_display_name(name)
            alignment = f"__pipeline:alignment:{name}"
            points = f"__pipeline:points:{name}"
            mask = f"__pipeline:mask:{name}"
            stages.extend(
                (
                    PipelineStage(
                        alignment,
                        alignment,
                        self.version.get(alignment),
                        (),
                        f"alignment of {name}",
                        f"{name} re-aligned",
                        display_reason=f"{display_name} re-aligned",
                    ),
                    PipelineStage(
                        points,
                        points,
                        self.version.get(points),
                        (),
                        f"points of {name}",
                        f"points of {name} changed",
                        display_reason=f"points of {display_name} changed",
                    ),
                    PipelineStage(
                        mask,
                        SELECTION_VERSION_KEY,
                        self.version.get(SELECTION_VERSION_KEY),
                        (points,),
                        f"filter mask of {name}",
                        "filter changed",
                    ),
                )
            )
            alignments.append(alignment)
            masks.append(mask)
        if not masks:
            masks.append("__pipeline:mask")
            stages.append(
                PipelineStage(
                    "__pipeline:mask",
                    SELECTION_VERSION_KEY,
                    self.version.get(SELECTION_VERSION_KEY),
                    (),
                    "filter",
                    "filter changed",
                )
            )
        stages.append(
            PipelineStage(
                SPECTRUM_SET_VERSION_KEY,
                SPECTRUM_SET_VERSION_KEY,
                self.version.get(SPECTRUM_SET_VERSION_KEY),
                (),
                "spectrum collection",
                "spectrum collection changed",
            )
        )
        stages.append(
            PipelineStage(
                FIT_VERSION_KEY,
                "__pipeline:fit-inputs",
                self.version.get("__pipeline:fit-inputs"),
                (SPECTRUM_SET_VERSION_KEY, *alignments, *masks),
                "fit",
                "fit parameters changed",
            )
        )
        return tuple(stages)

    def invalidated(self, before: tuple[PipelineStage, ...]) -> list[str]:
        """Return downstream labels made invalid since an owner snapshot.

        before comes from pipeline_snapshot immediately before a publication.
        The publishing node is not itself downstream. Returns graph order,
        deduplicated, including transitive mask and fit dependencies.
        Does not clear results or mutate State.
        """
        self._assert_owner()
        previous = {stage.name: stage.version for stage in before}
        affected: set[str] = set()
        labels: list[str] = []
        for stage in self.pipeline_snapshot():
            upstream_changed = any(name in affected for name in stage.inputs)
            changed = previous.get(stage.name, stage.version) != stage.version
            if upstream_changed:
                labels.append(stage.label)
            if changed or upstream_changed:
                affected.add(stage.name)
        return list(dict.fromkeys(labels))

    @property
    def fit_stale_reasons(self) -> list[str]:
        """Return root changes for GUI display, or [] without a result.

        Uses shortened spectrum display names. Reads current counters against
        the recorded graph, so removals and reloads cannot make a result fresh.
        """
        return self._fit_stale_reasons(use_display_names=True)

    @property
    def fit_stale_identity_reasons(self) -> list[str]:
        """Return root changes for errors, using full identities, or [] without a result."""
        return self._fit_stale_reasons(use_display_names=False)

    def _fit_stale_reasons(self, *, use_display_names: bool) -> list[str]:
        self._assert_owner()
        affected: set[str] = set()
        reasons: list[str] = []
        for stage in self.fit.input_stages:
            upstream_changed = any(name in affected for name in stage.inputs)
            changed = self.version.get(stage.version_key) != stage.version
            if changed and not upstream_changed:
                reasons.append(
                    (stage.display_reason or stage.reason)
                    if use_display_names
                    else stage.reason
                )
            if changed or upstream_changed:
                affected.add(stage.name)
        return list(dict.fromkeys(reasons))

    def assert_owner_thread(self) -> None:
        """Reject foreign-thread access to owner-only snapshots and commands.

        The owner is the thread constructing this State. Raises RuntimeError
        without reading or changing any pipeline data.
        """
        self._owner_guard.assert_owner()

    def _assert_owner(self) -> None:
        self.assert_owner_thread()
