"""Acquire-level segment engine and immutable ns/GHz timeline records."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, overload

if TYPE_CHECKING:
    from ._routing_facts import RoutingFacts
    from .kernel import Kernel
    from .kernels._dop853_opencl import OpenCLBackend

import numpy as np
from numpy.typing import NDArray

from ._envelope import sample_values
from ._timeline_selection import select_points
from ._validation import density, integers, owned, shape
from .drive_timing import DriveTiming, elapsed_from_reference_ns
from .secular import (
    FluxSchedule,
    FluxWaveform,
    SegmentShift,
    StarkOrderInversion,
)
from .telemetry import (
    FamilyRouting,
    merge_family,
    reused_routing,
)

# Numerical algorithm revision used by capture, reporting, and simulator caches.
SEGMENT_NUMERIC_VERSION = "segment-engine-v18"


@dataclass(frozen=True)
class EnvelopeSpec:
    """Immutable envelope description; identity hashes its complete content.

    kind: constant (unity) or sampled. Analytic pulse shapes arrive sampled.
    samples: complex128 (n,) dimensionless amplitudes, with DRAG Q in the
        imaginary part. sample_ns: float64 (n,) increasing pulse-local ns
        starting at zero. Both arrays are empty for constant envelopes.
    identity: automatically computed stable SHA256 of kind, samples and sample
        times, not caller metadata or a Python object identity.
    Arrays own read-only copies.

    Raises:
        ValueError: message names invalid kind, finite values, shape, zero
        origin, increasing times, or nonempty constant samples.
    """

    kind: Literal["constant", "sampled"]
    samples: NDArray[np.complex128] = field(
        default_factory=lambda: np.empty(0, dtype=np.complex128)
    )
    sample_ns: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    identity: str = field(init=False)

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "sampled"):
            raise ValueError("unknown envelope kind")
        samples = owned(self.samples, np.complex128, "envelope samples")
        times = owned(self.sample_ns, np.float64, "envelope sample times")
        if samples.ndim != 1:
            raise ValueError("envelope samples must be a vector")
        shape(times, samples.shape, "envelope sample times")
        if self.kind == "sampled":
            if not len(times) or times[0] != 0:
                raise ValueError("sampled envelope times must start at zero")
            if np.any(np.diff(times) <= 0):
                raise ValueError("sampled envelope times must be increasing")
        elif len(samples):
            raise ValueError("constant envelopes cannot contain samples")
        digest = sha256(self.kind.encode("ascii"))
        digest.update(samples.astype("<c16").tobytes())
        digest.update(times.astype("<f8").tobytes())
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "sample_ns", times)
        object.__setattr__(self, "identity", digest.hexdigest())

    def values(self, local_ns: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Evaluate finite nonnegative pulse-local times, retaining input shape.

        Interpolate real and imaginary parts linearly and hold the final sample
        through pulse end. Constant envelopes return unity. Pulse support is
        enforced by tracks/segments, not this evaluator.

        Raises:
            ValueError: times are not finite or are negative.
        """
        times = np.asarray(local_ns, dtype=np.float64)
        if not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("envelope evaluation times must be finite and nonnegative")
        return sample_values(times, self.sample_ns, self.samples)


@dataclass(frozen=True)
class DriveTrack:
    """One drive slot across points; every per-point array has shape (n,).

    port: nonempty SecularDrive name.
    start_ns, duration_ns: nonnegative float64 support [start,start+duration).
    frequency_ghz: signed float64 carrier in cycles/ns.
    phase_rad: float64 phase at phase_reference_ns, including virtual Z.
    phase_reference_ns: exact scalar oscillator reference in ns, shared by
        all points in the track. It may lie outside the pulse or shot.
    exact_timing: optional source ticks for the drive support and sample knots.
        Their ns projections must match the float inputs. None means the
        floating-point coordinates are the only source of timing information.
    amplitude: signed float64 real gain times the port's input scale.
    envelopes: candidate EnvelopeSpec tuple; identities enter prepare keys.
    envelope_index: int64 index into envelopes for each point.
    active: bool mask per point; false means no drive in this slot.
    Arrays own read-only copies. Invalid shapes, times or indices raise
    ValueError. Readout truncation belongs to Engine, not this record.

    Raises:
        ValueError: message names shape, nonnegative support, or envelope
        index when that condition fails.
        TypeError: phase_reference_ns is not a Fraction.
        OverflowError: phase_reference_ns is outside the float64 range.
    """

    port: str
    start_ns: NDArray[np.float64]
    duration_ns: NDArray[np.float64]
    frequency_ghz: NDArray[np.float64]
    phase_rad: NDArray[np.float64]
    amplitude: NDArray[np.float64]
    envelopes: tuple[EnvelopeSpec, ...]
    envelope_index: NDArray[np.int64]
    active: NDArray[np.bool_]
    phase_reference_ns: Fraction = Fraction(0)
    exact_timing: DriveTiming | None = None

    def __post_init__(self) -> None:
        if type(self.phase_reference_ns) is not Fraction:
            raise TypeError("phase_reference_ns must be a Fraction")
        float(self.phase_reference_ns)  # Reject references outside float64 range.
        if not self.port or np.asarray(self.start_ns).ndim != 1:
            raise ValueError("drive requires a port and per-point vectors")
        expected = self.start_ns.shape
        for name in (
            "start_ns",
            "duration_ns",
            "frequency_ghz",
            "phase_rad",
            "amplitude",
        ):
            array = owned(getattr(self, name), np.float64, name)
            shape(array, expected, name)
            object.__setattr__(self, name, array)
        if np.any(self.start_ns < 0) or np.any(self.duration_ns < 0):
            raise ValueError("drive support must be nonnegative")
        indices = integers(self.envelope_index, "envelope indices")
        shape(indices, expected, "envelope indices")
        if np.any(indices < 0) or np.any(indices >= len(self.envelopes)):
            raise ValueError("envelope index out of range")
        if np.asarray(self.active).dtype.kind != "b":
            raise ValueError("active must be boolean")
        active = owned(self.active, np.bool_, "active mask")
        shape(active, expected, "active mask")
        object.__setattr__(self, "envelope_index", indices)
        object.__setattr__(self, "active", active)
        if self.exact_timing is not None:
            self._validate_exact_timing(self.exact_timing)

    def _validate_exact_timing(self, timing: DriveTiming) -> None:
        clock = timing.time_base
        if not np.array_equal(
            clock.ns(timing.start_ticks), self.start_ns
        ) or not np.array_equal(clock.ns(timing.duration_ticks), self.duration_ns):
            raise ValueError("exact drive timing must match start_ns and duration_ns")
        periods = timing.sample_period_ticks
        if not periods:
            return
        if len(periods) != len(self.envelopes):
            raise ValueError("exact drive timing must have one period per envelope")
        for period, envelope in zip(periods, self.envelopes, strict=True):
            if period is None:
                continue
            if envelope.kind != "sampled":
                raise ValueError("exact sample periods require sampled envelopes")
            clock.validate_ticks(int(period) * (len(envelope.sample_ns) - 1))
            steps = np.arange(len(envelope.sample_ns), dtype=np.int64)
            if not np.array_equal(clock.ns(steps * period), envelope.sample_ns):
                raise ValueError("exact sample period must match sample_ns")

    @overload
    def phase_at_ns(self, time_ns: float, point: int) -> np.float64: ...

    @overload
    def phase_at_ns(
        self, time_ns: NDArray[np.float64], point: NDArray[np.int64]
    ) -> NDArray[np.float64]: ...

    def phase_at_ns(
        self, time_ns: float | NDArray[np.float64], point: int | NDArray[np.int64]
    ) -> np.float64 | NDArray[np.float64]:
        """Evaluate the unwrapped carrier phase at scalar or aligned absolute ns.

        point selects positional rows, not logical point IDs. Invalid indices
        raise IndexError. Finite ns need not be inside the pulse support. If
        time_ns matches a point's onset and source ticks are available, use
        their exact time rather than the rounded onset coordinate.
        """
        elapsed = elapsed_from_reference_ns(time_ns, self.phase_reference_ns)
        timing = self.exact_timing
        if timing is not None:
            at_onset = time_ns == self.start_ns[point]
            if np.any(at_onset):
                ticks = np.asarray(timing.start_ticks[point], dtype=np.int64)
                exact = timing.time_base.elapsed_ns(
                    ticks[at_onset], self.phase_reference_ns
                )
                selected = np.array(elapsed, copy=True)
                selected[at_onset] = exact
                elapsed = selected
        return 2 * np.pi * self.frequency_ghz[point] * elapsed + self.phase_rad[point]


@dataclass(frozen=True)
class TimelineBatch:
    """Evolution data for the points of one template, in batch row order.

    points: unique nonnegative int64 (n,) C1 point indices.
    tracks: DriveTrack tuple, one slot per drive with n per-point values.
    flux: FluxSchedule containing n ragged point spans.
    end_ns: nonnegative float64 (n,) readout start times. Engine ignores tracks
        and flux segments beyond these times, returning DC-basis densities.
    flux_waveform: optional continuous absolute flux samples in batch point
        order, with the same loop count as flux. Required by flux_dop853.
        None means no continuous samples were supplied.
    segment_boundaries: optional point-aligned tuples of strictly increasing,
        finite absolute ns in [0, end_ns]. Empty outer tuple means none.
    segment_shifts: optional point-aligned tuples of SegmentShift in increasing
        span order. Each span must exactly match a segment_spans result; shifts
        never introduce boundaries. Unlisted spans have zero shift. Empty outer
        tuple means no shifts. State order is the physical flux model basis.
    start_ns: optional finite float64 (n,) absolute ns, paired with
        initial_densities. Each value must be 0 or a final segment_spans boundary
        no later than end_ns. Planning retains the common origin; only spans in
        [start_ns,end_ns] evolve. Invalid starts raise ValueError naming point
        and value. None starts every point at zero using ModelSource's density.
    initial_densities: optional complex128 (n,M,M) DC-energy-basis densities in
        point order, paired with start_ns. Each obeys ModelSource's existing
        finite, square, Hermitian, trace-one and positive density invariants,
        without normalization or clipping. M must match the source at evolve.
        Unpaired fields or invalid shapes/invariants raise ValueError.
    Arrays own read-only copies. Invalid boundaries/spans fail at construction.

    Raises:
        ValueError: message names shape for misaligned per-point arrays,
        point indices for invalid points, or readout times/flux for bad spans.
    """

    points: NDArray[np.int64]
    tracks: tuple[DriveTrack, ...]
    flux: FluxSchedule
    end_ns: NDArray[np.float64]
    flux_waveform: FluxWaveform | None = None
    segment_boundaries: tuple[tuple[float, ...], ...] = ()
    segment_shifts: tuple[tuple[SegmentShift, ...], ...] = ()
    start_ns: NDArray[np.float64] | None = None
    initial_densities: NDArray[np.complex128] | None = None

    def __post_init__(self) -> None:
        points = integers(self.points, "point indices")
        if (
            points.ndim != 1
            or np.any(points < 0)
            or len(np.unique(points)) != len(points)
        ):
            raise ValueError("point indices must be a unique nonnegative vector")
        end = owned(self.end_ns, np.float64, "readout times")
        shape(end, points.shape, "readout times")
        if np.any(end < 0) or len(self.flux.offsets) != len(points) + 1:
            raise ValueError("readout times/flux must match points")
        if self.flux_waveform is not None:
            shape(
                self.flux_waveform.offsets, (len(points) + 1,), "flux waveform offsets"
            )
            if self.flux_waveform.flux.shape[1] != self.flux.level.shape[1]:
                raise ValueError("flux waveform loop shape must match schedule")
        for track in self.tracks:
            shape(track.start_ns, points.shape, "drive track")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "end_ns", end)
        self._validate_segments()
        self._validate_continuation()

    def select_points(self, positions: Sequence[int]) -> TimelineBatch:
        """Return an immutable batch for the given zero-based row positions.

        Positions index this batch's rows, not the flat point IDs in `points`.
        The result follows the supplied order. Empty positions select zero rows;
        negative, out-of-range, repeated or non-integer positions raise ValueError.

        Select point IDs, end times, and all per-point drive fields, keeping
        each track's port and envelope table. Select flux schedule rows and
        waveform rows (if present), rebuilding offsets from zero. Select
        segment boundaries, span shifts, continuation start times and initial
        densities. Absent optional data stays absent. Do not rebase absolute
        times or phase origins. The original batch is unchanged.
        """
        return select_points(self, positions)

    def _validate_continuation(self) -> None:
        if (self.start_ns is None) != (self.initial_densities is None):
            raise ValueError("start_ns and initial_densities must be supplied together")
        if self.start_ns is None or self.initial_densities is None:
            return
        starts = np.array(self.start_ns, dtype=np.float64, copy=True)
        shape(starts, self.points.shape, "start_ns")
        for index, spans in enumerate(segment_spans(self)):
            value = starts[index]
            boundaries = {0.0, *(t for span in spans for t in span)}
            if (
                not np.isfinite(value)
                or value not in boundaries
                or value > self.end_ns[index]
            ):
                raise ValueError(f"point {self.points[index]} invalid start_ns {value}")
        initial = owned(self.initial_densities, np.complex128, "initial densities")
        if initial.ndim != 3 or len(initial) != len(self.points):
            raise ValueError("initial densities shape must be (n,M,M)")
        if initial.shape[1] == 0 or initial.shape[1] != initial.shape[2]:
            raise ValueError("initial densities shape must be (n,M,M)")
        for matrix in initial:
            density(matrix)
        starts.setflags(write=False)
        object.__setattr__(self, "start_ns", starts)
        object.__setattr__(self, "initial_densities", initial)

    def _validate_segments(self) -> None:
        boundaries = tuple(
            tuple(float(t) for t in times) for times in self.segment_boundaries
        )
        if boundaries and len(boundaries) != len(self.points):
            raise ValueError("segment boundaries must match points")
        for point, times in enumerate(boundaries):
            values = np.asarray(times)
            if (
                not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values > self.end_ns[point])
                or np.any(np.diff(values) <= 0)
            ):
                raise ValueError(
                    "segment boundaries must increase within readout times"
                )
        shifts = tuple(tuple(point) for point in self.segment_shifts)
        if shifts and len(shifts) != len(self.points):
            raise ValueError("segment shifts must match points")
        object.__setattr__(self, "segment_boundaries", boundaries)
        object.__setattr__(self, "segment_shifts", shifts)
        if shifts:
            for supplied, spans in zip(shifts, segment_spans(self), strict=True):
                previous_end = -1.0
                for shift in supplied:
                    if (
                        shift.start_ns,
                        shift.end_ns,
                    ) not in spans or shift.start_ns < previous_end:
                        raise ValueError(
                            "shift span must match a final segment without overlap"
                        )
                    previous_end = shift.end_ns


def segment_spans(batch: TimelineBatch) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Query final half-open ns spans, in batch point order, without model/cache work.

    Spans touch without overlap and cover [0, end_ns]; zero duration gives ().
    Uses exactly evolve's flux, active microwave/plateau and neutral boundaries.
    SegmentShift values do not change this partition. No kernel is prepared and
    neither a ModelSource nor an Engine is needed. Invalid batch input raises
    ValueError at TimelineBatch construction.
    """
    from ._planning import batch_boundaries

    events, ends, _ = batch_boundaries(batch, {})
    return tuple(
        tuple(
            (float(a), float(b))
            for a, b in zip(
                events["time"][events["timeline"] == point],
                ends[events["timeline"] == point],
                strict=True,
            )
        )
        for point in range(len(batch.points))
    )


@dataclass(frozen=True)
class PathDiagnostics:
    """Author-only aggregate counts, not acquisition results.

    segments_by_kernel: kernel name -> nonnegative timeline-segment count.
        A shared prefix segment counts once per adopting timeline under the
        kernel that computed it. Its exceedances scale by the same rule.
    points_by_class: dispatch path-class name -> nonnegative point count.
    exceeded_by_kernel: kernel name -> post-apply accuracy exceedance segment
        count, with only positive counts retained. These reports do not
        trigger a retry or a change to the kernel's approximation.
    max_trace_error: maximum absolute complex trace-minus-one of final
        readout densities before correction; zero for an empty evolve.
        Report-only, without applying a readout tolerance.
    routing: optional family work reports, empty when telemetry is disabled.
        Timings describe this call only, never the call that populated a cache.
    All mappings default empty, own immutable copies and reject empty names
    or negative counts with ValueError. A point may participate in several
    path classes.
    """

    segments_by_kernel: Mapping[str, int] = field(default_factory=dict)
    points_by_class: Mapping[str, int] = field(default_factory=dict)
    exceeded_by_kernel: Mapping[str, int] = field(default_factory=dict)
    max_trace_error: float = 0.0
    routing: Mapping[str, FamilyRouting] = field(default_factory=dict)
    frontend_cpu_s: float = 0.0
    """Calling-thread geometry and WorkPlan CPU; zero when telemetry is off."""
    point_members: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    """Class -> increasing unique nonnegative TimelineBatch.points indices.

    Keys equal points_by_class keys and each tuple's length equals its count.
    Engine fills caller point IDs, not internal timeline offsets. The mapping
    and member tuples own immutable copies. Invalid membership raises ValueError.
    """

    duration_ns_by_kernel: Mapping[str, float] = field(default_factory=dict)
    """Family -> total physical ns with the same logical consumers as segments.

    Shared prefixes count once per adopting timeline. Always populated without
    CPU clocks, including when telemetry is off. Keys must equal segment keys;
    values must be finite and nonnegative. The mapping owns a read-only copy.
    Merge adds lengths; exact-result reuse retains them with zero measured CPU.
    """

    execution_device: str = "cpu"
    """Device that produced these results, even when telemetry is disabled.

    "cpu" means no row ran on GPU. Otherwise the identity is
    "opencl:<device name>/<driver version>/<kernel version>/<pyopencl version>",
    where the kernel version hashes the generated OpenCL source.
    Merge keeps the GPU identity if present, ignoring CPU-only parts; it
    raises ValueError for distinct GPU identities. Exact-result reuse retains
    the identity of the device that computed the cached result.
    """

    stark_order_inversions: tuple[StarkOrderInversion, ...] = ()
    """Adjacent state inversions from applied shifts, even with telemetry off."""

    guard_failed_by_family: Mapping[str, int] = field(default_factory=dict)
    """Family -> completed logical segments whose accuracy check failed."""

    guard_unchecked_by_family: Mapping[str, int] = field(default_factory=dict)
    """Family -> completed logical segments explicitly requested without a guard."""

    reselected_by_family: Mapping[str, int] = field(default_factory=dict)
    """Family -> segments it refused at apply that another family executed."""

    def for_reuse(self, *, telemetry: bool) -> PathDiagnostics:
        """Preserve routes but report no kernel calls for an exact-result hit.

        Enabled reports count each logical segment as a cache hit, with zero
        CPU, rejections and estimated work. Physical duration is preserved even
        through a telemetry-disabled report. Any recorded detection failure is
        preserved. Disabled reports have no routing. Guard execution counts
        are empty because a reuse hit checks and executes no new segments.
        """
        routing = (
            reused_routing(
                self.segments_by_kernel, self.duration_ns_by_kernel, self.routing
            )
            if telemetry
            else {}
        )
        return replace(
            self,
            frontend_cpu_s=0.0,
            routing=routing,
            guard_failed_by_family={},
            guard_unchecked_by_family={},
            reselected_by_family={},
        )

    def _freeze_logical_durations(self) -> None:
        """Own the immutable duration map and enforce its segment-count alignment."""
        durations = dict(self.duration_ns_by_kernel)
        if durations.keys() != self.segments_by_kernel.keys():
            raise ValueError("duration keys must match segments_by_kernel")
        if any(not np.isfinite(value) or value < 0 for value in durations.values()):
            raise ValueError("duration values must be finite and nonnegative")
        object.__setattr__(self, "duration_ns_by_kernel", MappingProxyType(durations))

    def warn_exceeded(self, *, stacklevel: int = 2) -> None:
        """Warn once for all report-only accuracy exceedances, if any.

        Counts and results remain unchanged. stacklevel selects the warning's
        caller location using the standard warnings.warn convention.
        """
        exceeded = self.exceeded_by_kernel
        if exceeded:
            details = ", ".join(
                f"{name}: {count}" for name, count in sorted(exceeded.items())
            )
            warnings.warn(
                f"segment accuracy check exceeded in {sum(exceeded.values())} segments "
                f"({details}); results use the uncorrected approximation",
                RuntimeWarning,
                stacklevel=stacklevel,
            )

    def __post_init__(self) -> None:
        object.__setattr__(self, "routing", MappingProxyType(dict(self.routing)))
        self._freeze_logical_durations()
        members = {key: tuple(values) for key, values in self.point_members.items()}
        if members.keys() != self.points_by_class.keys():
            raise ValueError("point membership keys must match points_by_class")
        for name, values in members.items():
            if (
                len(values) != self.points_by_class[name]
                or any(
                    not np.issubdtype(type(value), np.integer) or value < 0
                    for value in values
                )
                or any(a >= b for a, b in zip(values[:-1], values[1:], strict=True))
            ):
                raise ValueError(
                    "point members must be increasing unique indices matching counts"
                )
        object.__setattr__(self, "point_members", MappingProxyType(members))
        if not np.isfinite(self.max_trace_error) or self.max_trace_error < 0:
            raise ValueError("max_trace_error must be finite and nonnegative")
        for name, counts in (
            ("segments_by_kernel", self.segments_by_kernel),
            ("points_by_class", self.points_by_class),
            ("exceeded_by_kernel", self.exceeded_by_kernel),
            ("guard_failed_by_family", self.guard_failed_by_family),
            ("guard_unchecked_by_family", self.guard_unchecked_by_family),
            ("reselected_by_family", self.reselected_by_family),
        ):
            if any(not key or value < 0 for key, value in counts.items()):
                raise ValueError("diagnostics require names and nonnegative counts")
            copied = dict(counts)
            if name in (
                "exceeded_by_kernel",
                "guard_failed_by_family",
                "guard_unchecked_by_family",
                "reselected_by_family",
            ):
                copied = {key: value for key, value in copied.items() if value > 0}
            object.__setattr__(self, name, MappingProxyType(copied))


def merge_path_diagnostics(parts: Sequence[PathDiagnostics]) -> PathDiagnostics:
    """Merge author-only evolve/span diagnostics without double-counting points.

    parts is a sequence of validated PathDiagnostics. Per-class point_members
    are unioned and sorted; points_by_class is the resulting distinct count.
    segments_by_kernel, duration_ns_by_kernel, exceeded_by_kernel, guard
    execution and reselection counts, and frontend_cpu_s are summed.
    max_trace_error is the maximum, or zero for empty parts. Routing sums each
    family's row counts, CPU times, hits, rejections, costs, builds,
    admission rows and endpoints by tableau and OpenCL. Stark-order observations
    concatenate in input order, including repeated spans in distinct outcomes.
    Routing keeps each family's first nonempty OpenCL detection failure.
    estimated_cpu_s is None if any contributing family estimate is unknown.
    Reuse-hit diagnostics participate exactly as returned, without adding hits
    or replacing their counts. Empty parts returns empty PathDiagnostics.
    CPU-only parts do not override a GPU execution_device; conflicting GPU
    identities raise ValueError. Inputs are unchanged.
    """
    devices = {part.execution_device for part in parts} - {"cpu"}
    if len(devices) > 1:
        raise ValueError(f"cannot merge GPU execution devices: {sorted(devices)}")
    segments: Counter[str] = Counter()
    durations: Counter[str] = Counter()
    exceeded: Counter[str] = Counter()
    guard_failed: Counter[str] = Counter()
    guard_unchecked: Counter[str] = Counter()
    reselected: Counter[str] = Counter()
    members: dict[str, set[int]] = {}
    routing: dict[str, list[FamilyRouting]] = {}
    for part in parts:
        segments.update(part.segments_by_kernel)
        durations.update(part.duration_ns_by_kernel)
        exceeded.update(part.exceeded_by_kernel)
        guard_failed.update(part.guard_failed_by_family)
        guard_unchecked.update(part.guard_unchecked_by_family)
        reselected.update(part.reselected_by_family)
        for name, indices in part.point_members.items():
            members.setdefault(name, set()).update(indices)
        for name, report in part.routing.items():
            routing.setdefault(name, []).append(report)
    return PathDiagnostics(
        segments,
        {name: len(indices) for name, indices in members.items()},
        exceeded,
        max((part.max_trace_error for part in parts), default=0.0),
        {name: merge_family(reports) for name, reports in routing.items()},
        sum(part.frontend_cpu_s for part in parts),
        {name: tuple(sorted(indices)) for name, indices in members.items()},
        duration_ns_by_kernel=durations,
        stark_order_inversions=tuple(
            entry for part in parts for entry in part.stark_order_inversions
        ),
        execution_device=next(iter(devices), "cpu"),
        guard_failed_by_family=guard_failed,
        guard_unchecked_by_family=guard_unchecked,
        reselected_by_family=reselected,
    )


@dataclass(frozen=True)
class EvolutionResult:
    """Densities at readout start, always in the DC (level zero) eigenbasis.

    points: unique nonnegative int64 (n,), union of input batch point indices.
    densities: finite complex128 (n,M,M), including basis conversion at end_ns
        for timelines ending at another flux level. Engine outputs meet the
        density invariants required by TimelineBatch.initial_densities.
    paths: author-only PathDiagnostics of segments and point classes.
    routing_facts: immutable records in evolve order, one per evolve with points.
        Save them with a retained result and pass them to routing.reuse.
    Arrays own read-only copies.

    Raises:
        ValueError: message names shape, finite data or point indices.
    """

    points: NDArray[np.int64]
    densities: NDArray[np.complex128]
    paths: PathDiagnostics
    routing_facts: tuple[RoutingFacts, ...] = ()

    def __post_init__(self) -> None:
        points = integers(self.points, "result point indices")
        if (
            points.ndim != 1
            or np.any(points < 0)
            or len(np.unique(points)) != len(points)
        ):
            raise ValueError("result points must be a unique nonnegative vector")
        densities = owned(self.densities, np.complex128, "result densities")
        if (
            densities.ndim != 3
            or densities.shape[0] != len(points)
            or densities.shape[1] == 0
            or densities.shape[1] != densities.shape[2]
        ):
            raise ValueError("result densities must have shape (points, M, M)")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "densities", densities)


@dataclass(frozen=True)
class _ExecutionSession:
    """Resources routing may borrow while execution holds the Engine lock."""

    kernels: Mapping[str, Kernel]
    opencl: OpenCLBackend | None
    chunks: int
    inventory_chunks: bool
    defer_stark_order: bool


class Engine:
    """Segment engine with inline or threaded execution.

    workers: positive host parallel width; CPU kernels remain single-threaded.
    kernels: optional stateless internal Kernel collection replacing the
        production registry. Names must be unique. Missing required names and
        terminal guard rejections raise instead of silently rerouting.
    backend: "cpu" always uses CPU and never loads OpenCL. "auto" (default)
        checks OpenCL lazily at the first eligible DOP853 endpoint and uses
        it only when its batch price beats CPU. A failed device check leaves
        the Engine on CPU. A failed build for a selected dimension sends that
        dimension to CPU. "opencl" requires the gpu extra and an OpenCL GPU
        with cl_khr_fp64 that passes the build and endpoint probe at construction.
        Unavailable dependencies or a failed probe raise RuntimeError. Forced
        mode bypasses batch pricing and automatic CPU fallback.
        Explicit collapse operators always use CPU DOP853. A secular-only
        dop853 segment can use the GPU when it is an independent
        interaction-frame row at DC without a flux waveform or segment shift,
        its dimension is at most 32, and two sampled tones both cover the whole
        100–10000 ns segment with at most 960 distinct knots across their grids.
        Ineligible segments,
        shared prefixes and other families use CPU. Program builds on first
        use of a dimension use the simulator user cache. Forced OpenCL build
        failures and all point execution errors propagate from evolve, without
        CPU retry. Unknown values raise ValueError.
    chunks_per_worker: optional positive fixed chunk multiplier. None selects
        timeline batching from the complete acquire inventory and keeps six
        prepare chunks per worker. Scheduling does not change numerical admission.

    The zero-level model identity names the whole source, including absolute DC
    flux. Every used model's explicit collapse operators also enter by content.
    Callers serialize operations sharing a source, including across Engines.
    Engine retains no density, propagator, ADC or noisy output across evolves.
    close is idempotent and waits for active work. Empty work, a single timeline
    and workers=1 run inline. Other calls own a joblib threading pool only during
    evolve. Native BLAS uses one thread throughout evolve, coordinated across
    Engines; the last overlapping call restores the original process-wide limit.
    """

    def __init__(
        self,
        workers: int,
        *,
        kernels: Sequence[Kernel] | None = None,
        chunks_per_worker: int | None = None,
        backend: Literal["auto", "cpu", "opencl"] = "auto",
    ) -> None:
        """Create an Engine under the execution contract above."""
        from .kernels import REGISTRY
        from .kernels._dop853_opencl import OpenCLBackend

        if backend not in ("auto", "cpu", "opencl"):
            raise ValueError(f"unknown evolution backend: {backend!r}")
        if workers < 1 or (chunks_per_worker is not None and chunks_per_worker < 1):
            raise ValueError("workers/chunks must be positive")
        collection = REGISTRY if kernels is None else kernels
        self._kernels = {kernel.name: kernel for kernel in collection}
        if len(self._kernels) != len(collection):
            raise ValueError("kernel names must be unique")
        self._chunks = workers * (6 if chunks_per_worker is None else chunks_per_worker)
        self._inventory_chunks = chunks_per_worker is None
        self._lock = Lock()
        self._closed = False
        self._defer_stark_order = ContextVar("defer_stark_order", default=False)
        self._workers = workers
        self._opencl = (
            None if backend == "cpu" else OpenCLBackend(forced=backend == "opencl")
        )

    @property
    def workers(self) -> int:
        """Configured maximum host worker count, including for OpenCL pricing."""
        return self._workers

    def detect_execution_device(self) -> str:
        """Resolve this Engine's available device before evolving.

        Returns an identity in the same format as PathDiagnostics.execution_device,
        or "cpu" if this Engine is CPU-only or automatic detection fails. An
        auto Engine performs its otherwise lazy OpenCL check on this call.
        Detection does not price rows or guarantee that a dimension can run on
        the GPU. For actual execution, read the evolve result's paths instead.
        A closed Engine raises RuntimeError.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            backend = self._opencl
            return "cpu" if backend is None else backend.detect_execution_device()

    @contextmanager
    def defer_stark_order_warnings(self) -> Generator[None]:
        """Leave Stark-order reporting to a caller composing several evolves.

        Within this scope, evolve on this Engine in the caller's context still
        returns paths.stark_order_inversions but does not warn about them.
        Other warnings and contexts are unchanged. Exiting restores reporting.
        """
        token = self._defer_stark_order.set(True)
        try:
            yield
        finally:
            self._defer_stark_order.reset(token)

    @contextmanager
    def execution_session(self) -> Generator[_ExecutionSession]:
        """Internal routing seam: borrow this open Engine's execution resources.

        The caller must drain workers before leaving the scope. A closed Engine
        raises RuntimeError. The lock also serializes close and device detection.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            yield _ExecutionSession(
                self._kernels,
                self._opencl,
                self._chunks,
                self._inventory_chunks,
                self._defer_stark_order.get(),
            )

    def close(self) -> None:
        """Wait for work, release OpenCL, and reject later calls.

        Repeated calls are safe. The on-disk OpenCL build cache remains.
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._opencl is not None:
                    self._opencl.close()
                    self._opencl = None
