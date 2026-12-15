"""Validate numeric signals and pack the QICK buffers without averaging."""

from collections import OrderedDict
from dataclasses import dataclass
from math import prod

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import (
    AcquireRequest,
    CancellationQuery,
    ChannelStatistics,
    RoundSignals,
    RoundStatistics,
)
from zcu_tools.simulate.compilation import warmup_njit
from zcu_tools.simulate.rounding import rounded_sums

from .result import CancellableRawShots, RawShots


def materialize_shots(
    request: AcquireRequest,
    source: RawShots,
    *,
    cancel: CancellationQuery | None = None,
) -> dict[int, NDArray[np.int64]]:
    """Call an environment raw source and detach validated QICK shot arrays.

    request fixes ADC keys, loop dimensions and read counts. source owns signal,
    noise, rounding and layout. Wrong keys, dtype or shapes raise ValueError.
    Returned buffers are owned by the adapter, independent of future source calls.
    With a query, a CancellableRawShots source can raise Cancelled without data.
    Other sources use the original two-argument call.
    """
    if cancel is not None and isinstance(source, CancellableRawShots):
        raw = source.materialize_cancellable(
            request.reps, request.avg_level, cancel=cancel
        )
    else:
        raw = source.materialize(request.reps, request.avg_level)
    if set(raw) != {w.channel for w in request.readouts}:
        raise ValueError("raw ADC channels do not match request")
    detached = {}
    for window in request.readouts:
        values = raw[window.channel]
        shape = (*request.loop_dims, window.reads, 2)
        if values.dtype != np.int64 or values.shape != shape:
            raise ValueError(f"raw ADC {window.channel} requires int64 shape {shape}")
        detached[window.channel] = values.copy()
    return detached


def pack_signals(
    request: AcquireRequest, signals: RoundSignals
) -> tuple[dict[int, NDArray[np.int64]], dict[int, NDArray[np.float64]]]:
    by_channel = {signal.channel: signal.iq for signal in signals.channels}
    if len(by_channel) != len(signals.channels) or set(by_channel) != {
        w.channel for w in request.readouts
    }:
        raise ValueError("backend ADC channels do not match request")
    accumulated = {}
    decimated = {}
    for window in request.readouts:
        iq = np.asarray(by_channel[window.channel], dtype=np.float64)
        shape = (prod(request.loop_dims), window.reads, window.samples, 2)
        if iq.shape != shape or not np.all(np.isfinite(iq)):
            raise ValueError(
                f"invalid ADC {window.channel} signals: expected finite {shape}, got {iq.shape}"
            )
        sums = iq.sum(axis=-2)
        accumulated[window.channel] = rounded_sums(sums).reshape(-1, 2)
        decimated[window.channel] = iq.reshape(-1, 2).copy()
    return accumulated, decimated


@warmup_njit(
    "boolean(int64[::1], int64, int64)",
    "boolean(Array(int64, 1, 'C', readonly=True), int64, int64)",
    nogil=True,
)
def _valid_counts(counts: NDArray[np.int64], states: int, reps: int) -> bool:
    """Check nonnegative counts and int64 row totals in one C-order pass."""
    for start in range(0, counts.size, states):
        total = np.int64(0)
        for state in range(states):
            value = counts[start + state]
            if value < 0:
                return False
            # Match NumPy's int64 reduction, including wraparound on overflow.
            total += value
        if total != reps:
            return False
    return True


@warmup_njit(
    "UniTuple(boolean, 2)(float64[::1], int64)",
    "UniTuple(boolean, 2)(Array(float64, 1, 'C', readonly=True), int64)",
    nogil=True,
)
def _sums_validity(values: NDArray[np.float64], reps: int) -> tuple[bool, bool]:
    """Check finiteness and nearest-even per-shot int64 range in one pass."""
    finite = True
    representable = True
    for value in values:
        if not np.isfinite(value):
            finite = False
        rounded = np.rint(value / reps)
        if not np.isfinite(rounded) or rounded < -(2.0**63) or rounded >= 2.0**63:
            representable = False
    return finite, representable


@dataclass(frozen=True, slots=True)
class _StatisticsContent:
    conditional_shape: tuple[int, ...]
    conditional_dtype: str
    conditional_bytes: bytes
    covariance_shape: tuple[int, ...]
    covariance_dtype: str
    covariance_bytes: bytes


@dataclass(frozen=True, slots=True)
class _StatisticsLayout:
    """Fixed request correspondence; backend shapes and values remain unchecked."""

    request: AcquireRequest
    point_dims: tuple[int, ...]
    compiled_reps: bool
    channel_ids: frozenset[int]
    channel_shapes: tuple[tuple[int, tuple[int, ...]], ...]

    @classmethod
    def from_request(cls, request: AcquireRequest) -> "_StatisticsLayout":
        point_dims = tuple(
            n for axis, n in enumerate(request.loop_dims) if axis != request.avg_level
        )
        return cls(
            request,
            point_dims,
            0 < request.reps <= np.iinfo(np.int64).max,
            frozenset(w.channel for w in request.readouts),
            tuple((w.channel, (*point_dims, w.reads, 2)) for w in request.readouts),
        )


class StatisticsCopier:
    """Validate and detach compact rounds with a bounded, instance-local LRU.

    budget_bytes bounds retained certificates, including conservative Python
    container overhead. Zero disables reuse; negative budgets raise ValueError.
    Only successful conditional-sum and
    covariance checks are remembered, keyed by shape, dtype and exact bytes.
    Counts, request layout and noisy sums are checked on every copy. The owner
    must serialize calls, just as it serializes backend rounds.
    """

    def __init__(self, *, budget_bytes: int = 64 * 1024) -> None:
        if budget_bytes < 0:
            raise ValueError("statistics certificate budget must be nonnegative")
        self._budget_bytes = budget_bytes
        self._resident_bytes = 0
        self._certificates: OrderedDict[_StatisticsContent, int] = OrderedDict()
        self._layout: _StatisticsLayout | None = None

    def copy(self, request: AcquireRequest, result: RoundStatistics) -> RoundStatistics:
        """Validate request correspondence and detach every borrowed result array.

        Raise ValueError for channel/count/layout mismatches, nonfinite statistics,
        invalid covariance or per-shot means outside int64. No raw shots are drawn.
        Neither the input arrays nor previously returned copies are retained.
        """
        layout = self._layout
        if layout is None or layout.request is not request:
            layout = self._layout = _StatisticsLayout.from_request(request)
        point_dims = layout.point_dims
        counts = result.state_counts
        compiled_reps = layout.compiled_reps
        if (
            counts.ndim != len(point_dims) + 1
            or counts.shape[:-1] != point_dims
            or counts.shape[-1] < 1
            or counts.dtype != np.int64
            or (
                not _valid_counts(counts.ravel(), counts.shape[-1], request.reps)
                if compiled_reps
                else np.any(counts < 0) or np.any(counts.sum(axis=-1) != request.reps)
            )
        ):
            raise ValueError(
                "backend state_counts do not match request point layout/reps"
            )
        by_channel = {ch.channel: ch for ch in result.channels}
        if (
            len(by_channel) != len(result.channels)
            or by_channel.keys() != layout.channel_ids
        ):
            raise ValueError("backend ADC channels do not match request")
        channels = []
        for channel, shape in layout.channel_shapes:
            ch = by_channel[channel]
            conditional_shape = (*shape[:-1], counts.shape[-1], 2)
            channels.append(
                self._copy_channel(ch, channel, request.reps, shape, conditional_shape)
            )
        return RoundStatistics(counts.copy(), tuple(channels), result.raw_identity)

    def _copy_channel(
        self,
        ch: ChannelStatistics,
        expected_channel: int,
        reps: int,
        shape: tuple[int, ...],
        conditional_shape: tuple[int, ...],
    ) -> ChannelStatistics:
        """Validate one borrowed ADC channel and detach all three arrays.

        expected_channel labels errors with the request readout's ADC index;
        the returned ChannelStatistics keeps the backend's ch.channel value.
        shape is (*point_dims, reads, 2) for totals over reps; conditional_shape
        is (*point_dims, reads, categories, 2) for noiseless per-shot sums per
        read and category. Categories partition reps and need not represent
        physical shot paths. Point axes exclude the request's averaging axis;
        the category count matches the round's state_counts last axis. The final
        axis is [I, Q]. Covariance must be (2, 2). reps is the request's repetition
        count, already checked
        against each count row; it scales totals to per-shot int64 range.

        Raise ValueError for shape/nonfinite totals first, then invalid
        conditional sums/covariance, then unrepresentable per-shot totals.
        Exceptional reps/dtypes retain NumPy arithmetic and its errors. Static
        validation may reuse/update the owner's certificates, but every success
        copies all arrays without mutating or retaining borrowed/returned arrays.
        """
        if (
            ch.sums.shape != shape
            or ch.conditional_sums.shape != conditional_shape
            or ch.shot_covariance.shape != (2, 2)
        ):
            raise ValueError(
                f"invalid ADC {expected_channel} statistics shape or finite values"
            )
        # Exceptional reps/dtypes keep NumPy's original arithmetic semantics.
        compiled_reps = 0 < reps <= np.iinfo(np.int64).max
        compiled_sums = compiled_reps and ch.sums.dtype == np.float64
        finite, representable = (
            _sums_validity(ch.sums.ravel(), reps)
            if compiled_sums
            else (np.all(np.isfinite(ch.sums)), True)
        )
        if not finite:
            raise ValueError(
                f"invalid ADC {expected_channel} statistics shape or finite values"
            )
        self._validate_conditional_statistics(ch)
        # Static errors precede dynamic range errors, even on a cache miss.
        if not representable:
            raise ValueError("ADC sums must be finite and representable as int64")
        if not compiled_sums:
            rounded_sums(ch.sums / reps)
        return ChannelStatistics(
            ch.channel,
            ch.sums.copy(),
            ch.conditional_sums.copy(),
            ch.shot_covariance.copy(),
        )

    def _validate_conditional_statistics(self, ch: ChannelStatistics) -> None:
        conditional = ch.conditional_sums
        covariance = ch.shot_covariance
        # Charge keys, bytes headers, shape integers and LRU nodes conservatively.
        charge = (
            1024
            + conditional.nbytes
            + covariance.nbytes
            + 32 * (conditional.ndim + covariance.ndim)
        )
        content = None
        if charge <= self._budget_bytes:
            content = _StatisticsContent(
                conditional.shape,
                conditional.dtype.str,
                conditional.tobytes(),
                covariance.shape,
                covariance.dtype.str,
                covariance.tobytes(),
            )
            if content in self._certificates:
                self._certificates.move_to_end(content)
                return
        if not np.all(np.isfinite(conditional)) or not np.all(np.isfinite(covariance)):
            raise ValueError(
                f"invalid ADC {ch.channel} statistics shape or finite values"
            )
        if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12) or np.any(
            np.linalg.eigvalsh(covariance) < -1e-12
        ):
            raise ValueError("shot_covariance must be symmetric positive semidefinite")
        rounded_sums(conditional)
        if content is not None:
            while self._resident_bytes + charge > self._budget_bytes:
                _, evicted_charge = self._certificates.popitem(last=False)
                self._resident_bytes -= evicted_charge
            self._certificates[content] = charge
            self._resident_bytes += charge


def copy_statistics(
    request: AcquireRequest, result: RoundStatistics
) -> RoundStatistics:
    """Validate and detach a compact round without retaining validation certificates.

    Raise ValueError for channel/count/layout mismatches, nonfinite statistics,
    invalid covariance or per-shot means outside int64. No raw shots are drawn.
    """
    return StatisticsCopier(budget_bytes=0).copy(request, result)
