"""Per-evolve execution and centrally coordinated process-wide native limits."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from joblib import Parallel
from threadpoolctl import threadpool_limits

if TYPE_CHECKING:
    from ._dispatch_plan import Dispatch

_T = TypeVar("_T")


class _Serial:
    def __call__(
        self,
        jobs: Iterable[tuple[Callable[..., _T], tuple[Any, ...], dict[str, Any]]],
    ) -> list[_T]:
        return [function(*args, **kwargs) for function, args, kwargs in jobs]


Executor = Parallel | _Serial


@contextmanager
def execution_pool(workers: int) -> Generator[Executor]:
    """Avoid creating joblib resources when the evolve cannot use parallelism."""
    if workers == 1:
        yield _Serial()
    else:
        with Parallel(n_jobs=workers, backend="threading") as pool:
            yield pool


def timeline_layout(
    dispatch: Dispatch, count: int, workers: int, fallback: int
) -> tuple[int, bool]:
    """Batch short gate inventories without changing preparation parallelism.

    Calibration used 21-depth, 20-seed IRB at integer, 0.48 and half flux:
    roughly 180 rows/timeline, half gate and half t4, with at most 1% Sambe.
    One timeline chunk/worker cut apply calls by 50--80%. Flux scans had
    about three rows/timeline and lost up to 4%, so keep six chunks there.
    Require at least 64 rows/timeline and 95% cheap matrix-action rows:
    prebuilt single-/multi-tone gates or analytic no-drive propagation.
    These families have low per-apply overhead regardless of gate duration;
    ordinary RWA and direct integration do not belong to this group.
    The 64/95% margins admit half-depth and minor Sambe tails, not short
    scans or integrator-heavy inventories. Require multiple timelines per
    worker. These thresholds select scheduling, not numerical admission.
    Long fully classified shaped/static inventories use the same row and
    timeline thresholds, without the cheap-gate fraction. Their local static
    maps stay chunk-local so ready shaped rows can form independent waves.
    The full classified inventory is fixed before any worker starts; no
    resident state, prepare outcome or execution order enters this choice.
    """
    names = dispatch.names
    if count < 2 * workers or len(names) < 64 * count:
        return fallback, False
    deferred = dispatch.deferred
    if (
        np.any(names == "t4")
        and np.any(names == "shaped_sambe")
        and np.all(np.isin(names, ("t4", "shaped_sambe")))
        and (deferred is None or not np.any(deferred))
    ):
        # Keep each complete static key once per chunk without serializing
        # otherwise shared shaped playback.
        return workers, True
    cheap = np.isin(names, ("t4", "single_tone_gate", "multitone_gate"))
    if np.count_nonzero(cheap) < 0.95 * len(names):
        return fallback, False
    return workers, False


class _NativeLimit:
    """First evolve sets BLAS=1; the last restores the caller's native state.

    Threadpoolctl modifies process-global state. Keep entry/exit transitions under
    one lock, but release it while evolves work so independent engines can overlap.
    This coordinates evolution calls, not external threadpoolctl users: callers
    must not independently change native limits while evolution is active.
    """

    def __init__(self) -> None:
        self.lock = Lock()
        self.active = 0
        self.limiter: threadpool_limits | None = None

    @contextmanager
    def acquire(self) -> Generator[None]:
        with self.lock:
            if self.active == 0:
                self.limiter = threadpool_limits(limits=1, user_api="blas")
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1
                if self.active == 0 and self.limiter is not None:
                    self.limiter.restore_original_limits()
                    self.limiter = None


native_limit = _NativeLimit()
