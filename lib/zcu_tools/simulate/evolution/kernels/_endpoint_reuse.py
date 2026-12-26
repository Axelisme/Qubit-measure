"""Evolve-local handoff of exactly repeated, independent CPU endpoints."""

from collections import Counter
from collections.abc import Callable, Generator, Hashable
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Lock
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .._envelope import envelope_identity
from ..kernel import SegmentTable, SharedApplyFailure

type _Endpoint = Future[NDArray[np.complex128]]
type _StateKey = tuple[float, Hashable, bytes]


class EndpointBatch(NamedTuple):
    """Rows to advance, with aligned preparation indices and writable densities.

    rows contains table-local row IDs. key_index selects the prepared entry
    per row. Update states in place in this order before leaving the batch.
    """

    rows: NDArray[np.int64]
    key_index: NDArray[np.int64]
    states: NDArray[np.complex128]


def _played_envelope(table: SegmentTable, row: int, tone: int) -> bytes:
    envelope = table.envelopes[table.tone_envelope[row, tone]]
    times = envelope.sample_ns
    if not len(times):
        return envelope.identity.encode("ascii")
    start = table.tone_envelope_offset_ns[row, tone]
    end = start + table.duration_ns[row]
    # Include interpolation neighbors, but not samples beyond exact knots.
    first = max(0, int(times.searchsorted(start, side="right")) - 1)
    stop = min(len(times), int(times.searchsorted(end, side="left")) + 1)
    if first == 0 and stop == len(times):
        return envelope.identity.encode("ascii")
    return envelope_identity(
        envelope.kind, envelope.samples[first:stop], times[first:stop]
    ).encode("ascii")


def endpoint_state_key(
    budget: float, state: NDArray[np.complex128], *, solver: Hashable
) -> _StateKey:
    """Key a density by exact bytes, budget and family-specific solver settings."""
    return budget, solver, state.tobytes()


def endpoint_geometry(table: SegmentTable, row: int) -> tuple[bytes, ...]:
    """Identify exact controls and the model within one evolve's ModelSource."""
    tones = slice(0, int(table.tones[row]))
    return (
        table.level[row].tobytes(),
        table.shift(row),
        table.start_ns[row].tobytes(),
        table.duration_ns[row].tobytes(),
        table.tone_port[row, tones].tobytes(),
        table.tone_frequency_ghz[row, tones].tobytes(),
        table.tone_amplitude[row, tones].tobytes(),
        table.tone_theta_rad[row, tones].tobytes(),
        table.tone_envelope_offset_ns[row, tones].tobytes(),
        *(_played_envelope(table, row, tone) for tone in range(int(table.tones[row]))),
    )


def _fail_unpublished(
    owners: dict[int, _Endpoint], rows: NDArray[np.int64], error: BaseException
) -> None:
    """Wake waiters with the producer's original batch coordinates."""
    for future in owners.values():
        if not future.done():
            failure = (
                SharedApplyFailure(int(rows[0]), str(error))
                if isinstance(error, RuntimeError)
                else error
            )
            future.set_exception(failure)


class EndpointReuse:
    """Share independent endpoints during one evolve, across batches and workers.

    Supply its complete table for the upper bound on consumers. Standalone
    calls without that inventory always play the original batch. No state
    belongs to a model preparation or to another evolve.
    """

    def __init__(self, table: SegmentTable | None) -> None:
        counts = (
            Counter(endpoint_geometry(table, i) for i in range(len(table.timeline)))
            if table is not None and len(table.timeline) > 1
            else {}
        )
        self._remaining = {key: n for key, n in counts.items() if n > 1}
        self._repeated = bool(self._remaining)
        self._results: dict[tuple[bytes, ...], dict[_StateKey, _Endpoint]] = {}
        self._lock = Lock()

    def close(self) -> None:
        """Drop input keys and endpoints after workers drain, even on failure."""
        self._results.clear()
        self._remaining.clear()

    def _claim(
        self,
        geometry: tuple[bytes, ...],
        budget: float,
        state: NDArray[np.complex128],
        *,
        solver: Hashable,
    ) -> tuple[_Endpoint | None, bool]:
        """Return a shared endpoint and whether this call must produce it."""
        with self._lock:
            remaining = self._remaining.get(geometry)
            if remaining is None:
                return None, False
            group = self._results.setdefault(geometry, {})
            key = endpoint_state_key(budget, state, solver=solver)
            if remaining == 1:
                del self._results[geometry]
                del self._remaining[geometry]
                return group.get(key), False
            self._remaining[geometry] = remaining - 1
            if key in group:
                return group[key], False
            future: _Endpoint = Future()
            group[key] = future
            return future, True

    @contextmanager
    def batch(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        key_index: NDArray[np.int64],
        states: NDArray[np.complex128],
        budget: float,
        solver_key: Callable[[int], Hashable | None],
    ) -> Generator[EndpointBatch]:
        """Yield only the rows to advance, with their aligned indices and states.

        Supply table-local row IDs, preparation indices and writable input
        densities in batch order. For each batch position, solver_key returns
        the family and all settings not fixed by the played controls, model
        and budget, or None to run the row unconditionally. Advance every
        yielded density in place before leaving the context. On success
        states contains every endpoint, including copies, in original order.

        Discard states on failure. A producer's RuntimeError reaches other
        batches as SharedApplyFailure at the first row of its original batch.
        Other exceptions propagate unchanged.
        """
        if not self._repeated:
            yield EndpointBatch(rows, key_index, states)
            return
        owners: dict[int, _Endpoint] = {}
        adopters: dict[int, _Endpoint] = {}
        try:
            for i, row in enumerate(rows):
                settings = solver_key(i)
                if settings is None:
                    continue
                shared, producer = self._claim(
                    endpoint_geometry(table, int(row)),
                    budget,
                    states[i],
                    solver=settings,
                )
                if shared is not None:
                    if producer:
                        owners[i] = shared
                    else:
                        adopters[i] = shared

            if adopters:
                keep = np.ones(len(rows), dtype=bool)
                keep[list(adopters)] = False
                working = states[keep]
                yield EndpointBatch(rows[keep], key_index[keep], working)
                states[keep] = working
            else:
                yield EndpointBatch(rows, key_index, states)
            # Publish every owned result before waiting: two workers may each
            # own a different row needed by the other worker's batch.
            for i in owners:
                owners[i].set_result(states[i].copy())
            for i in adopters:
                states[i] = adopters[i].result()
        except BaseException as error:
            _fail_unpublished(owners, rows, error)
            raise
        finally:
            # An exception traceback can keep this frame alive beyond close.
            shared = None
            owners.clear()
            adopters.clear()
