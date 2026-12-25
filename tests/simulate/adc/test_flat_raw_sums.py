"""Flat single-ADC chain raw: sums against every sample, and exact table reuse."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from zcu_tools.simulate import adc
from zcu_tools.simulate._reuse import ReuseStore
from zcu_tools.simulate.boundary import Cancelled, SamplingIdentity
from zcu_tools.simulate.rebuild import RebuildTrace, current_trace
from zcu_tools.simulators.preparation_cache import owned_bytes

from tests.simulate.adc._integrated import model

_IDENTITY = SamplingIdentity(52)
# Measured from this sample, every later time in these windows rounds to one value.
_DISTANT_NS = -(2.0**70)


@pytest.mark.parametrize(("capacity", "second"), [(1, "build"), (2**20, "hit")])
def test_flat_event_tables_follow_receiver_across_batches(capacity, second):
    cache = adc.EventPlanCache(max_bytes=capacity)
    owner = adc.RawPlanOwner(cache=cache)
    pulse = adc.ReadoutPulse(5.0, 65.0, 0.8 + 0.2j, 6.007)
    grid = adc.SampleGrid(np.arange(8.0, 65.0, 4.0), 6.003)
    events = tuple(
        adc.ReadoutEvent((replace(pulse, phase_rad=phase),), (grid,))
        for phase in (0.2, -0.1)
    )
    for gain, status in ((100, "build"), (100, second), (200, "build")):
        readout_model = model(receiver=adc.Receiver(gain=gain))
        chain, batches = _inputs(readout_model, events, np.array([1.0, 0, 0]))
        prepared = adc.PreparedRawShots(chain, batches, reps=2)
        expected = prepared.bind(_IDENTITY).materialize(2, 0)[0]
        trace = RebuildTrace()
        token = current_trace.set(trace)
        try:
            actual = owner.bind(prepared, _IDENTITY).materialize(2, 0)[0]
        finally:
            current_trace.reset(token)
        assert_array_equal(actual, expected)
        tables = [r for r in trace.events if r["product"] == "event_table"]
        assert [r["status"] for r in tables] == [status, status]
        if capacity == 1:
            assert cache.resident_bytes == 0
            assert sum(r["status"] == "oversized" for r in trace.events) == 2


def test_coupling_reuse_distinguishes_line_hits_and_exact_driven_inputs():
    store = ReuseStore(2**20, owned_bytes)
    identity = SamplingIdentity(61)

    def draw(line, frequency, duration):
        grid = adc.SampleGrid(np.arange(8.0, duration, 4.0), 6.003)
        pulse = adc.ReadoutPulse(5.0, 65.0, 0.8 + 0.2j, frequency)
        events = tuple(
            adc.ReadoutEvent((replace(pulse, phase_rad=phase),), (grid,))
            for phase in (0.2, -0.1)
        )
        chain, batches = _inputs(line, events, np.array([1.0, 0, 0]))
        prepared = adc.PreparedRawShots(chain, batches, reps=2)
        expected = prepared.bind(identity).materialize(2, 0)[0]
        owner = adc.RawPlanOwner(coupling_store=store)
        trace = RebuildTrace()
        token = current_trace.set(trace)
        try:
            actual = owner.bind(prepared, identity).materialize(2, 0)[0]
        finally:
            owner.retire()
            current_trace.reset(token)
        assert_array_equal(actual, expected)
        return [
            (row["status"], row.get("stage"))
            for row in trace.events
            if row["product"] == "coupling"
        ]

    cold = [("build", "solve"), ("hit", "line")]
    warm = [("hit", "shared"), ("hit", "line")]
    assert draw(model(), 6.007, 65) == cold
    assert draw(model(), 6.007, 45) == warm
    assert draw(model(), 6.008, 45) == cold
    shifted = replace(model(), reference_frequency_ghz=6.001)
    assert draw(shifted, 6.007, 45) == cold
    # The nearly undamped second mode is resonant only in the first state.
    # Its unsafe solve must keep the same fallback after a shared hit.
    resonant = replace(
        model(),
        kappa_internal_per_ns=np.array([0.04, 1e-9]),
        frequencies_ghz=np.array([[6.0, 6.007], [6.04, 6.1], [5.96, 6.1]]),
    )
    assert draw(resonant, 6.007, 45) == cold
    assert draw(resonant, 6.007, 45) == warm
    store.resize(0)
    assert draw(model(), 6.007, 45) == cold
    store.resize(1)
    assert draw(model(), 6.007, 45) == cold
    assert draw(model(), 6.007, 45) == cold


def test_coupling_lru_keeps_recent_solve_and_cancelled_draw_can_retry():
    store = ReuseStore(4096, owned_bytes)

    def draw(frequency, *, interrupt=False):
        pulse = adc.ReadoutPulse(5.0, 65.0, 0.8 + 0.2j, frequency)
        grid = adc.SampleGrid(np.array([8.0, 12.0, 17.0]), 6.003)
        event = adc.ReadoutEvent((pulse,), (grid,))
        chain, batches = _inputs(model(), (event,), np.array([1.0, 0, 0]))
        prepared = adc.PreparedRawShots(chain, batches, reps=2)
        expected = prepared.bind(_IDENTITY).materialize(2, 0)[0]
        owner = adc.RawPlanOwner(coupling_store=store)
        raw = owner.bind(prepared, _IDENTITY)
        trace = RebuildTrace()
        token = current_trace.set(trace)
        try:
            cancel = Event()
            if interrupt:
                cancel.set()
                with pytest.raises(Cancelled):
                    raw.materialize_cancellable(2, 0, cancel=cancel)
                cancel.clear()
            actual = raw.materialize_cancellable(2, 0, cancel=cancel)[0]
        finally:
            current_trace.reset(token)
            owner.retire()
        assert_array_equal(actual, expected)
        return [e.get("stage") for e in trace.events if e["product"] == "coupling"]

    assert draw(6.001) == ["solve"]
    assert draw(6.002) == ["solve"]
    # Keep the first key hot while enough distinct drives displace the second.
    for i in range(3, 19):
        assert draw(6.001) == ["shared"]
        assert draw(6.0 + i / 1000) == ["solve"]
    assert draw(6.001, interrupt=True) == ["shared"]
    assert draw(6.002) == ["solve"]


def _line(frequencies, rates, receiver):
    cavities = frequencies.shape[1]
    return adc.ReadoutModel(
        "flat-raw-sums",
        ("g", "e", "f"),
        frequencies,
        6.0,
        np.full(cavities, 0.004),
        np.full(cavities, 0.016),
        rates,
        receiver=receiver,
        mismatch_phase_rad=np.full(cavities, 0.2),
    )


def _inputs(line, events, initial):
    """Return a chain of repeated reads with no evolution between them, and its batch."""
    gaps = len(events) - 1
    chain = adc.ProjectionChain(
        initial, line.rates_per_ns, (np.zeros(()),) * gaps, (np.eye(3),) * gaps
    )
    return chain, {0: adc.ReadoutBatch(line, (events,), np.array([0]))}


def _sample_sums(chain, batches, reps):
    traces = adc.sample_traces(chain, batches, reps=reps, identity=_IDENTITY)
    return traces.channels[0].iq.sum(axis=-2)


@pytest.mark.parametrize(
    ("lookback", "samples"),
    [((), 40), ((), 3000), ((_DISTANT_NS,), 40)],
    ids=["short-window", "long-window", "distant-lookback"],
)
@pytest.mark.parametrize("cavities", ["scalar", "coupled", "coalescent"])
def test_jumped_sums_match_every_sample(cavities, lookback, samples):
    frequencies = {
        "scalar": np.array([[6.0], [6.004], [5.996]]),
        "coupled": np.array([[6.0, 6.01], [6.004, 6.01], [5.996, 6.01]]),
        # The first state's two cavity modes coalesce and have no eigenbasis.
        "coalescent": 6 + np.array([[-1, 1], [2, 1], [-1, 3]]) * 0.008 / (2 * np.pi),
    }[cavities]
    window = 2.0 * samples
    # Each shot jumps about three times, at any point of the window.
    rates = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) * 3 / window
    # The large gain keeps the sums' relative error visible in the integers.
    line = _line(frequencies, rates, adc.Receiver(gain=2.0**40, phase_rad=0.3))
    times = np.append(lookback, 10 + 2.0 * np.arange(samples))
    event = adc.ReadoutEvent(
        (adc.ReadoutPulse(0.0, window, 0.8 + 0.2j, 6.001),),
        (adc.SampleGrid(times, 6.001, 0.1),),
    )
    chain, batches = _inputs(line, (event,), np.array([0.2, 0.5, 0.3]))
    reps = 32
    expected = _sample_sums(chain, batches, reps)
    prepared = adc.PreparedRawShots(chain, batches, reps=reps)
    raw = prepared.bind(_IDENTITY).materialize(reps, 0)[0]
    assert np.unique(raw[:, 0], axis=0).shape[0] > reps // 2
    assert_allclose(raw, expected, rtol=0, atol=1e-11 * np.abs(expected).max())


def test_jumped_sums_use_each_samples_own_demodulation_phase():
    delay = float(2**52)
    # Samples arrive at T+2 and T+3 but see the field at 2 and 3 ns, after
    # likely jumps. The absolute oscillator phases lose precision before
    # subtraction, so the second phase cannot be inferred from the first.
    line = _line(
        np.array([[6.0, 6.1], [6.04, 6.1], [5.96, 6.1]]),
        np.array([[0, 1.0, 0], [0, 0, 0], [0, 0, 0]]),
        adc.Receiver(gain=10_000, time_of_flight_ns=delay),
    )
    event = adc.ReadoutEvent(
        (adc.ReadoutPulse(0, 4, 0.8 + 0.2j, 6.0),),
        (adc.SampleGrid(np.array([delay + 2, delay + 3]), 7.0, 2 * np.pi * delay),),
    )
    chain, batches = _inputs(line, (event,), np.array([0.0, 1.0, 0.0]))
    reps = 8
    expected = np.rint(_sample_sums(chain, batches, reps))
    assert np.unique(expected[:, 0], axis=0).shape[0] > 1
    prepared = adc.PreparedRawShots(chain, batches, reps=reps)
    assert_array_equal(prepared.bind(_IDENTITY).materialize(reps, 0)[0], expected)


@pytest.mark.parametrize("step", [3.0, 2.0], ids=["same-gaps", "different-gaps"])
def test_table_reuse_keeps_every_bit_of_the_sums(step):
    line = _line(
        np.array([[6.0, 6.01], [6.004, 6.01], [5.996, 6.01]]),
        np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) * 1e-3,
        # The integers carry every bit of sums beyond 2**53.
        adc.Receiver(gain=2.0**48),
    )
    # With equal gaps the two windows can share a table. With different gaps they
    # still agree on every time measured from their first sample, yet must not.
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(start, start + 3010.0, 0.8 + 0.2j, 6.0),),
            (adc.SampleGrid(np.append(_DISTANT_NS, start + ages), 6.0),),
        )
        for start, ages in (
            (0.0, 3.0 * np.arange(1000)),
            (8192.0, step * np.arange(1000)),
        )
    )
    chain, batches = _inputs(line, events, np.array([0.2, 0.5, 0.3]))
    reps = 32
    prepared = adc.PreparedRawShots(chain, batches, reps=reps)
    expected = prepared.bind(_IDENTITY).materialize(reps, 0)[0]
    assert np.abs(expected).max() > 2**53
    cache = adc.EventPlanCache(max_bytes=2**24)
    # No shared cache, then a cold and a warm one.
    for shared in (None, cache, cache):
        owner = adc.RawPlanOwner(cache=shared)
        raw = owner.bind(prepared, _IDENTITY).materialize(reps, 0)[0]
        assert_array_equal(raw, expected)
