"""Successive read events retain the previous state's coherent cavity field."""

from dataclasses import replace
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from numpy.testing import assert_allclose
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity

pytestmark = pytest.mark.sim

_CALLBACK_WARNING = r"Residual field disabled.*callback"
_ROUTE_NAMES = ["conditional", "deferred raw", "decimated"]


def _batch(cavities: int, gap_ns: float) -> adc.ReadoutBatch:
    model = adc.ReadoutModel(
        "residual field",
        ("g", "e"),
        np.array([[6.0, 6.043], [6.015, 6.055]])[:, :cavities],
        6.02,
        np.array([0.012, 0.019])[:cavities],
        np.array([0.072, 0.051])[:cavities],
        np.zeros((2, 2)),
        mismatch_phase_rad=np.array([0.14, -0.2])[:cavities],
        receiver=adc.Receiver(gain=500, phase_rad=0.2, offset=np.array([1.0, -2.0])),
    )
    start = 30 + gap_ns
    events = (
        adc.ReadoutEvent(
            (adc.ReadoutPulse(4, 30, 0.8 + 0.3j, 6.025, 0.1),),
            (adc.SampleGrid(np.array([8.0, 17.0, 26.0]), 6.03),),
        ),
        adc.ReadoutEvent(
            (adc.ReadoutPulse(start, start + 29, 0.7 - 0.1j, 6.019, 0.4),),
            (adc.SampleGrid(start + np.array([2.0, 11.0, 28.0]), 6.01, -0.3),),
        ),
    )
    return adc.ReadoutBatch(model, (events,), np.array([0], dtype=np.int64))


def _second_with_initial_field(
    batch: adc.ReadoutBatch, previous: int, following: int
) -> np.ndarray:
    model = batch.model
    first, second = batch.events[0]
    end, start = first.pulses[0].end_ns, second.pulses[0].start_ns
    (grid,) = second.grids
    tail = adc.cavity_fields(model, first.pulses, np.array([end]))[0, previous]
    initial = adc.cavity_fields(
        model, (), np.array([start]), initial_field=tail, initial_time_ns=end
    )[0, previous]
    fields = adc.cavity_fields(
        model,
        second.pulses,
        grid.times_ns,
        initial_field=initial,
        initial_time_ns=start,
    )[:, following]
    vacuum = adc.cavity_fields(model, second.pulses, grid.times_ns)[:, following]
    scattering = np.sqrt(model.kappa_external_per_ns / 2) * np.exp(
        -1j * model.mismatch_phase_rad
    )
    oscillator = np.exp(
        2j
        * np.pi
        * (grid.demodulation_frequency_ghz - model.reference_frequency_ghz)
        * grid.times_ns
        - 1j * grid.phase_rad
    )
    carry = np.conj(-(fields - vacuum) @ scattering * oscillator)
    carry *= model.receiver.gain * np.exp(1j * model.receiver.phase_rad)
    # Use a tighter independent vacuum reference so solver error does not
    # dominate a small component of the total IQ.
    baseline = adc.ADC(model, rtol=1e-13, atol=1e-15).response(second.pulses, grid)
    baseline = baseline.traces[following]
    return baseline + np.column_stack((carry.real, carry.imag))


@pytest.mark.parametrize("cavities", [1, 2])
@pytest.mark.parametrize("shaped", [False, True])
def test_second_trace_observes_previous_states_residual_field(cavities, shaped):
    batch = _batch(cavities, gap_ns=7)
    if shaped:
        first, second = batch.events[0]
        pulse = replace(
            first.pulses[0],
            envelope=adc.PiecewiseLinearEnvelope(
                np.array([0.0, 6.0, 21.0]), np.array([0.3, 1.0j, 0.6 - 0.2j])
            ),
        )
        batch = replace(batch, events=((replace(first, pulses=(pulse,)), second),))
    readout = adc.ProjectionChain(np.array([[0.0, 1.0]]), (np.eye(2)[None, ::-1],))
    actual = (
        adc.sample_traces(readout, {0: batch}, reps=1, identity=SamplingIdentity(8, ()))
        .channels[0]
        .iq[0, 1]
    )
    expected = _second_with_initial_field(batch, previous=1, following=0)
    assert_allclose(actual, expected, rtol=1e-9)


def test_long_gap_has_same_trace_as_isolated_read():
    batch = _batch(2, gap_ns=4_000)
    readout = adc.ProjectionChain(np.array([[0.0, 1.0]]), (np.eye(2)[None, ::-1],))
    identity = SamplingIdentity(8, ())
    actual = adc.sample_traces(readout, {0: batch}, reps=1, identity=identity)
    isolated = replace(batch, events=((batch.events[0][1],),))
    vacuum = adc.sample_traces(
        adc.ProjectionChain(np.array([[1.0, 0.0]]), ()),
        {0: isolated},
        reps=1,
        identity=identity,
    )
    assert_allclose(actual.channels[0].iq[:, 1], vacuum.channels[0].iq[:, 0], rtol=1e-9)


@pytest.mark.parametrize("readout_kind", ["chain", "outcomes"])
def test_raw_and_integrated_second_read_match_transition_weighted_iq(readout_kind):
    batch = _batch(2, gap_ns=7)
    initial = np.array([[0.35, 0.65]])
    transition = np.array([[[0.6, 0.4], [0.15, 0.85]]])
    readout = (
        adc.ProjectionChain(initial, (transition,))
        if readout_kind == "chain"
        else adc.ProjectionReadout(initial, (np.eye(2)[None], transition))
    )
    expected_by_pair = np.array(
        [
            [_second_with_initial_field(batch, p, s).sum(axis=0) for s in range(2)]
            for p in range(2)
        ]
    )
    weights = initial[0, :, None] * transition[0]
    mean = np.einsum("ps,psi->i", weights, expected_by_pair)
    variance = np.einsum("ps,psi->i", weights, (expected_by_pair - mean) ** 2)
    reps = 16_384
    tolerance = float(5 * np.sqrt(np.max(variance) / reps) + 0.5)

    adc_model = adc.ADC(batch.model)
    channel = adc.ChannelReadout(
        0, adc_model.responses(batch), batch.content_index, batch.model.receiver
    )
    statistics = adc.PreparedStatistics(readout, (channel,), reps=reps).draw(
        seed=29, acquire_sequence=0, round_index=0
    )
    integrated = statistics.channels[0].sums[0, 1] / reps
    raw = (
        adc.PreparedRawShots(readout, {0: batch}, reps=reps)
        .bind(statistics.raw_identity)
        .materialize(reps, 0)[0][:, 0, 1]
        .mean(axis=0)
    )
    assert_allclose(integrated, mean, atol=tolerance, rtol=0)
    assert_allclose(raw, mean, atol=tolerance, rtol=0)
    assert_allclose(raw, integrated, atol=np.sqrt(2) * tolerance, rtol=0)


def _ground(batch: adc.ReadoutBatch) -> adc.ProjectionChain:
    points = len(batch.content_index)
    initial = np.tile([1.0, 0.0], (points, 1))
    identity = np.tile(np.eye(2), (points, 1, 1))
    return adc.ProjectionChain(initial, (identity,) * (len(batch.events[0]) - 1))


@pytest.mark.parametrize("route", _ROUTE_NAMES)
@pytest.mark.parametrize("short", [True, False], ids=["short gap", "long gap"])
def test_residual_photon_warning_names_point_and_previous_event(route, short):
    batch = _batch(2, gap_ns=7 if short else 4_000)
    batch = replace(batch, content_index=np.array([0, 0], dtype=np.int64))
    with catch_warnings(record=True) as seen:
        simplefilter("always")
        _prepare(batch, route)
    residual = [str(w.message) for w in seen if "Residual photons" in str(w.message)]
    if short:
        assert any(
            "point 0" in message and "event 0" in message for message in residual
        )
        assert any(
            "point 1" in message and "event 0" in message for message in residual
        )
        assert all(
            "qubit" in message and "not modeled" in message for message in residual
        )
    else:
        assert not residual


def _prepare(batch: adc.ReadoutBatch, route: str):
    identity = SamplingIdentity(11, ())
    if route == "conditional":
        return adc.ADC(batch.model).responses(replace(batch, include_traces=True))
    if route == "deferred raw":
        return adc.PreparedRawShots(_ground(batch), {0: batch}, reps=1).bind(identity)
    return adc.sample_traces(_ground(batch), {0: batch}, reps=1, identity=identity)


@pytest.mark.parametrize("route", _ROUTE_NAMES)
def test_callback_terminal_field_disables_carry_for_the_whole_batch(route):
    batch = _batch(2, gap_ns=7)
    first, second = batch.events[0]
    base = first.pulses[0]
    calls = []

    def envelope(time_ns: float) -> complex:
        calls.append(time_ns)
        return 1 - 0.02j * time_ns

    # An additional carrier and samples after both pulse ends exercise the same
    # event's pulse union and tail. Only one content needs a callback endpoint.
    mux = replace(base, end_ns=23, frequency_ghz=6.017, amplitude=0.4j)
    first = replace(
        first,
        pulses=(base, mux),
        grids=(adc.SampleGrid(np.array([8.0, 27.0, 33.0]), 6.03),),
    )
    opaque = replace(first, pulses=(replace(base, envelope=envelope), mux))
    empty = adc.ReadoutEvent((), (adc.SampleGrid(np.array([70.0, 71.0, 72.0]), 6.03),))
    batch = replace(
        batch,
        events=((first, second, empty), (opaque, second, empty)),
        content_index=np.array([0, 1], dtype=np.int64),
    )
    with pytest.warns(UserWarning, match=_CALLBACK_WARNING) as seen:
        result = _prepare(batch, route)
    assert len(seen) == 1
    if isinstance(result, adc.ADCRawShots):
        assert not calls, "the diagnostic must not evaluate the callback"

    with catch_warnings(record=True) as later:
        simplefilter("always")
        if isinstance(result, adc.ADCRawShots):
            actual = result.materialize(1, 0)[0][0]
        elif isinstance(result, adc.ConditionalSums):
            assert result.traces is not None
            actual = result.traces[:, :, 0]
        else:
            actual = result.channels[0].iq
    assert not later

    observer = adc.ADC(batch.model)
    vacuum = np.array(
        [
            [
                observer.response(event.pulses, event.grids[0]).traces[0]
                for event in events
            ]
            for events in batch.events
        ]
    )
    expected = np.rint(vacuum.sum(axis=-2)) if route == "deferred raw" else vacuum
    assert_allclose(actual, expected, atol=1e-8, rtol=1e-9)


@pytest.mark.parametrize("route", _ROUTE_NAMES)
@pytest.mark.parametrize(
    "single", [False, True], ids=["last callback", "single callback"]
)
def test_callback_without_a_later_read_does_not_warn(route, single):
    batch = _batch(1, gap_ns=7)
    first, last = batch.events[0]
    callback = replace(last.pulses[0], envelope=lambda t: 1 - 0.02j * t)
    last = replace(last, pulses=(callback,))
    batch = replace(batch, events=((last,) if single else (first, last),))
    with catch_warnings(record=True) as seen:
        simplefilter("always")
        _prepare(batch, route)
    assert not any("callback" in str(w.message) for w in seen)
