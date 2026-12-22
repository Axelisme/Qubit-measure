"""Deferred ADC shots: physical paths, independent means and QICK layouts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity
from zcu_tools.simulate.evolution import Cancelled


def model(rates=None, *, receiver=None):
    return adc.ReadoutModel(
        "integrated-paths",
        ("g", "e", "f"),
        np.array([[6.0, 6.1], [6.04, 6.1], [5.96, 6.1]]),
        6.0,
        np.array([0.04, 0.02]),
        np.array([0.16, 0.0]),
        np.zeros((3, 3)) if rates is None else rates,
        receiver=adc.Receiver(gain=100) if receiver is None else receiver,
    )


def batch(readout_model, *, shaped=False):
    envelope = (
        adc.PiecewiseLinearEnvelope(
            np.array([0, 15, 40.0]), np.array([0, 1 + 0.2j, 0.4], complex)
        )
        if shaped
        else None
    )
    pulse = adc.ReadoutPulse(5, 65, 0.8 + 0.2j, 6.007, 0.2, envelope)
    grids = (
        adc.SampleGrid(np.arange(-5, 86, 2, dtype=float), 6.003, 0.1),
        adc.SampleGrid(np.array([-5, 5, 10, 25, 45, 65, 85.0]), 6.003, 0.1),
    )
    return adc.ReadoutBatch(
        readout_model,
        ((adc.ReadoutEvent((pulse,), grids),),),
        np.array([0], dtype=np.int64),
    )


def prepare(populations, batches, *, reps):
    # Assert the new public capability at the existing ADC package seam, so a
    # missing implementation is a behaviour failure rather than an import error.
    factory = getattr(adc, "PreparedRawShots", None)
    assert factory is not None, "ADC must prepare deferred physical raw shots"
    return factory(adc.ProjectionReadout.unprojected(populations), batches, reps=reps)


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("avg_level", [0, 1, 2])
def test_zero_jump_raw_preserves_receivers_windows_and_loop_layout(shaped, avg_level):
    receiver = adc.Receiver(
        gain=17, phase_rad=0.3, offset=np.array([0.2, -0.4]), time_of_flight_ns=2.5
    )
    readout_model = replace(
        model(receiver=receiver), mismatch_phase_rad=np.array([0.6, 0.0])
    )
    content = batch(readout_model, shaped=shaped)
    content = replace(content, content_index=np.zeros(6, dtype=np.int64))
    populations = np.zeros((2, 3, 3))
    populations[..., 1] = 1
    prepared = prepare(populations, {3: content}, reps=7)
    source = prepared.bind(SamplingIdentity(17, (2, 3, 1)))
    raw = source.materialize(7, avg_level)[3]
    expected = adc.ADC(readout_model).responses(content).sums[0, :, 1]
    flat = np.moveaxis(raw, avg_level, 2)
    assert raw.dtype == np.int64
    assert flat.shape == (2, 3, 7, 2, 2)
    assert_array_equal(flat, np.broadcast_to(np.rint(expected), flat.shape))
    raw[...] = -999
    assert_array_equal(
        source.materialize(7, avg_level)[3],
        np.moveaxis(np.broadcast_to(np.rint(expected), flat.shape), 2, avg_level),
    )


@pytest.mark.parametrize(
    "rates",
    [
        np.array([[0, 0.025, 0], [0, 0, 0], [0, 0, 0]]),
        np.array([[0, 0.05, 0], [0, 0, 0.05], [0, 0, 0]]),
        np.array([[0, 0.2, 0.1], [0.1, 0, 0.2], [0.2, 0.1, 0]]),
    ],
    ids=["single-jump", "cascade", "many-jumps"],
)
@pytest.mark.parametrize("shaped", [False, True])
def test_integrated_shots_form_bridge_and_match_conditional_expectation(rates, shaped):
    readout_model = model(rates)
    content = batch(readout_model, shaped=shaped)
    populations = (
        np.array([0.0, 1.0, 0.0])
        if not rates[:, 2].any()
        else np.array([0.0, 0.0, 1.0])
    )
    source = prepare(populations, {0: content}, reps=1600).bind(SamplingIdentity(52))
    raw = source.materialize(1600, 0)[0]
    expected = (
        adc.ADC(readout_model).responses(content).sums[0, :, populations.argmax()]
    )
    error = np.abs(raw.mean(axis=0) - expected)
    stderr = raw.std(axis=0) / np.sqrt(len(raw))
    assert np.all(error <= 6 * stderr + 0.51)
    # A pure initial state used to produce one conditional centre. Physical
    # paths have a bridge, including repeated transitions beyond two jumps.
    assert np.unique(raw[:, 0], axis=0).shape[0] > 150
    assert raw[:, 0].var(axis=0).sum() > 10000
    assert_array_equal(source.materialize(1600, 0)[0], raw)


@pytest.mark.parametrize("mux", [False, True], ids=["single-tone", "overlapping-tones"])
def test_irregular_raw_sums_match_same_multijump_traces(mux: bool) -> None:
    rates = np.array([[0, 0.09, 0], [0, 0, 0.15], [0, 0, 0]])
    readout_model = replace(
        model(rates, receiver=adc.Receiver(gain=10_000, phase_rad=0.4)),
        kappa_external_per_ns=np.array([0.045, 0.03]),
        mismatch_phase_rad=np.array([0.2, -0.3]),
    )
    pulses = (adc.ReadoutPulse(0, 48, 0.8 + 0.2j, 6.007),)
    if mux:
        pulses += (adc.ReadoutPulse(5, 39, 0.3 - 0.4j, 6.023),)
    grid = adc.SampleGrid(np.array([-2, 1, 9, 14, 22, 27, 36, 49, 57.0]), 6.003)
    content = adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent(pulses, (grid,)),),), np.array([0])
    )
    readout = adc.ProjectionReadout.unprojected(np.array([0.0, 0.0, 1.0]))
    batches = {0: content}
    reps = 64
    identity = SamplingIdentity(52)
    prepared = adc.PreparedRawShots(readout, batches, reps=reps)
    owner = adc.RawPlanOwner()
    traces = adc.sample_traces(readout, batches, reps=reps, identity=identity)
    expected = np.rint(traces.channels[0].iq.sum(axis=-2))
    raw = owner.bind(prepared, identity).materialize(reps, 0)[0]
    assert np.unique(expected[:, 0], axis=0).shape[0] > reps // 2
    assert raw.dtype == np.int64
    assert_array_equal(raw, expected)
    assert_array_equal(owner.bind(prepared, identity).materialize(reps, 0)[0], raw)
    owner.retire()
    assert_array_equal(prepared.bind(identity).materialize(reps, 0)[0], raw)


@pytest.mark.parametrize("mux", [False, True])
def test_receivers_share_full_paths_and_windows_with_independent_noise(mux):
    rates = np.array([[0, 0.12, 0.04], [0.06, 0, 0.1], [0.09, 0.03, 0]])
    content = batch(model(rates), shaped=mux)
    pulse = content.events[0][0].pulses[0]
    if mux:
        content = replace(
            content,
            events=(
                (
                    replace(
                        content.events[0][0],
                        pulses=(
                            pulse,
                            replace(pulse, start_ns=15, frequency_ghz=6.021),
                        ),
                    ),
                ),
            ),
        )
    grid = content.events[0][0].grids[0]
    content = replace(
        content,
        events=((replace(content.events[0][0], grids=(grid, grid)),),),
    )
    shifted = replace(
        content,
        model=replace(
            content.model, receiver=adc.Receiver(gain=100, offset=np.array([3.0, -2.0]))
        ),
    )
    noisy = replace(
        content,
        model=replace(
            content.model,
            receiver=adc.Receiver(gain=100, noise_covariance=np.eye(2) * 4),
        ),
    )
    source = prepare(
        np.array([0.0, 0.0, 1.0]),
        {7: content, 2: shifted, 5: noisy, 9: noisy},
        reps=500,
    ).bind(SamplingIdentity(61))
    raw = source.materialize(500, 0)
    assert list(raw) == [7, 2, 5, 9]
    assert raw[7][:, 0].var(axis=0).sum() > 10000
    assert_array_equal(raw[7][:, 0], raw[7][:, 1])
    assert_array_equal(
        raw[2] - raw[7],
        np.broadcast_to(len(grid.times_ns) * np.array([3, -2]), raw[7].shape),
    )
    residual_a = (raw[5] - raw[7]).reshape(500, -1)
    residual_b = (raw[9] - raw[7]).reshape(500, -1)
    assert_allclose(residual_a.var(axis=0), len(grid.times_ns) * 4, rtol=0.22)
    assert np.max(np.abs(np.corrcoef(residual_a.T, residual_b.T)[:4, 4:])) < 0.16
    expected = adc.ADC(content.model).responses(content).sums[0, :, 2]
    assert np.all(
        np.abs(raw[7].mean(axis=0) - expected)
        < 6 * raw[7].std(axis=0) / np.sqrt(500) + 0.51
    )
    assert_array_equal(source.materialize(500, 0)[7], raw[7])


def test_mux_carriers_superpose_on_the_same_jumping_cavity():
    content = batch(model(np.array([[0, 0.1, 0.03], [0.05, 0, 0.08], [0.02, 0.04, 0]])))
    first = content.events[0][0].pulses[0]
    second = replace(first, start_ns=15, frequency_ghz=6.023, amplitude=0.3 - 0.4j)
    mux = replace(
        content,
        events=((replace(content.events[0][0], pulses=(first, second)),),),
    )
    # The silent first pulse preserves the population origin for the later tone.
    later = replace(
        content,
        events=(
            (
                replace(
                    content.events[0][0], pulses=(replace(first, amplitude=0), second)
                ),
            ),
        ),
    )
    raw = (
        prepare(np.array([0.0, 0.0, 1.0]), {0: mux, 1: content, 2: later}, reps=120)
        .bind(SamplingIdentity(4))
        .materialize(120, 0)
    )
    assert np.unique(raw[0][:, 0], axis=0).shape[0] > 100
    assert_allclose(raw[0], raw[1] + raw[2], atol=1)


def test_deferred_raw_does_not_change_statistics_stream_or_retain_noisy_results():
    content = batch(model(np.array([[0, 0.025, 0], [0, 0, 0.04], [0, 0, 0]])))
    content = replace(
        content,
        events=(
            (
                replace(
                    content.events[0][0],
                    grids=(
                        content.events[0][0].grids[0],
                        content.events[0][0].grids[0],
                    ),
                ),
            ),
        ),
    )
    conditional = adc.ADC(content.model).responses(content)
    channel = adc.ChannelReadout(
        0, conditional, np.array(0, dtype=np.int64), content.model.receiver
    )
    probabilities = np.array([0.1, 0.2, 0.7])
    sampler = adc.PreparedStatistics(
        adc.ProjectionReadout.unprojected(probabilities), (channel,), reps=13
    )
    prepared = prepare(probabilities, {0: content}, reps=13)
    arguments = dict(seed=12, acquire_sequence=2, round_index=3)
    before = sampler.draw(**arguments)
    first = prepared.bind(before.raw_identity).materialize(13, 0)[0]
    sampler.draw(seed=12, acquire_sequence=2, round_index=4)
    after = sampler.draw(**arguments)
    assert_array_equal(before.state_counts, after.state_counts)
    assert_array_equal(before.channels[0].sums, after.channels[0].sums)
    source = prepared.bind(after.raw_identity)
    assert (
        source.materialize_cancellable(13, 0, cancel=Event())[0].tobytes()
        == first.tobytes()
    )
    assert not np.array_equal(
        prepared.bind(SamplingIdentity(13)).materialize(13, 0)[0], first
    )


def test_raw_rounds_reuse_noiseless_setup_only_in_the_active_batch():
    calls = 0

    def envelope(_ns: float) -> complex:
        nonlocal calls
        calls += 1
        return 1.0 + 0j

    content = batch(model(receiver=adc.Receiver(noise_covariance=np.eye(2) * 4)))
    (event,) = content.events[0]
    (pulse,) = event.pulses
    event = replace(event, pulses=(replace(pulse, envelope=envelope),))
    content = replace(content, events=((event,),))
    chain = _fixed_chain(np.array([0.1, 0.2, 0.7]), content)
    prepared = adc.PreparedRawShots(chain, {0: content}, reps=5)
    round_1 = SamplingIdentity(12, (3, 0, 1))
    round_2 = SamplingIdentity(12, (3, 1, 1))
    owner = adc.RawPlanOwner()
    assert calls == 0
    owner.bind(prepared, round_1)
    source = owner.bind(prepared, round_1)
    assert calls == 0, "binding without taking raw ran envelope setup"
    first = source.materialize(5, 0)[0]
    del source
    setup_calls = calls
    assert setup_calls > 0
    second = owner.bind(prepared, round_2).materialize(5, 0)[0]
    # With no CTMC jumps, the opaque envelope is only needed for noiseless setup.
    assert calls == setup_calls, "a later round repeated noiseless envelope setup"
    assert not np.array_equal(first, second)

    shifted = replace(event, pulses=(replace(event.pulses[0], amplitude=0.4j),))
    changed = replace(content, events=((shifted,),))
    new_prepared = adc.PreparedRawShots(chain, {0: changed}, reps=5)
    different = owner.bind(new_prepared, round_2).materialize(5, 0)[0]
    assert calls > setup_calls
    assert not np.array_equal(second, different)

    after_b = calls
    replay = owner.bind(prepared, round_1).materialize(5, 0)[0]
    assert calls > after_b, "returning to A revived the retired generation"
    assert_array_equal(replay, first)

    # The original bind is always cold, even while the same batch has a memo.
    after_replay = calls
    assert_array_equal(prepared.bind(round_2).materialize(5, 0)[0], second)
    assert calls > after_replay


@pytest.mark.parametrize("cavities", [1, 2], ids=["scalar-mode", "coupled-modes"])
@pytest.mark.parametrize("secondary_noise", [0.0, 4.0])
def test_flat_chain_raw_preserves_seeded_shots_with_or_without_a_second_adc(
    cavities, secondary_noise
):
    rates = np.array([[0, 0.045, 0.02], [0.03, 0, 0.05], [0.02, 0.06, 0]])
    receiver = adc.Receiver(
        gain=327,
        phase_rad=0.4,
        offset=np.array([0.21, -0.17]),
        time_of_flight_ns=1.5,
        noise_covariance=np.array([[4.0, 1.5], [1.5, 3.0]]),
    )
    content = batch(model(rates, receiver=receiver))
    content = replace(
        content,
        model=replace(
            content.model,
            frequencies_ghz=content.model.frequencies_ghz[:, :cavities],
            kappa_internal_per_ns=np.array([0.015, 0.02])[:cavities],
            kappa_external_per_ns=np.array([0.036, 0.027])[:cavities],
            mismatch_phase_rad=np.array([0.2, -0.3])[:cavities],
        ),
    )
    (event,) = content.events[0]
    (pulse,) = event.pulses
    uniform, irregular = event.grids
    # Contents sort as point 1, then points 0 and 2. Both events have a flat
    # drive, but use different sample counts, lookback and ringdown coordinates.
    content = replace(
        content,
        events=(
            (replace(event, grids=(uniform,)), replace(event, grids=(irregular,))),
            (
                replace(
                    event, pulses=(replace(pulse, phase_rad=-0.5),), grids=(uniform,)
                ),
                replace(
                    event, pulses=(replace(pulse, start_ns=9.0),), grids=(irregular,)
                ),
            ),
        ),
        content_index=np.array([1, 0, 1]),
        output_order=np.array([[1, 0], [0, 1]]),
    )
    initial = np.array([[0.1, 0.7, 0.2], [0.2, 0.3, 0.5], [0.7, 0.2, 0.1]])
    transition = np.broadcast_to(
        np.array([[0.0, 0.2, 0.8], [0.9, 0.1, 0.0], [0.1, 0.8, 0.1]]),
        (3, 3, 3),
    )
    readout = _fixed_chain(initial, content, (transition,))
    reps = 64
    # A new observer of the same paths must not change the original ADC's
    # noise, even if the new ADC is declared first and also draws noise.
    extra = replace(
        content,
        model=replace(
            content.model,
            receiver=replace(receiver, noise_covariance=np.eye(2) * secondary_noise),
        ),
    )
    one = adc.PreparedRawShots(readout, {3: content}, reps=reps)
    two = adc.PreparedRawShots(readout, {7: extra, 3: content}, reps=reps)
    owner = adc.RawPlanOwner()
    for round_index in (0, 1):
        identity = SamplingIdentity(931, (3, round_index, 1))
        expected = two.bind(identity).materialize(reps, 1)[3]
        raw = owner.bind(one, identity).materialize(reps, 1)[3]
        assert_array_equal(raw, expected)


def _fixed_chain(initial, batch, transitions=()):
    return adc.ProjectionChain(
        initial,
        batch.model.rates_per_ns,
        tuple(np.zeros(initial.shape[:-1]) for _ in transitions),
        transitions,
    )


def test_jumped_shots_keep_their_own_demodulation_and_elapsed_times():
    rates = np.array([[0, 0.03, 0.01], [0.03, 0, 0.02], [0.01, 0.02, 0]])
    line = replace(model(rates), kappa_external_per_ns=np.array([0.04, 0.03]))
    # The first two windows have equal elapsed times but different absolute
    # phases. The last two have the same oscillator but different spacing.
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(start, start + 60, 0.8 + 0.2j, 6.0),),
            (adc.SampleGrid(start + np.array(ages), demod),),
        )
        for start, ages, demod in (
            (0.0, (8.0, 17.0, 50.0), 6.003),
            (128.0, (8.0, 17.0, 50.0), 6.003),
            (256.0, (8.0, 17.0, 50.0), 6.0),
            (384.0, (8.0, 34.0, 50.0), 6.0),
        )
    )
    content = adc.ReadoutBatch(line, (events,), np.array([0]))
    chain = _fixed_chain(np.array([0.2, 0.7, 0.1]), content, (np.eye(3),) * 3)
    identity = SamplingIdentity(931)
    one = adc.PreparedRawShots(chain, {0: content}, reps=32)
    # The second ADC observes the same paths through the general sums.
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=32)
    expected = two.bind(identity).materialize(32, 0)[0]
    actual = adc.RawPlanOwner().bind(one, identity).materialize(32, 0)[0]
    assert_array_equal(actual, expected)


def test_flat_raw_preserves_seeded_iq_in_a_late_sample_window():
    # The chain can jump from f to e to g before or within the sample window.
    rates = np.array([[0, 0.003, 0], [0, 0, 0.002], [0, 0, 0]])
    readout_model = replace(
        model(rates, receiver=adc.Receiver(gain=327)),
        kappa_internal_per_ns=np.array([0.002, 0.002]),
        kappa_external_per_ns=np.array([0.006, 0.006]),
    )
    pulse = adc.ReadoutPulse(0, 1500, 0.8 + 0.2j, 6.0)
    grid = adc.SampleGrid(np.arange(711.0, 1698.0, 2.0), 6.0, 0.2)
    content = adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent((pulse,), (grid,)),),), np.array([0])
    )
    chain = _fixed_chain(np.array([0.0, 0.0, 1.0]), content)
    identity = SamplingIdentity(52)
    reps = 24
    one = adc.PreparedRawShots(chain, {0: content}, reps=reps)
    # The noiseless second ADC changes the observer, not the paths.
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=reps)
    expected = two.bind(identity).materialize(reps, 0)[0]
    assert np.unique(expected[:, 0], axis=0).shape[0] > 1
    assert_array_equal(one.bind(identity).materialize(reps, 0)[0], expected)


def test_flat_raw_preserves_seeded_iq_with_large_cancelling_demodulation_phase():
    delay = float(2**52)
    receiver = adc.Receiver(gain=10_000, time_of_flight_ns=delay)
    rates = np.array([[0, 1.0, 0], [0, 0, 0], [0, 0, 0]])
    readout_model = model(rates, receiver=receiver)
    pulse = adc.ReadoutPulse(0, 4, 0.8 + 0.2j, 6.0)
    # Samples arrive at T+2 and T+3 but see the field at 2 and 3 ns, after
    # likely jumps. The absolute oscillator phases lose precision before
    # subtraction, even though their reduced arguments are small.
    grid = adc.SampleGrid(np.array([delay + 2, delay + 3]), 7.0, 2 * np.pi * delay)
    content = adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent((pulse,), (grid,)),),), np.array([0])
    )
    chain = _fixed_chain(np.array([0.0, 1.0, 0.0]), content)
    identity = SamplingIdentity(52)
    reps = 8
    one = adc.PreparedRawShots(chain, {0: content}, reps=reps)
    # A second noiseless observer preserves the CTMC draws and uses general sums.
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=reps)
    expected = two.bind(identity).materialize(reps, 0)[0]
    assert np.unique(expected[:, 0], axis=0).shape[0] > 1
    assert_array_equal(one.bind(identity).materialize(reps, 0)[0], expected)


def test_flat_raw_preserves_nearest_even_rounding_at_a_jumped_shot_boundary():
    rates = np.array([[0, 0.09, 0], [0, 0, 0.15], [0, 0, 0]])
    original = batch(
        replace(model(rates), kappa_external_per_ns=np.array([0.04, 0.03]))
    )
    (event,) = original.events[0]
    grid = event.grids[1]
    content = replace(original, events=((replace(event, grids=(grid,)),),))
    chain = _fixed_chain(np.array([0.0, 0.0, 1.0]), content)
    identity = SamplingIdentity(52)
    reps = 8
    traces = adc.sample_traces(chain, {0: content}, reps=reps, identity=identity)
    first_iq = traces.channels[0].iq[0, 0].sum(axis=0)
    # Move the seeded shot to a rounding boundary without changing the path.
    # Use both sides of the boundary because the trace and sum addition orders differ.
    boundary = np.floor(first_iq) + 0.5
    for shift in (-1e-12, 0.0, 1e-12):
        offset = (boundary + shift - first_iq) / len(grid.times_ns)
        shifted = replace(
            content,
            model=replace(
                content.model, receiver=replace(content.model.receiver, offset=offset)
            ),
        )
        one = adc.PreparedRawShots(chain, {0: shifted}, reps=reps)
        two = adc.PreparedRawShots(chain, {0: shifted, 1: shifted}, reps=reps)
        actual = one.bind(identity).materialize(reps, 0)[0]
        assert_array_equal(actual, two.bind(identity).materialize(reps, 0)[0])


@pytest.mark.parametrize("cavities", [1, 2], ids=["scalar-mode", "coupled-modes"])
def test_flat_raw_preserves_no_jump_iq_at_half_integer_boundaries(cavities):
    readout_model = model(receiver=adc.Receiver(gain=327, phase_rad=0.4))
    readout_model = replace(
        readout_model,
        frequencies_ghz=readout_model.frequencies_ghz[:, :cavities],
        kappa_internal_per_ns=np.array([0.015, 0.02])[:cavities],
        kappa_external_per_ns=np.array([0.036, 0.027])[:cavities],
        mismatch_phase_rad=np.array([0.2, -0.3])[:cavities],
    )
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(origin + 5, origin + 65, 0.8 + 0.2j, 6.007, 0.2),),
            (adc.SampleGrid(np.array([origin + 17.375]), 6.003, 0.1),),
        )
        for origin in (0.0, 4e5)
    )
    content = adc.ReadoutBatch(readout_model, (events,), np.array([0]))
    chain = _fixed_chain(np.array([0.0, 1.0, 0.0]), content, (np.eye(3),))
    identity = SamplingIdentity(52)
    # Equal emitted ages do not imply equal demodulation phases. Center the
    # second event's noiseless shot at the boundary in its own absolute frame.
    center = adc.sample_traces(chain, {0: content}, reps=1, identity=identity)
    iq = center.channels[0].iq[0, 1, 0]
    boundary = np.floor(iq) + 0.5
    for delta in (-1e-12, 0.0, 1e-12):
        receiver = replace(readout_model.receiver, offset=boundary + delta - iq)
        shifted = replace(content, model=replace(readout_model, receiver=receiver))
        one = adc.PreparedRawShots(chain, {0: shifted}, reps=1)
        # A second observer uses the general raw sum without changing the paths.
        two = adc.PreparedRawShots(chain, {0: shifted, 1: shifted}, reps=1)
        expected = two.bind(identity).materialize(1, 0)[0]
        actual = adc.RawPlanOwner().bind(one, identity).materialize(1, 0)[0]
        assert_array_equal(actual, expected)
        assert_array_equal(expected[0, 1], np.rint(boundary + delta))


def test_flat_raw_preserves_iq_for_distinct_drives_and_partly_shared_ages():
    readout_model = replace(
        model(receiver=adc.Receiver(gain=4096)),
        kappa_external_per_ns=np.array([0.036, 0.027]),
    )
    events = tuple(
        adc.ReadoutEvent(
            (adc.ReadoutPulse(origin, origin + 50.0, amplitude, frequency, phase),),
            (adc.SampleGrid(origin + np.array(ages), 6.003, 0.1),),
        )
        for origin, amplitude, frequency, phase, ages in (
            (0.0, 0.8 + 0.2j, 6.007, 0.2, (8.0, 12.0, 17.0)),
            (100.0, 0.8 + 0.2j, 6.007, 0.2, (6.0, 12.0, 18.0)),
            (200.0, 0.8 + 0.2j, 6.037, 0.2, (6.0, 12.0, 18.0)),
            (300.0, 0.3 + 0.5j, 6.037, -0.4, (6.0, 12.0, 18.0)),
        )
    )
    content = adc.ReadoutBatch(readout_model, (events,), np.array([0]))
    chain = _fixed_chain(np.array([0.0, 1.0, 0.0]), content, (np.eye(3),) * 3)
    identity = SamplingIdentity(52)
    one = adc.PreparedRawShots(chain, {0: content}, reps=3)
    # A second noiseless ADC leaves the paths unchanged and uses general sums.
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=3)
    expected = two.bind(identity).materialize(3, 0)[0]
    actual = adc.RawPlanOwner().bind(one, identity).materialize(3, 0)[0]
    assert_array_equal(actual, expected)


def test_flat_raw_materializes_receiver_with_extended_precision_gain():
    readout_model = replace(
        model(receiver=replace(adc.Receiver(), gain=np.longdouble(327))),
        frequencies_ghz=np.array([[6.0], [6.04], [5.96]]),
        kappa_internal_per_ns=np.array([0.015]),
        kappa_external_per_ns=np.array([0.036]),
        mismatch_phase_rad=np.array([0.2]),
    )
    pulse = adc.ReadoutPulse(0.0, 50.0, 0.8 + 0.2j, 6.007, 0.2)
    grid = adc.SampleGrid(np.arange(10.0, 40.0, 2.0), 6.003, 0.1)
    content = adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent((pulse,), (grid,)),),), np.array([0])
    )
    chain = _fixed_chain(np.array([0.0, 1.0, 0.0]), content)
    identity = SamplingIdentity(52)
    one = adc.PreparedRawShots(chain, {0: content}, reps=3)
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=3)
    expected = two.bind(identity).materialize(3, 0)[0]
    actual = adc.RawPlanOwner().bind(one, identity).materialize(3, 0)[0]
    assert_array_equal(actual, expected)


def test_flat_raw_does_not_invert_rates_of_unvisited_states():
    readout_model = adc.ReadoutModel(
        "rare-outgoing-transition",
        ("g", "e"),
        np.array([[6.0], [6.04]]),
        6.0,
        np.array([0.015]),
        np.array([0.036]),
        np.array([[0, 1e-320], [0, 0]]),
        receiver=adc.Receiver(gain=327),
        mismatch_phase_rad=np.array([0.2]),
    )
    pulse = adc.ReadoutPulse(0.0, 50.0, 0.8 + 0.2j, 6.007, 0.2)
    grid = adc.SampleGrid(np.arange(10.0, 40.0, 2.0), 6.003, 0.1)
    content = adc.ReadoutBatch(
        readout_model, ((adc.ReadoutEvent((pulse,), (grid,)),),), np.array([0])
    )
    chain = _fixed_chain(np.array([1.0, 0.0]), content)
    identity = SamplingIdentity(52)
    one = adc.PreparedRawShots(chain, {0: content}, reps=3)
    two = adc.PreparedRawShots(chain, {0: content, 1: content}, reps=3)
    with np.errstate(over="raise"):
        expected = two.bind(identity).materialize(3, 0)[0]
        actual = adc.RawPlanOwner().bind(one, identity).materialize(3, 0)[0]
    assert_array_equal(actual, expected)


def test_custom_grid_keeps_its_demodulation_after_standard_grid_warms_cache():
    class ShiftedGrid(adc.SampleGrid):
        def detuning_ghz(self, reference_frequency_ghz: float) -> float:
            return super().detuning_ghz(reference_frequency_ghz) + 0.02

    content = batch(model())
    (event,) = content.events[0]
    grid = event.grids[0]
    shifted = ShiftedGrid(
        grid.times_ns, grid.demodulation_frequency_ghz, grid.phase_rad
    )
    readout = adc.ProjectionReadout(np.ones(1), (np.array([[1.0, 0.0, 0.0]]),))
    identity = SamplingIdentity(17)
    cache = adc.EventPlanCache(max_bytes=2**20)

    def shots(receiver, shared):
        changed = replace(event, grids=(receiver,))
        prepared = adc.PreparedRawShots(
            readout, {0: replace(content, events=((changed,),))}, reps=4
        )
        owner = adc.RawPlanOwner(cache=shared)
        return owner.bind(prepared, identity).materialize(4, 0)[0]

    standard = shots(grid, cache)
    expected = shots(shifted, None)
    assert not np.array_equal(standard, expected)
    assert_array_equal(shots(shifted, cache), expected)


def test_shared_event_tables_follow_inputs_not_sampling_identity(monkeypatch):
    calls = 0
    incident = adc.ReadoutPulse.incident

    def observed(pulse, time_ns, reference_frequency_ghz):
        nonlocal calls
        calls += 1
        return incident(pulse, time_ns, reference_frequency_ghz)

    # Identical raw output cannot distinguish table reuse from a rebuild.
    monkeypatch.setattr(adc.ReadoutPulse, "incident", observed)
    cache = adc.EventPlanCache(max_bytes=2**20)
    content = batch(model())
    (event,) = content.events[0]
    (pulse,) = event.pulses
    readout = adc.ProjectionReadout(np.ones(1), (np.array([[1.0, 0.0, 0.0]]),))

    def draw(phase, seed):
        nonlocal calls
        changed = replace(event, pulses=(replace(pulse, phase_rad=phase),))
        prepared = adc.PreparedRawShots(
            readout, {0: replace(content, events=((changed,),))}, reps=4
        )
        identity = SamplingIdentity(seed)
        expected = prepared.bind(identity).materialize(4, 0)[0]
        calls = 0
        owner = adc.RawPlanOwner(cache=cache)
        source = owner.bind(prepared, identity)
        assert_array_equal(source.materialize(4, 0)[0], expected)
        owner.retire()
        return calls

    assert draw(0.1, 1) > 0
    assert draw(0.1, 2) == 0
    assert draw(0.9, 2) > 0
    cache.resize(1)
    assert draw(0.1, 2) > 0
    assert draw(0.1, 2) > 0


@pytest.mark.parametrize("capacity", [0, 1, 2**20])
def test_owned_chain_raw_matches_direct_rounds_after_batch_changes(capacity):
    receiver = adc.Receiver(gain=200, noise_covariance=np.diag([4.0, 9.0]))
    rates = np.array([[0, 0.04, 0.02], [0.02, 0, 0.03], [0, 0.01, 0]])
    content = batch(model(rates, receiver=receiver))
    (event,) = content.events[0]
    (pulse,) = event.pulses
    events = tuple(
        replace(event, pulses=(replace(pulse, phase_rad=phase),))
        for phase in (0.2, 0.8, -0.4)
    )
    content = replace(
        content, events=(events,), content_index=np.zeros(4, dtype=np.int64)
    )
    initial = np.array(
        [[[0.2, 0.7, 0.1], [0.6, 0.0, 0.4]], [[0.1, 0.3, 0.6], [0.0, 0.8, 0.2]]]
    )
    forward = np.stack(
        [np.roll(initial, shift, axis=-1) for shift in range(3)], axis=-2
    )
    backward = np.flip(forward, axis=-1)
    reps = 24
    free = (np.full(initial.shape[:-1], 100.0),) * 2
    first = adc.PreparedRawShots(
        adc.ProjectionChain(initial, rates, free, (forward, backward)),
        {0: content},
        reps=reps,
    )
    second = adc.PreparedRawShots(
        adc.ProjectionChain(
            np.roll(initial, 1, axis=-1), rates, free, (backward, forward)
        ),
        {0: content},
        reps=reps,
    )
    round_one = SamplingIdentity(123, (0, 0, 1))
    round_two = SamplingIdentity(123, (0, 1, 1))
    expected_first = first.bind(round_one).materialize(reps, 1)[0]
    expected_next = first.bind(round_two).materialize(reps, 1)[0]
    expected_second = second.bind(round_two).materialize(reps, 1)[0]
    assert not np.array_equal(expected_first, expected_next)
    assert not np.array_equal(expected_next, expected_second)

    cache = adc.EventPlanCache(max_bytes=capacity)
    owner = adc.RawPlanOwner(cache=cache)
    old = owner.bind(first, round_one)
    assert_array_equal(old.materialize(reps, 1)[0], expected_first)
    next_source = owner.bind(first, round_two)
    assert_array_equal(next_source.materialize(reps, 1)[0], expected_next)
    second_source = owner.bind(second, round_two)
    assert_array_equal(second_source.materialize(reps, 1)[0], expected_second)
    # A retained source still samples its own batch, before and after rebinding A.
    assert_array_equal(old.materialize(reps, 1)[0], expected_first)
    rebound = owner.bind(first, round_two)
    assert_array_equal(rebound.materialize(reps, 1)[0], expected_next)
    owner.retire()
    assert_array_equal(rebound.materialize(reps, 1)[0], expected_next)


def test_retiring_a_batch_during_raw_setup_does_not_publish_its_late_plan():
    watchdog = 30
    building_or_done = Event()
    proceed = Event()
    a_calls = 0
    b_calls = 0

    def first_envelope(_ns: float) -> complex:
        nonlocal a_calls
        a_calls += 1
        if a_calls == 1:
            building_or_done.set()
            # Once notified, the test retires A and releases this worker in finally.
            assert proceed.wait(timeout=watchdog), (
                "retirement blocked on the raw solver"
            )
        return 1 + 0j

    def next_envelope(_ns: float) -> complex:
        nonlocal b_calls
        b_calls += 1
        return 0.3j

    original = batch(model())
    (event,) = original.events[0]
    (pulse,) = event.pulses

    def prepared(envelope):
        content = replace(
            original,
            events=((replace(event, pulses=(replace(pulse, envelope=envelope),)),),),
        )
        return prepare(np.array([1.0, 0, 0]), {0: content}, reps=1)

    owner = adc.RawPlanOwner()
    identity = SamplingIdentity(1)
    old = owner.bind(prepared(first_envelope), identity)
    next_batch = prepared(next_envelope)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(old.materialize, 1, 0)
        # Materialization signals on envelope entry or, if it exits early, via the future.
        pending.add_done_callback(lambda _: building_or_done.set())
        try:
            assert building_or_done.wait(timeout=watchdog), (
                "raw worker made no progress"
            )
            if pending.done():
                new = None
            else:
                next_source = owner.bind(next_batch, identity)
                proceed.set()  # Let A finish while B materializes.
                new = next_source.materialize(1, 0)[0]
        finally:
            proceed.set()
            previous = pending.result(timeout=watchdog)[0]

    assert new is not None, "raw finished before entering envelope setup"

    assert not np.array_equal(new, previous)
    b_setup = b_calls
    assert b_setup > 0
    assert_array_equal(owner.bind(next_batch, identity).materialize(1, 0)[0], new)
    assert b_calls == b_setup, "retired setup disturbed the current generation"
    a_setup = a_calls
    assert_array_equal(old.materialize(1, 0)[0], previous)
    assert a_calls > a_setup, "late setup refilled the retired generation"


def test_inflight_flat_raw_build_solves_cold_after_retirement(monkeypatch):
    original = batch(model())
    (event,) = original.events[0]
    (pulse,) = event.pulses
    event = replace(event, grids=(adc.SampleGrid(np.array([8.0, 12.0, 17.0]), 6.003),))
    other = replace(event, pulses=(replace(pulse, phase_rad=-0.1),))
    content = replace(original, events=((event,), (other,)), content_index=np.arange(2))
    chain = _fixed_chain(np.array([[1.0, 0, 0], [0, 1.0, 0]]), content)
    prepared = adc.PreparedRawShots(chain, {0: content}, reps=1)
    identity = SamplingIdentity(61)
    owner = adc.RawPlanOwner()
    old = owner.bind(prepared, identity)
    entered_or_done = Event()
    proceed = Event()
    real_solve = np.linalg.solve
    calls = 0
    watchdog = 30

    def observe_solve(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered_or_done.set()
            # The test retires the batch before allowing the first solve to return.
            assert proceed.wait(timeout=watchdog), "retirement blocked on the solve"
        return real_solve(*args, **kwargs)

    # Observe delegated solves because IQ itself cannot distinguish cache reuse.
    monkeypatch.setattr(np.linalg, "solve", observe_solve)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(old.materialize, 1, 0)
        pending.add_done_callback(lambda _: entered_or_done.set())
        try:
            assert entered_or_done.wait(timeout=watchdog), "raw worker made no progress"
            owner.retire()
        finally:
            proceed.set()
            retired = pending.result(timeout=watchdog)[0]
    retired_calls = calls
    cold = prepared.bind(identity).materialize(1, 0)[0]
    assert_array_equal(retired, cold)
    assert retired_calls == calls - retired_calls > 0, (
        "retired line reused a late solve"
    )


@pytest.mark.parametrize("stop_at", ["entry", "during-event"])
@pytest.mark.parametrize("with_owner", [False, True])
def test_raw_stop_does_not_observe_later_events(stop_at, with_owner):
    cancel = Event()

    def first_envelope(_ns):
        if stop_at == "entry":
            pytest.fail("pre-cancelled raw must not evaluate the first envelope")
        cancel.set()
        return 1.0 + 0j

    def later_envelope(_ns):
        pytest.fail("interrupted raw must not evaluate a later event's envelope")

    content = batch(model())
    (event,) = content.events[0]
    (pulse,) = event.pulses
    events = tuple(
        replace(event, pulses=(replace(pulse, envelope=envelope),))
        for envelope in (first_envelope, later_envelope)
    )
    content = replace(content, events=(events,))
    p = np.array([[1.0, 0.0, 0.0]])
    prepared = adc.PreparedRawShots(
        adc.ProjectionReadout(np.ones(1), (p, p)), {0: content}, reps=1
    )
    identity = SamplingIdentity(1)
    owner = adc.RawPlanOwner()
    source = owner.bind(prepared, identity) if with_owner else prepared.bind(identity)
    if stop_at == "entry":
        cancel.set()
    with pytest.raises(Cancelled):
        source.materialize_cancellable(1, 0, cancel=cancel)
    assert cancel.is_set()


def test_raw_stop_at_receiver_only_group_prevents_later_path_sampling():
    class StopDuringFirstGroup:
        def __init__(self):
            self.checkpoints = iter(("entry", "event"))

        def is_set(self):
            # Entry and the logical event precede point groups. Stop becomes
            # pending after entering the event, before leaving its first group.
            return next(self.checkpoints, None) is None

    # Only the second group has a physical path. Its rate makes the first
    # transition shorter than the floating-point resolution at pulse start.
    content = batch(model(np.array([[0, 0, 0], [1e24, 0, 0], [0, 0, 0]])))
    (event,) = content.events[0]
    content = replace(
        content,
        events=((replace(event, pulses=()),), (event,)),
        content_index=np.array([0, 1], dtype=np.int64),
    )
    source = prepare(np.array([[1.0, 0, 0], [1.0, 0, 0]]), {0: content}, reps=1).bind(
        SamplingIdentity(1)
    )

    with pytest.raises(ValueError, match="transition times.*resolution"):
        source.materialize(1, 0)
    with pytest.raises(Cancelled):
        source.materialize_cancellable(1, 0, cancel=StopDuringFirstGroup())


def test_raw_stop_before_empty_delivery_returns_no_arrays():
    class StopAfterEntry:
        def __init__(self):
            self.requested = False

        def is_set(self):
            requested = self.requested
            self.requested = True
            return requested

    source = prepare(np.array([1.0, 0, 0]), {0: batch(model())}, reps=0).bind(
        SamplingIdentity(3)
    )
    with pytest.raises(Cancelled):
        source.materialize_cancellable(0, 0, cancel=StopAfterEntry())


@pytest.mark.parametrize(
    "reps,avg_level", [(6, 0), (-1, 0), (7, -1), (7, 1), (True, 0)]
)
def test_raw_rejects_reps_or_layout_mismatch(reps, avg_level):
    source = prepare(np.array([1.0, 0, 0]), {0: batch(model())}, reps=7).bind(
        SamplingIdentity(3)
    )
    with pytest.raises(ValueError, match="reps|avg_level|layout"):
        source.materialize(reps, avg_level)


def test_zero_reps_is_empty_and_receiver_overflow_fails():
    content = batch(model())
    source = prepare(np.array([1.0, 0, 0]), {0: content}, reps=0).bind(
        SamplingIdentity(3)
    )
    assert source.materialize(0, 0)[0].shape == (0, 2, 2)
    overflow = replace(
        content,
        model=replace(
            content.model, receiver=adc.Receiver(offset=np.array([2.0**63, 0]))
        ),
    )
    source = prepare(np.array([1.0, 0, 0]), {0: overflow}, reps=1).bind(
        SamplingIdentity(3)
    )
    with pytest.raises(ValueError, match="int64"):
        source.materialize(1, 0)


def test_state_independent_coalescent_cavities_keep_exact_sum_despite_many_jumps():
    detuning = 0.04 / (2 * np.pi)
    readout_model = replace(
        model(np.array([[0, 0.2, 0.1], [0.1, 0, 0.2], [0.2, 0.1, 0]])),
        frequencies_ghz=np.tile([6 - detuning, 6 + detuning], (3, 1)),
        kappa_internal_per_ns=np.array([0.02, 0.02]),
        kappa_external_per_ns=np.array([0.08, 0.08]),
    )
    content = batch(readout_model)
    raw = (
        prepare(np.array([0.2, 0.3, 0.5]), {0: content}, reps=30)
        .bind(SamplingIdentity(2))
        .materialize(30, 0)[0]
    )
    expected = (
        adc.ADC(replace(readout_model, rates_per_ns=np.zeros((3, 3))))
        .responses(content)
        .sums[0, :, 0]
    )
    assert_allclose(raw, np.broadcast_to(np.rint(expected), raw.shape), atol=0)
