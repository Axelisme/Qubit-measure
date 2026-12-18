"""Joint batched sampling at the ADC seam, independent of evolution and QICK."""

from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity

from tests.simulate.adc._seed_observation import observe_seeds


def legacy_rng_state():
    """Return the global MT19937 tuple rather than a non-legacy RNG dictionary."""
    state = np.random.get_state(legacy=True)
    if isinstance(state, dict):
        raise TypeError("global RNG must expose the legacy MT19937 state")
    return state


def channels(*, covariance=None) -> tuple[adc.ChannelReadout, ...]:
    traces = np.array([[[[[1.0, 2.0], [3.0, 4.0]], [[11.0, 12.0], [13.0, 14.0]]]]])
    traces = np.concatenate((traces, traces + 100), axis=0)
    conditional = adc.ConditionalSums(
        traces.sum(axis=-2), np.array([2], dtype=np.int64), traces
    )
    receiver = adc.Receiver(
        noise_covariance=np.zeros((2, 2)) if covariance is None else covariance
    )
    index = np.array([[0, 1]], dtype=np.int64)
    return tuple(adc.ChannelReadout(ch, conditional, index, receiver) for ch in (3, 1))


def physical_batches(*, covariance=None, rates=None):
    model = adc.ReadoutModel(
        "batch-traces",
        ("g", "e"),
        np.array([[6.0, 6.1], [6.04, 6.1]]),
        6.0,
        np.array([0.04, 0.02]),
        np.array([0.16, 0.0]),
        np.zeros((2, 2)) if rates is None else rates,
        receiver=adc.Receiver(
            noise_covariance=np.zeros((2, 2)) if covariance is None else covariance
        ),
    )
    pulse = adc.ReadoutPulse(5, 65, 1.0, 6.0)
    grid = adc.SampleGrid(np.array([0.0, 15, 35, 85]), 6.0)
    contents = (
        (pulse, replace(pulse, start_ns=15, frequency_ghz=6.021, amplitude=0.3j)),
    )
    batch = adc.ReadoutBatch(
        model,
        tuple(
            (adc.ReadoutEvent(pulses, grids),)
            for pulses, grids in zip(contents, ((grid, grid),), strict=True)
        ),
        np.array([0, 0], dtype=np.int64),
    )
    return {3: batch, 1: batch}


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
@pytest.mark.parametrize("window", ["shared", "longer", "earlier", "delayed"])
def test_empty_event_keeps_receiver_background_noise_and_other_adc_bits(mode, window):
    batches = physical_batches(
        rates=np.array([[0.0, 0.04], [0.02, 0.0]]),
        covariance=np.array([[2.0, 0.3], [0.3, 1.0]]),
    )
    original = batches[1]
    times = {
        "shared": [0.0, 15, 35, 85],
        "longer": [0.0, 35, 85, 185],
        "earlier": [-40.0, -20, 0, 25],
        "delayed": [0.0, 35, 85, 185],
    }[window]
    grid = adc.SampleGrid(np.array(times), 6.0)
    original = replace(
        original,
        events=((replace(original.events[0][0], grids=(grid, grid)),),),
    )
    receiver = adc.Receiver(
        offset=np.array([11.0, -7.0]),
        noise_covariance=np.array([[4.0, 0.5], [0.5, 2.0]]),
        time_of_flight_ns=40.0 if window == "delayed" else 0.0,
    )
    empty = replace(
        original,
        model=replace(original.model, receiver=receiver),
        events=((adc.ReadoutEvent((), original.events[0][0].grids),),),
        include_traces=True,
    )
    # A zero-amplitude carrier is the existing no-physical-field reference.
    reference = replace(
        empty,
        events=(
            (
                replace(
                    original.events[0][0],
                    pulses=(replace(original.events[0][0].pulses[0], amplitude=0.0),),
                ),
            ),
        ),
    )
    conditional = adc.ADC(empty.model).responses(empty)
    assert conditional.traces is not None
    np.testing.assert_array_equal(
        conditional.traces,
        np.broadcast_to([11.0, -7.0], conditional.traces.shape),
    )
    np.testing.assert_array_equal(
        adc.ADC(empty.model).responses(replace(empty, include_traces=False)).sums,
        conditional.traces.sum(axis=-2),
    )
    readout = adc.ProjectionReadout.unprojected(np.array([[[0.4, 0.6], [0.7, 0.3]]]))
    identity = SamplingIdentity(811, (2, 3, 0))
    reps = 6000

    def sample(batch):
        if mode == "integrated":
            return (
                adc.PreparedRawShots(readout, {3: batches[3], 1: batch}, reps=reps)
                .bind(identity)
                .materialize(reps, 1)
            )
        result = adc.sample_traces(
            readout, {3: batches[3], 1: batch}, reps=reps, identity=identity
        )
        return {channel.channel: channel.iq for channel in result.channels}

    actual, expected = sample(empty), sample(reference)
    np.testing.assert_array_equal(actual[3], expected[3])
    np.testing.assert_array_equal(actual[1], expected[1])
    observations = actual[1].reshape(-1, 2)
    count = 4 if mode == "integrated" else 1
    np.testing.assert_allclose(
        observations.mean(axis=0), count * receiver.offset, atol=0.08
    )
    # Integer rounding contributes 1/12 on each integrated quadrature.
    covariance = count * receiver.noise_covariance
    if mode == "integrated":
        covariance = covariance + np.eye(2) / 12
    # Six standard errors of the largest sample variance bound sampling scatter.
    tolerance = 6 * covariance.max() * np.sqrt(2 / (len(observations) - 1))
    np.testing.assert_allclose(np.cov(observations.T), covariance, atol=tolerance)


def test_decimated_shots_share_states_paths_and_keep_content_and_sample_order():
    batches = physical_batches(rates=np.array([[0, 0.04], [0.02, 0]]))
    result = adc.sample_traces(
        adc.ProjectionReadout.unprojected(np.array([[[0.0, 1.0], [0.0, 1.0]]])),
        batches,
        reps=400,
        identity=SamplingIdentity(71, (2, 3, 0)),
    )
    first, second = result.channels
    assert (first.channel, second.channel) == (3, 1)
    assert first.iq.shape == (800, 2, 4, 2)
    np.testing.assert_array_equal(first.iq, second.iq)
    np.testing.assert_array_equal(first.iq[:, 0], first.iq[:, 1])
    assert first.iq[:, 0, 2].var(axis=0).sum() > 0.01
    np.testing.assert_array_equal(first.iq[:, :, 0], 0)


def test_decimated_noise_is_per_sample_independent_and_has_no_rounding_term():
    batches = physical_batches(covariance=np.array([[2.0, 0.5], [0.5, 1.0]]))
    populations = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    result = adc.sample_traces(
        adc.ProjectionReadout.unprojected(populations),
        batches,
        reps=12000,
        identity=SamplingIdentity(72, (2, 3, 0)),
    )
    noiseless = (
        adc.ADC(batches[3].model)
        .responses(replace(batches[3], include_traces=True))
        .traces
    )
    assert noiseless is not None
    expected = np.repeat(noiseless[0].transpose(1, 0, 2, 3), 12000, axis=0)
    residuals = []
    for channel in result.channels:
        residual = channel.iq - expected
        np.testing.assert_allclose(residual.mean(axis=(0, 1, 2)), 0, atol=0.025)
        np.testing.assert_allclose(
            np.cov(residual.reshape(-1, 2).T), [[2.0, 0.5], [0.5, 1.0]], atol=0.035
        )
        assert abs(np.cov(residual[:, 0, 0, 0], residual[:, 1, 0, 0])[0, 1]) < 0.04
        residuals.append(residual)
    assert abs(np.cov(residuals[0].ravel(), residuals[1].ravel())[0, 1]) < 0.025


def test_decimated_zero_reps_reproducibility_global_rng_and_content_order():
    batches = physical_batches()
    content = batches[3]
    later = tuple(
        (replace(p, amplitude=p.amplitude * 2) for p in content.events[0][0].pulses)
    )
    content = replace(
        content,
        content_index=np.array([0, 1], dtype=np.int64),
        events=(content.events[0], (replace(content.events[0][0], pulses=later),)),
    )
    batches = {3: content, 1: content}
    populations = np.array([[[0.25, 0.75], [0.0, 1.0]]])
    original = populations.copy()
    before = legacy_rng_state()
    identity = SamplingIdentity(73, (2, 3, 0))
    first = adc.sample_traces(
        adc.ProjectionReadout.unprojected(populations),
        batches,
        reps=100,
        identity=identity,
    )
    repeated = adc.sample_traces(
        adc.ProjectionReadout.unprojected(populations),
        batches,
        reps=100,
        identity=identity,
    )
    np.testing.assert_array_equal(first.channels[0].iq, repeated.channels[0].iq)
    expected = (
        adc.ADC(content.model).responses(replace(content, include_traces=True)).traces
    )
    assert expected is not None
    np.testing.assert_allclose(
        first.channels[0].iq[100:],
        np.broadcast_to(expected[1, :, 1], first.channels[0].iq[100:].shape),
        atol=3e-8,
    )
    g = (
        np.max(np.abs(first.channels[0].iq[:100] - expected[0, :, 0]), axis=(1, 2, 3))
        < 3e-8
    )
    assert 0.1 < g.mean() < 0.4
    empty = adc.sample_traces(
        adc.ProjectionReadout.unprojected(populations),
        batches,
        reps=0,
        identity=SamplingIdentity(1, (0, 0, 0)),
    )
    assert empty.channels[0].iq.shape == (0, 2, 4, 2)
    np.testing.assert_array_equal(populations, original)
    after = legacy_rng_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize(
    "invalid",
    [
        "negative",
        "nan",
        "sum",
        "states",
        "points",
        "reps",
        "unequal_reads",
        "rates",
        "channel",
    ],
)
def test_physical_traces_reject_invalid_joint_inputs(invalid):
    populations = np.array([[[0.25, 0.75], [1.0, 0.0]]])
    batches = physical_batches()
    reps = 17
    if invalid == "negative":
        populations[0, 0] = [-1e-12, 1 + 1e-12]
    elif invalid == "nan":
        populations[0, 0, 0] = np.nan
    elif invalid == "sum":
        populations[0, 0] = [0.3, 0.8]
    elif invalid == "states":
        populations = np.ones((1, 2, 1))
    elif invalid == "points":
        populations = populations[:, :1]
    elif invalid == "reps":
        reps = -1
    elif invalid == "unequal_reads":
        batch = batches[3]
        grid = batch.events[0][0].grids[0]
        batches[3] = replace(
            batch,
            events=(
                (
                    replace(
                        batch.events[0][0],
                        grids=(grid, replace(grid, times_ns=grid.times_ns[:2])),
                    ),
                ),
            ),
        )
    elif invalid == "rates":
        batch = batches[3]
        batches[3] = replace(
            batch, model=replace(batch.model, rates_per_ns=np.array([[0, 0.1], [0, 0]]))
        )
    else:
        batches[-1] = batches.pop(3)
    with pytest.raises(
        ValueError, match="probabilit|population|state|point|reps|sample|rates|channel"
    ):
        adc.sample_traces(
            adc.ProjectionReadout.unprojected(populations),
            batches,
            reps=reps,
            identity=SamplingIdentity(73),
        )


def test_physical_traces_accept_engine_trace_tolerance_without_normalizing(monkeypatch):
    identity = SamplingIdentity(1, (0, 0, 0))
    batches = physical_batches()
    seeds = observe_seeds(monkeypatch)
    # This one-outcome read starts with the initial-state stream. Replay its
    # first draw to place the CDF boundary without assuming a seed-derivation version.
    adc.sample_traces(
        adc.ProjectionReadout.unprojected(np.array([[[0.5, 0.5], [0.4, 0.6]]])),
        batches,
        reps=3,
        identity=identity,
    )
    rng = np.random.Generator(np.random.PCG64(seeds[0]))
    boundary = rng.random() * (1 + 4e-7)
    populations = np.array([[[boundary, 1 + 9e-7 - boundary], [0.4, 0.6]]])
    original = populations.copy()
    result = adc.sample_traces(
        adc.ProjectionReadout.unprojected(populations),
        batches,
        reps=3,
        identity=identity,
    )
    expected = (
        adc.ADC(batches[3].model)
        .responses(replace(batches[3], include_traces=True))
        .traces
    )
    assert expected is not None
    # The unnormalized CDF selects g, whereas dividing by the row sum would
    # select e. Sampling validates the solver residual but does not repair it.
    np.testing.assert_allclose(result.channels[0].iq[0], expected[0, :, 0], atol=3e-8)
    np.testing.assert_array_equal(populations, original)


@pytest.mark.parametrize("projection", ["mixture", "chain"])
def test_round_count_and_receiver_draws_are_independent(projection):
    populations = np.array([[[0.25, 0.75], [0.4, 0.6]]])
    pure = np.broadcast_to([1.0, 0.0], populations.shape)
    first, second = channels(covariance=np.eye(2) * 3)
    # Zero signal makes the stored sums exactly the receiver/rounding noise,
    # even when the state populations and actual counts change.
    conditional = adc.ConditionalSums(
        np.zeros((2, 2, 2, 2)),
        np.array([2, 2], dtype=np.int64),
        event_indices=(0, 1) if projection == "chain" else (0, 0),
    )
    first = replace(first, conditional=conditional)
    second = replace(second, conditional=conditional)

    def draw(values, receivers):
        if projection == "chain":
            readout = adc.ProjectionChain(
                values,
                np.zeros((2, 2)),
                (np.zeros(values.shape[:-1]),),
                (np.broadcast_to(np.eye(2), (*values.shape[:-1], 2, 2)),),
            )
        else:
            readout = adc.ProjectionReadout.unprojected(values)
        return adc.PreparedStatistics(readout, receivers, reps=17).draw(
            seed=73, acquire_sequence=2, round_index=3
        )

    reference = draw(populations, (first,))
    changed_populations = draw(pure, (first,))
    changed_noise = draw(populations, (replace(first, receiver=adc.Receiver()),))
    extra_adc = draw(populations, (second, first))
    reordered = draw(
        populations,
        (
            replace(
                first,
                conditional=replace(
                    conditional, output_order=np.array([[1, 0], [0, 1]], dtype=np.int64)
                ),
            ),
        ),
    )
    assert not np.array_equal(changed_populations.state_counts, reference.state_counts)
    np.testing.assert_array_equal(changed_noise.state_counts, reference.state_counts)
    original_noise = reference.channels[0].sums
    np.testing.assert_array_equal(changed_populations.channels[0].sums, original_noise)
    np.testing.assert_array_equal(extra_adc.channels[1].sums, original_noise)
    np.testing.assert_array_equal(
        reordered.channels[0].sums[:, 0], original_noise[:, 0, ::-1]
    )
    np.testing.assert_array_equal(
        reordered.channels[0].sums[:, 1], original_noise[:, 1]
    )


def test_round_draws_reproduce_without_mutating_inputs_or_global_rng():
    populations = np.array([[[0.25, 0.75], [1.0, 0.0]]])
    original = populations.copy()
    inputs = channels()
    global_state = legacy_rng_state()
    kwargs = dict(reps=17, seed=73, acquire_sequence=2, round_index=3)
    first = adc.round_statistics(
        adc.ProjectionReadout.unprojected(populations), inputs, **kwargs
    )
    second = adc.round_statistics(
        adc.ProjectionReadout.unprojected(populations), inputs, **kwargs
    )
    np.testing.assert_array_equal(first.state_counts, second.state_counts)
    np.testing.assert_array_equal(first.channels[0].sums, second.channels[0].sums)
    assert first.raw_identity == SamplingIdentity(73, (2, 3, 1))
    np.testing.assert_array_equal(populations, original)
    after = legacy_rng_state()
    assert global_state[0] == after[0]
    np.testing.assert_array_equal(global_state[1], after[1])
    assert global_state[2:] == after[2:]


@pytest.mark.parametrize(
    "invalid",
    [
        "negative",
        "nan",
        "sum",
        "states",
        "points",
        "reps",
        "identity",
        "duplicate",
        "unequal_reads",
    ],
)
def test_round_draws_reject_invalid_joint_inputs(invalid):
    populations = np.array([[[0.25, 0.75], [1.0, 0.0]]])
    inputs = channels()
    reps, seed = 17, 73
    if invalid == "negative":
        populations[0, 0] = [-1e-12, 1 + 1e-12]
    elif invalid == "nan":
        populations[0, 0, 0] = np.nan
    elif invalid == "sum":
        populations[0, 0] = [0.3, 0.8]
    elif invalid == "states":
        populations = np.ones((1, 2, 1))
    elif invalid == "points":
        populations = populations[0]
    elif invalid == "reps":
        reps = -1
    elif invalid == "identity":
        seed = -1
    elif invalid == "duplicate":
        inputs = (inputs[0], inputs[0])
    else:
        conditional = adc.ConditionalSums(
            np.zeros((2, 2, 2, 2)), np.array([2, 3], dtype=np.int64)
        )
        inputs = (replace(inputs[0], conditional=conditional),)
    with pytest.raises(
        ValueError,
        match="probabilit|population|state|point|reps|identity|channel|sample",
    ):
        adc.round_statistics(
            adc.ProjectionReadout.unprojected(populations),
            inputs,
            reps=reps,
            seed=seed,
            acquire_sequence=2,
            round_index=3,
        )


def test_round_draws_accept_engine_trace_tolerance_without_mutation(monkeypatch):
    seeds = observe_seeds(monkeypatch)
    identity = dict(seed=1, acquire_sequence=0, round_index=0)
    # Drawing without ADCs lets us replay just the count stream from NumPy.
    adc.round_statistics(
        adc.ProjectionReadout.unprojected(np.array([[[0.5, 0.5]]])),
        (),
        reps=1,
        **identity,
    )
    (count_seed,) = seeds

    def rng():
        return np.random.Generator(np.random.PCG64(count_seed))

    # The two probabilities must be close but distinguishable in one large draw.
    boundary = rng().random() * (1 + 4e-7)
    populations = np.array([[[boundary, 1 + 9e-7 - boundary], [0.4, 0.6]]])
    original = populations.copy()
    reps = 1_000_000_000
    try:
        result = adc.round_statistics(
            adc.ProjectionReadout.unprojected(populations),
            channels(),
            reps=reps,
            **identity,
        )
    except ValueError as error:
        pytest.fail(f"in-budget engine trace residual must be accepted: {error}")
    expected = rng().multinomial(reps, populations)
    repaired = rng().multinomial(
        reps, populations / populations.sum(axis=-1, keepdims=True)
    )
    np.testing.assert_array_equal(result.state_counts, expected)
    assert not np.array_equal(expected, repaired)
    np.testing.assert_array_equal(populations, original)


def test_prepared_statistics_own_inputs_and_factor_once_but_draw_fresh(monkeypatch):
    assert hasattr(adc, "PreparedStatistics"), (
        "ADC must separate invariant preparation from draws"
    )
    populations = np.array([[[0.25, 0.75], [1.0, 0.0]]])
    inputs = channels(covariance=np.array([[2.0, 0.5], [0.5, 1.0]]))
    kwargs = dict(seed=73, acquire_sequence=2, round_index=3)
    expected = adc.round_statistics(
        adc.ProjectionReadout.unprojected(populations), inputs, reps=17, **kwargs
    )
    factor = np.linalg.eigh
    calls = []

    def observed(covariance):
        calls.append(1)
        return factor(covariance)

    monkeypatch.setattr(np.linalg, "eigh", observed)
    prepared = adc.PreparedStatistics(
        adc.ProjectionReadout.unprojected(populations), inputs, reps=17
    )
    assert len(calls) == len(inputs)
    populations[:] = 0  # Plan must not borrow the mutable input probabilities.
    first = prepared.draw(**kwargs)
    second = prepared.draw(**kwargs)
    assert len(calls) == len(inputs), "round draws must not refactor covariance"
    assert first.state_counts.tobytes() == expected.state_counts.tobytes()
    for actual, repeated, original in zip(
        first.channels, second.channels, expected.channels, strict=True
    ):
        assert (
            actual.sums.tobytes() == original.sums.tobytes() == repeated.sums.tobytes()
        )
    assert first.raw_identity == expected.raw_identity
    assert not prepared.populations.flags.writeable
    with pytest.raises(ValueError, match="identity"):
        prepared.draw(seed=-1, acquire_sequence=2, round_index=3)
