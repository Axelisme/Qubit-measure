"""ADC warns about unevaluated or unmodeled cavity memory between reads."""

import re
from dataclasses import replace
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from numpy.testing import assert_allclose
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import SamplingIdentity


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


def _chain(batch: adc.ReadoutBatch) -> adc.ProjectionChain:
    points = len(batch.content_index)
    initial = np.tile([1.0, 0.0], (points, 1))
    transition = np.tile(np.eye(2), (points, 1, 1))
    return adc.ProjectionChain(initial, (transition,) * (len(batch.events[0]) - 1))


def _conditional(batch: adc.ReadoutBatch):
    return adc.ADC(batch.model).responses(batch)


def _deferred_raw(batch: adc.ReadoutBatch):
    return adc.PreparedRawShots(_chain(batch), {0: batch}, reps=1).bind(
        SamplingIdentity(11, ())
    )


def _decimated(batch: adc.ReadoutBatch):
    return adc.sample_traces(
        _chain(batch), {0: batch}, reps=1, identity=SamplingIdentity(11, ())
    )


_ROUTES = [
    pytest.param(_conditional, id="conditional"),
    pytest.param(_deferred_raw, id="deferred raw"),
    pytest.param(_decimated, id="decimated"),
]


@pytest.mark.parametrize("cavities", [1, 2])
@pytest.mark.parametrize("shaped", [False, True])
def test_reported_photons_match_fields_at_next_read_start(cavities, shaped):
    batch = _batch(cavities, gap_ns=7)
    first, second = batch.events[0]
    (pulse,) = first.pulses
    if shaped:
        pulse = replace(
            pulse,
            envelope=adc.PiecewiseLinearEnvelope(
                np.array([0.0, 6.0, 21.0]), np.array([0.3, 1.0j, 0.6 - 0.2j])
            ),
        )
    mux = adc.ReadoutPulse(7, 23, 0.4j, 6.017, -0.2)
    first = replace(first, pulses=(pulse, mux))
    batch = replace(batch, events=((first, second),))
    end = pulse.end_ns
    start = second.pulses[0].start_ns
    terminal = adc.cavity_fields(batch.model, first.pulses, np.array([end]))[0]
    photons = []
    for state, initial in enumerate(terminal):
        field = adc.cavity_fields(
            batch.model,
            (),
            np.array([start]),
            initial_field=initial,
            initial_time_ns=end,
        )[0, state]
        photons.append(np.sum(np.abs(field) ** 2))

    with pytest.warns(UserWarning, match=r"Residual photons.*point 0.*event 0") as seen:
        _conditional(batch)
    reported = re.search(r"\(max ([\d.eE+-]+)", str(seen[0].message))
    assert reported is not None
    assert_allclose(float(reported[1]), max(photons), rtol=1e-9, atol=0)


@pytest.mark.parametrize("run", _ROUTES)
def test_residual_photon_warning_names_only_short_gap_points(run):
    batch = _batch(2, gap_ns=7)
    long = _batch(2, gap_ns=4_000)
    batch = replace(
        batch, events=batch.events + long.events, content_index=np.array([1, 0, 1, 0])
    )
    with catch_warnings(record=True) as seen:
        simplefilter("always")
        run(batch)
    (message,) = [str(w.message) for w in seen if "Residual photons" in str(w.message)]
    assert re.findall(r"\bpoint (\d+)\b", message) == ["1", "3"]
    assert re.search(r"event 0.*max.*field.*IQ.*qubit.*not modeled", message)


@pytest.mark.parametrize("run", _ROUTES)
@pytest.mark.parametrize("layout", ["no grids", "window union"])
@pytest.mark.parametrize("callback", [False, True], ids=["flat", "callback"])
def test_residual_warning_uses_owner_pulses_without_requiring_a_grid(
    run, layout, callback
):
    batch = _batch(2, gap_ns=7)
    first, second = batch.events[0]
    if callback:
        first = replace(
            first, pulses=(replace(first.pulses[0], envelope=lambda t: 1 - 0.02j * t),)
        )
    if layout == "no grids":
        second = replace(second, grids=())
    else:
        second = replace(second, pulses=second.pulses + first.pulses)
    batch = replace(batch, events=((first, second),))
    expected = (
        r"Residual field.*not assessed.*callback"
        if callback
        else r"Residual photons.*point 0.*event 0"
    )
    with pytest.warns(UserWarning, match=expected) as seen:
        run(batch)
    assert len(seen) == 1


@pytest.mark.parametrize("run", _ROUTES)
def test_callback_terminal_fields_are_not_assessed_and_warn_once_per_batch(run):
    batch = _batch(2, gap_ns=7)
    first, second = batch.events[0]
    calls = []

    def envelope(time_ns: float) -> complex:
        calls.append(time_ns)
        return 1 - 0.02j * time_ns

    opaque = replace(first, pulses=(replace(first.pulses[0], envelope=envelope),))
    next_pair = tuple(
        replace(p, start_ns=p.start_ns + 65, end_ns=p.end_ns + 65)
        for p in second.pulses
    )
    last = replace(
        second,
        pulses=next_pair,
        grids=tuple(replace(g, times_ns=g.times_ns + 65) for g in second.grids),
    )
    batch = replace(
        batch,
        events=((opaque, second, last), (opaque, second, last)),
        content_index=np.array([0, 1], dtype=np.int64),
    )
    with pytest.warns(
        UserWarning, match=r"Residual field.*not assessed.*callback"
    ) as seen:
        result = run(batch)
    assert sum("callback" in str(w.message) for w in seen) == 1
    if isinstance(result, adc.ADCRawShots):
        assert not calls, "the diagnostic must not evaluate the callback"
        with catch_warnings(record=True) as later:
            simplefilter("always")
            result.materialize(1, 0)
        assert calls, "raw materialization computes the callback's response"
        assert not later


@pytest.mark.parametrize("run", _ROUTES)
@pytest.mark.parametrize(
    "single", [False, True], ids=["last callback", "single callback"]
)
def test_callback_without_a_later_read_does_not_warn(run, single):
    batch = _batch(1, gap_ns=4_000)
    first, last = batch.events[0]
    callback = replace(last.pulses[0], envelope=lambda t: 1 - 0.02j * t)
    last = replace(last, pulses=(callback,))
    batch = replace(batch, events=((last,) if single else (first, last),))
    with catch_warnings(record=True) as seen:
        simplefilter("always")
        run(batch)
    assert not any("Residual" in str(w.message) for w in seen)
