"""Split projection transitions retain full-interval evolution at each point."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.adc import ProjectionChain
from zcu_tools.simulate.boundary import (
    AcquireRequest,
    EventSlot,
    ReadoutSlot,
    ReadoutWindow,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import Engine, TimelineBatch
from zcu_tools.simulators.single_fluxonium.environment.runtime import (
    SingleFluxoniumRuntimeOptions,
    SingleFluxoniumSource,
)

from tests.core._simulation import (
    TIME_BASE,
    single_point_template,
    tick_array,
    tick_tuple,
)
from tests.program._profiles import profile_soccfg
from tests.simulators._sources import single_environment
from tests.simulators.single_fluxonium.environment._inputs import settings

pytestmark = pytest.mark.sim


def pulse_slot(channel, starts, *, gain, frequency, active=(True, True, True)):
    return EventSlot(
        channel,
        "projection",
        (),
        tick_array(starts),
        tick_array([0.004] * 3),
        np.full(3, frequency, dtype=float),
        np.zeros(3),
        np.broadcast_to(gain, (3,)).copy(),
        (None,),
        np.zeros(3, dtype=np.int64),
        np.array(active),
    )


def projection_request(control):
    first = pulse_slot(0, [0.016] * 3, gain=0.001, frequency=7000)
    last = pulse_slot(0, [0.064] * 3, gain=0.001, frequency=7000)
    starts = [0.004, 0.008, 0.010] if control == "flux-tail" else [0.024, 0.030, 0.036]
    drive = pulse_slot(
        1 if control == "microwave" else 2,
        starts,
        gain=[0.03, 0.001, 0.0],
        frequency=1000 if control == "microwave" else 0,
        active=(True, True, False),
    )
    periods = TIME_BASE.period_ticks(1000)
    triggers = (0.017, 0.065)
    window = ReadoutSlot(
        0,
        2,
        periods,
        tick_array([triggers] * 3),
        np.full((3, 2), 7000.0),
        np.zeros((3, 2)),
        np.zeros((3, 2), dtype=np.int64),
    )
    template = TimelineTemplate(
        np.arange(3, dtype=np.int64),
        (drive, first, last) if control == "flux-tail" else (first, drive, last),
        (window,),
        tick_array([0.070] * 3),
    )
    return AcquireRequest(
        "integrated",
        (1, 3),
        0,
        (ReadoutWindow(0, 0, 2, periods, tick_tuple(triggers)),),
        12,
        0,
        "projection",
        point_dims=(3,),
        point_names=("control",),
        templates=(template,),
        time_base=TIME_BASE,
    )


def projection_chain(source, request):
    readout = source.prepare(request, source.snapshot()).raw.readout
    if not isinstance(readout, ProjectionChain):
        raise AssertionError("two triggered readouts must prepare a projection chain")
    return readout


def full_interval_rows(engine, source, batch: TimelineBatch, start):
    rows = []
    for state in range(2):
        projected = np.zeros((len(batch.points), 2, 2), dtype=complex)
        projected[:, state, state] = 1
        span = replace(batch, start_ns=start, initial_densities=projected)
        result = routing.evolve(engine, source, (span,))
        assert np.array_equal(result.points, batch.points)
        rows.append(result.densities.diagonal(axis1=-2, axis2=-1).real)
    return np.stack(rows, axis=1)


@pytest.mark.parametrize(
    ("control", "free_ns"),
    [("microwave", [8, 14, 48]), ("flux", [10, 16, 48]), ("flux-tail", [0, 0, 48])],
)
def test_projective_transitions_match_full_interval_and_individual_points(
    control, free_ns
):
    config = settings()
    config = config.model_copy(
        update={
            "numerics": config.numerics.model_copy(
                update={
                    "truncation": config.numerics.truncation.model_copy(
                        update={"levels": 2}
                    ),
                    "projection_prune_floor": 0.0,
                }
            )
        }
    )
    request = projection_request(control)
    with closing(
        single_environment(config, soccfg=profile_soccfg("single_fluxonium"))
    ) as env:
        engine = Engine(1, backend="cpu")
        runtime = SingleFluxoniumRuntimeOptions(engine=engine)
        with closing(
            SingleFluxoniumSource(config, env.devices, runtime=runtime)
        ) as source:
            chain = projection_chain(source, request)
            snapshot = source.snapshot()
            plan = source.plan_template(
                snapshot, request.templates[0], time_base=TIME_BASE
            )
            facts = source.model_facts(snapshot)
            expected = full_interval_rows(
                engine, facts.source, plan.batch, plan.read_events[0].end_ns
            )
            np.testing.assert_allclose(
                chain.transitions[0], expected, atol=1e-7, rtol=0
            )
            for point in range(3):
                single = replace(
                    request,
                    templates=(
                        single_point_template(request.materialize_point(point)),
                    ),
                    loop_dims=(1,),
                    point_dims=(),
                    point_names=(),
                )
                separate = projection_chain(source, single)
                np.testing.assert_allclose(
                    chain.initial[point], separate.initial, atol=1e-10
                )
                np.testing.assert_allclose(
                    chain.transitions[0][point],
                    separate.transitions[0],
                    atol=1e-7,
                    rtol=0,
                )
            np.testing.assert_allclose(chain.free_ns[0], free_ns, atol=1e-12, rtol=0)
