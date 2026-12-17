"""FTF reads across an uncontrolled interval without routing that interval."""

from contextlib import closing

import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.simulators.ftf.environment import FTFSource

from tests.program._profiles import profile_soccfg
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.environment._templates import (
    herald_template,
    request,
    settings,
    snapshot,
)


@pytest.mark.sim
def test_uncontrolled_herald_interval_has_no_evolution_diagnostics():
    template, readout = herald_template()
    with closing(
        FTFSource(
            settings(),
            DeviceManager(),
            soccfg=profile_soccfg("ftf"),
            readout=readout,
            engine=EngineDouble(),
        )
    ) as source:
        with closing(source.open_acquire(request(templates=(template,)))) as acquire:
            acquire.sample_round(snapshot(), 0)
        (numeric,) = source.evaluations
        assert numeric.projection_continued_states == ((0,), (0,))
        assert numeric.projection_identity_weight == ((0.0,), (0.0,))
        assert all(span.event_index is None for span in numeric.projective_spans)
