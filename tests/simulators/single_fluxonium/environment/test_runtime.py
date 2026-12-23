"""Public source lifecycle, live snapshots and content-addressed plan reuse."""

from __future__ import annotations

import importlib
from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from zcu_tools.device import DeviceManager, FakeDevice
from zcu_tools.simulate.boundary import (
    ACQUISITION_RNG_VERSION,
    AcquireRequest,
    PulseEnvelope,
    ReadoutWindow,
    RoundRequest,
)
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium

from tests.core._simulation import TIME_BASE, tick_tuple, ticks
from tests.program._profiles import profile_soccfg
from tests.simulators.single_fluxonium.environment._inputs import settings, template

if TYPE_CHECKING:
    from zcu_tools.simulators.single_fluxonium.config.schema import (
        SingleFluxoniumSettings,
    )
    from zcu_tools.simulators.single_fluxonium.environment.runtime import (
        SingleFluxoniumSource,
    )


@contextmanager
def source_environment() -> Generator[
    tuple[SingleFluxoniumSource, FakeDevice, SingleFluxoniumSettings]
]:
    runtime = importlib.import_module(
        "zcu_tools.simulators.single_fluxonium.environment.runtime"
    )
    config = settings()
    devices = DeviceManager()
    try:
        bias = FakeDevice(fast_mode=True, value_unit="A")
        devices.register_device(config.dc_bias.source.name, bias)
        source = runtime.SingleFluxoniumSource(config, devices)
        try:
            yield source, bias, config
        finally:
            source.close()
    finally:
        devices.close_all_devices()


def test_source_refreshes_model_and_plan_for_live_dc_and_waveform_content() -> None:
    with source_environment() as (source, bias, config):
        first = source.snapshot()
        facts = source.model_facts(first)
        assert facts.model.dc_flux == 0.5
        assert facts.source.initial_density.shape == (4, 4)
        model = facts.source.model((0,))
        _, vectors = facts.model.eigensystem(0.5)
        charge = vectors.conj().T @ facts.model.charge_operator() @ vectors
        np.testing.assert_allclose(
            model.drives[0].in_phase_ghz, 0.1 * charge, atol=1e-12
        )
        np.testing.assert_allclose(
            model.drives[0].quadrature_ghz, 0.02 * charge, atol=1e-12
        )
        assert source.model_facts(first) is facts
        original = template()
        planned = source.plan_template(first, original, time_base=TIME_BASE)
        assert source.plan_template(first, original, time_base=TIME_BASE) is planned
        # Same metadata and support, different samples must not reuse the plan.
        changed_event = replace(
            original.events[1], envelopes=(PulseEnvelope(ticks(0.008), (0j, 1j)),)
        )
        changed = replace(
            original, events=(original.events[0], changed_event, original.events[2])
        )
        new_plan = source.plan_template(first, changed, time_base=TIME_BASE)
        assert new_plan is not planned
        assert new_plan.batch.flux_waveform is not None
        np.testing.assert_allclose(new_plan.batch.flux_waveform.flux, 0.5)
        assert planned.batch.flux_waveform is not None
        assert np.max(planned.batch.flux_waveform.flux) > 0.59
        # Borrowed arrays are reread, not keyed only by template identity.
        original.events[1].gain[:] = 0
        zero = source.plan_template(first, original, time_base=TIME_BASE)
        assert zero.batch.flux_waveform is not None
        np.testing.assert_allclose(zero.batch.flux_waveform.flux, 0.5)
        bias.set_value(0.2)
        second = source.snapshot()
        assert second.values == ((config.dc_bias.source.name, 0.2),)
        moved = source.model_facts(second)
        assert moved.model.dc_flux == pytest.approx(0.52)
        assert moved is not facts
        assert not np.allclose(moved.model.energies_ghz, facts.model.energies_ghz)
        shifted = source.plan_template(second, original, time_base=TIME_BASE)
        assert shifted.batch.flux_waveform is not None
        np.testing.assert_allclose(shifted.batch.flux_waveform.flux, 0.52)
        bias.set_value(2)
        with pytest.raises(ValueError, match="limits"):
            source.snapshot()
    with pytest.raises(RuntimeError, match="closed"):
        source.model_facts(first)


def test_photon_model_identifies_every_input_that_moves_population() -> None:
    with source_environment() as (source, bias, config):
        document = config.model_dump(mode="json")
        document["chip"]["temperature_k"] = 0.02
        document["chip"]["qubit"].update(q_cap=1e6, q_ind=1e8, xqp=1e-7, aphi=1e-6)
        document["readout"]["resonator"]["charge_coefficient_ghz"] = 0.05

        def key(path: str = "chip.temperature_k", value: float = 0.02) -> bytes:
            *parents, name = path.split(".")
            section = changed = deepcopy(document)
            for parent in parents:
                section = section[parent]
            section[name] = value
            source.settings = parse_single_fluxonium(changed)
            return source.model_facts(source.snapshot()).photon_model.content_key

        original = key()
        moved = [
            key("chip.temperature_k", 0.021),
            key("chip.qubit.q_cap", 2e6),
            key("chip.qubit.q_ind", 2e8),
            key("chip.qubit.xqp", 2e-7),
            key("readout.resonator.frequency_ghz", 7.01),
            key("readout.resonator.charge_coefficient_ghz", 0.051),
            key("readout.resonator.kappa_internal_mhz", 0.1),
            key("numerics.truncation.levels", 3),
        ]
        bias.set_value(0.01)
        moved.append(key())
        assert len({original, *moved}) == 1 + len(moved)

        bias.set_value(0)
        # Calibration, controls and pure dephasing leave populations alone.
        assert {
            key("chip.qubit.aphi", 2e-6),
            key("readout.resonator.thermal_occupation", 0.01),
            key("readout.drive.input_per_gain", 20),
            key("readout.adc.gain", 2),
            key("drive_lines.mw.charge_drive_ghz_per_gain.real", 0.2),
        } == {original}


def test_builder_binds_control_generators_and_live_dc_with_single_cavity_readout() -> (
    None
):
    runtime = importlib.import_module(
        "zcu_tools.simulators.single_fluxonium.environment.runtime"
    )
    config = settings()
    environment = runtime.single_fluxonium(
        config, soccfg=profile_soccfg("single_fluxonium")
    )
    compiled = replace(template(), points=np.array([0, 1], dtype=np.int64))
    request = AcquireRequest(
        "integrated",
        (1, 2),
        0,
        (ReadoutWindow(0, 0, 4, TIME_BASE.period_ticks(1000), tick_tuple((0.018,))),),
        123,
        0,
        ACQUISITION_RNG_VERSION,
        point_dims=(2,),
        point_names=("sweep",),
        templates=(compiled,),
        time_base=TIME_BASE,
    )
    try:
        device = environment.create_device("FakeDevice", config.dc_bias.source.name)
        assert device.get_info().value_unit == "A"
        assert device.get_info().value == config.dc_bias.source.initial
        device.set_value(0.2)
        snapshot = environment.soc.binding.capture_snapshot()
        assert snapshot.values == ((config.dc_bias.source.name, 0.2),)
        # Admission checks source wiring only; it does not execute an acquire.
        assert {gen for gen, _ in environment.soc.routes} == {0, 1, 2}
        environment.soc.install_request(request)
        from zcu_tools.program.v2.simulation import IntegratedRound

        result = environment.soc.binding.execute(RoundRequest(request, snapshot, 0))
        if not isinstance(result, IntegratedRound):
            raise AssertionError("builder must deliver a physical integrated round")
        np.testing.assert_array_equal(
            result.statistics.state_counts.sum(axis=-1), [1, 1]
        )
    finally:
        environment.soc.release_request()
        environment.devices.close_all_devices()
