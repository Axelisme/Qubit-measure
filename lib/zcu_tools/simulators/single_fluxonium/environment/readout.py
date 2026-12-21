"""Single-cavity physical model and ADC preparation; sampling stays with ADC."""

from dataclasses import dataclass, replace
from math import prod
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from zcu_tools.resources.simulation_schema import Receiver as ReceiverSettings
from zcu_tools.simulate.adc import (
    BackgroundBandEdge,
    BackgroundBandEdges,
    BackgroundRipple,
    BackgroundRoughness,
    ChannelReadout,
    ConditionalReadout,
    ConditionalSums,
    PreparedRawShots,
    ProjectionChain,
    ProjectionReadout,
    ReadoutBatch,
    ReadoutModel,
    Receiver,
    normalize_populations,
)
from zcu_tools.simulate.boundary import AcquireRequest
from zcu_tools.simulate.evolution import (
    Basis,
    EvolutionResult,
    ModelSource,
    batch_populations,
)
from zcu_tools.simulate.fluxonium import DispersiveResonator, SingleFluxoniumModel
from zcu_tools.simulators.readout_diagnostics import warn_acquire_residual_photons
from zcu_tools.simulators.readout_limits import (
    ReadoutPhotonLimits,
    ReadoutPhotonWarnings,
    critical_photon_numbers,
)
from zcu_tools.simulators.readout_plan import map_readout_events
from zcu_tools.simulators.single_fluxonium.config import SingleFluxoniumSettings
from zcu_tools.simulators.single_fluxonium.environment.template import (
    SingleFluxoniumPlan,
)

# Fock toy ratios at the first 0.05-linewidth pull error, in level order.
# Single shares the six Q1 calibration. Its levels 1 and 2 stayed below
# the error threshold through 1000 photons, so use 1.
SINGLE_READOUT_LIMIT_FRACTIONS: tuple[float, ...] | None = (0.655309549, 1.0, 1.0)
INTEGER_READOUT_LIMIT_FRACTIONS: tuple[float, ...] | None = (
    0.186280712,
    0.946427932658,
    0.271850156612,
)

type ReadoutPreset = Literal["single_fluxonium", "integer_fluxonium"]


@dataclass(frozen=True)
class ReadoutLimitPolicy:
    """Physical cavity name and calibration fixed at environment assembly.

    cavity_name identifies the physical cavity independently of generator/ADC
    routing. fractions contains finite calibrated c_k values in (0, 1] in
    retained state order from level 0, or None to disable the diagnostic.
    Only the prefix for the retained basis applies. Unlisted levels use 1.
    """

    cavity_name: str
    fractions: tuple[float, ...] | None


def readout_limit_policy(preset: ReadoutPreset) -> ReadoutLimitPolicy:
    """Select the standalone R1 name and calibration for single or integer fluxonium.

    preset is "single_fluxonium" or "integer_fluxonium". Other names raise ValueError.
    """
    if preset not in ("single_fluxonium", "integer_fluxonium"):
        raise ValueError(f"unknown readout preset: {preset}")
    fractions = (
        SINGLE_READOUT_LIMIT_FRACTIONS
        if preset == "single_fluxonium"
        else INTEGER_READOUT_LIMIT_FRACTIONS
    )
    return ReadoutLimitPolicy(f"{preset} R1", fractions)


def photon_limits(
    policy: ReadoutLimitPolicy,
    settings: SingleFluxoniumSettings,
    model: SingleFluxoniumModel,
    physical: ReadoutModel,
) -> ReadoutPhotonLimits | None:
    """Build state-aligned limits for one DC point, or None if disabled.

    policy supplies the cavity name and fractions. settings supplies the bare
    resonator and full-charge coupling, model supplies energies and charges,
    and physical supplies the aligned dressed frequencies and linewidths for
    the same DC point. Invalid retained fractions raise ValueError. No
    additional circuit or field calculation is run.
    """
    if policy.fractions is None:
        return None
    resonator = settings.readout.resonator
    return ReadoutPhotonLimits(
        policy.cavity_name,
        physical.state_labels,
        critical_photon_numbers(
            model.energies_ghz,
            model.charge_operator(),
            resonator.frequency_ghz,
            resonator.charge_coefficient_ghz,
        ),
        policy.fractions[: len(physical.state_labels)],
        physical.frequencies_ghz[:, 0],
        float(physical.kappa_external_per_ns[0]),
        float(physical.kappa_internal_per_ns[0]),
    )


def observe_photon_limits(
    warnings: ReadoutPhotonWarnings,
    limits: ReadoutPhotonLimits,
    plans: tuple[SingleFluxoniumPlan, ...],
    start_populations: tuple[NDArray[np.float64], ...],
) -> None:
    """Observe each physical block once, regardless of ADC windows or carry-in.

    Pass flat point-by-state marginals at physical onset, before window kicks.
    Plans describe the same points and logical events in template
    order. Use the existing deduplicated terminal contents on the simple path.
    When ADC layouts can differ from physical starts, use the physical pulses.
    """
    for event, populations in enumerate(start_populations):
        for plan in plans:
            if len(plan.read_events) == 1 and all(plan.readout.pulses):
                pulses, inverse = plan.readout.pulses, plan.readout.inverse
            else:
                pulses = (
                    plan.terminal_pulses
                    if event == len(plan.read_events) - 1
                    else tuple(reads[event].pulses for reads in plan.projective_reads)
                )
                inverse = np.arange(len(pulses), dtype=np.int64)
            warnings.observe(limits, pulses, inverse, populations[plan.batch.points])


def terminal_populations(
    evolved: EvolutionResult, basis: Basis, point_dims: tuple[int, ...]
) -> NDArray[np.float64]:
    """Read DC populations from terminal densities in request point order."""
    levels = len(basis.labels)
    probabilities = np.empty((prod(point_dims), levels))
    probabilities[evolved.points] = normalize_populations(
        batch_populations(evolved.densities, basis, basis)
    )
    return probabilities.reshape((*point_dims, levels))


def dispersive_resonator(settings: SingleFluxoniumSettings) -> DispersiveResonator:
    """Convert validated cavity settings for Purcell loss and dressed readout.

    Frequencies and charge coupling remain in GHz. The returned total linewidth
    is angular inverse ns, converted from internal plus external MHz linewidths.
    Thermal occupation is passed through, including None for equilibrium.
    No model construction, I/O or mutation occurs.
    """
    resonator = settings.readout.resonator
    return DispersiveResonator(
        resonator.frequency_ghz,
        resonator.charge_coefficient_ghz,
        2
        * np.pi
        * (resonator.kappa_external_mhz + resonator.kappa_internal_mhz)
        / 1000,
        resonator.thermal_occupation,
    )


def readout_model(
    settings: SingleFluxoniumSettings,
    model: SingleFluxoniumModel,
    source: ModelSource,
) -> ReadoutModel:
    """Build one neutral cavity in the model's retained DC energy-state order.

    settings/model/source must describe the same fixed DC point. Frequencies use
    the model owner's dressed Phi0 shifts, and directional rates use its DC bath.
    No receiver calibration, pulse, sampling or evolution is performed. Numeric
    model/dressed-labeling failures propagate. The returned model owns its arrays.
    """
    resonator = settings.readout.resonator
    secular = source.model((0,))
    frequencies = model.readout_frequencies_ghz(dispersive_resonator(settings))
    return ReadoutModel(
        secular.identity,
        tuple(str(index) for index in range(model.retained_levels)),
        frequencies[:, None],
        resonator.frequency_ghz,
        np.array([2 * np.pi * resonator.kappa_internal_mhz / 1000]),
        np.array([2 * np.pi * resonator.kappa_external_mhz / 1000]),
        secular.rates_per_ns,
        mismatch_phase_rad=np.array([resonator.mismatch_phase_rad]),
    )


def prepare_receivers(
    settings: SingleFluxoniumSettings,
    physical: ReadoutModel,
    observations: tuple[tuple[ReceiverSettings, tuple[SingleFluxoniumPlan, ...]], ...],
    request: AcquireRequest,
    readout: ProjectionReadout | ProjectionChain,
    *,
    points: NDArray[np.int64] | None,
) -> tuple[tuple[ChannelReadout, ...], PreparedRawShots]:
    """Prepare ADC inputs and diagnose residual photons for one acquire.

    Each (receiver settings, plans) observation must describe the same request,
    physical cavity and DC state order, with plans aligned to request templates.
    readout gives the shared chronological projection distribution in request
    point order. points maps these flattened local points to acquire-wide indices
    for residual warnings; None uses local indices unchanged.

    Return channels in observation order and shared raw-shot sampling inputs,
    without sampling. Empty observations raise IndexError; a missing requested
    ADC window raises StopIteration. Unequal sample rates, inconsistent batch
    and projection dimensions, or invalid multi-event point maps raise
    ValueError. Receiver and solver errors propagate.
    """
    channels, batches = [], {}
    for receiver, plans in observations:
        receiver_settings = settings.model_copy(
            update={"readout": settings.readout.model_copy(update={"adc": receiver})}
        )
        channel, batch = prepare_readout(receiver_settings, physical, plans, request)
        channels.append(channel)
        batches[channel.channel] = batch
    raw = PreparedRawShots(
        readout,
        batches,
        reps=request.reps,
        rtol=settings.numerics.solver.rtol,
        atol=settings.numerics.solver.atol,
    )
    warn_acquire_residual_photons(
        raw.batches[0][1],
        (
            (plan.batch.points, plan.projective_reads, plan.terminal_pulses)
            for plan in observations[0][1]
        ),
        points=points,
    )
    return tuple(channels), raw


def _event_batch(
    plan: SingleFluxoniumPlan, model: ReadoutModel, reference: float
) -> ReadoutBatch:
    mapping = map_readout_events(plan.read_events, reference)
    return ReadoutBatch(
        model, mapping.events, mapping.inverse, output_order=mapping.output_order
    )


def prepare_readout(
    settings: SingleFluxoniumSettings,
    physical: ReadoutModel,
    plans: tuple[SingleFluxoniumPlan, ...],
    request: AcquireRequest,
) -> tuple[ChannelReadout, ReadoutBatch]:
    """Assemble one ADC's conditional sums and raw inputs for the whole request.

    plans align with request.templates and share physical's DC state order.
    settings supplies one receiver. The PSD divided by the sample period in ns
    gives the variance of each independent I/Q component. readout_plan owns
    absolute grid timing and pulse-local phase. ADC computes all conditional sums.
    Returned content indices use request point-major order, not template order.
    Unequal sample rates across templates raise ValueError. ADC shape/solver
    errors propagate; no sampling, normalization or QICK averaging occurs here.
    """
    adc = settings.readout.adc
    windows = tuple(
        next(window for window in template.readouts if window.channel == adc.ro_ch)
        for template in request.templates
    )
    period = windows[0].sample_period_ticks
    if any(window.sample_period_ticks != period for window in windows):
        raise ValueError("single-cavity templates require one ADC sample rate")
    receiver = Receiver(
        adc.gain,
        float(np.deg2rad(adc.phase_deg)),
        np.array(adc.offset_adc),
        (adc.noise_psd_adc2_ns / request.time_base.ns(period)) * np.eye(2),
        time_of_flight_ns=adc.time_of_flight_ns,
        ripple_depth=adc.background.ripple_depth,
        ripple_period_ghz=adc.background.ripple_period_mhz / 1000,
        ripple_phase_rad=float(np.deg2rad(adc.background.ripple_phase_deg)),
        slope_db_per_ghz=adc.background.slope_db_per_ghz,
        pivot_ghz=adc.background.pivot_ghz,
        extra_ripples=tuple(
            BackgroundRipple(w.depth, w.period_mhz, w.phase_deg)
            for w in adc.background.extra_ripples
        ),
        roughness=None
        if adc.background.roughness is None
        else BackgroundRoughness(
            adc.background.roughness.amplitude,
            adc.background.roughness.correlation_mhz,
            adc.background.roughness.seed,
        ),
        band_edges=None
        if adc.background.band_edges is None
        else BackgroundBandEdges(
            low=None
            if adc.background.band_edges.low is None
            else BackgroundBandEdge(
                adc.background.band_edges.low.corner_ghz,
                adc.background.band_edges.low.rolloff_db_per_ghz,
            ),
            high=None
            if adc.background.band_edges.high is None
            else BackgroundBandEdge(
                adc.background.band_edges.high.corner_ghz,
                adc.background.band_edges.high.rolloff_db_per_ghz,
            ),
        ),
    )
    reference = next(
        (
            pulses[0].frequency_ghz
            for plan in plans
            for event in reversed(plan.read_events)
            for pulses in event.pulses
            if pulses
        ),
        physical.reference_frequency_ghz,
    )
    model = replace(physical, receiver=receiver, reference_frequency_ghz=reference)
    solver = ConditionalReadout(
        model,
        rtol=settings.numerics.solver.rtol,
        atol=settings.numerics.solver.atol,
    )
    events, conditionals, output_orders = [], [], []
    content_index = np.empty(prod(request.point_dims), dtype=np.int64)
    for plan in plans:
        batch = _event_batch(plan, model, reference)
        conditional = solver.responses(batch)
        content_index[plan.batch.points] = len(events) + batch.content_index
        events.extend(batch.events)
        output_orders.append(batch.column_order)
        conditionals.append(conditional)
    conditional = ConditionalSums(
        np.concatenate([value.sums for value in conditionals]),
        conditionals[0].sample_counts,
        event_indices=conditionals[0].event_indices,
        output_order=np.concatenate(output_orders),
    )
    return (
        ChannelReadout(
            adc.ro_ch, conditional, content_index.reshape(request.point_dims), receiver
        ),
        ReadoutBatch(
            model,
            tuple(events),
            content_index,
            output_order=conditional.output_order,
        ),
    )
