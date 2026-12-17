"""Explicit initial-state, readout-path and receiver sampling."""

from collections.abc import Mapping

import numpy as np

from zcu_tools.simulate.boundary import ChannelSignals, RoundSignals, SamplingIdentity

from ._integrated_paths import IntegratedPaths
from ._jump_paths import JumpPaths
from ._path_sampling import physical_shots
from ._sampling_rng import SamplingPurpose, sampling_rng
from .projection import ProjectionChain, ProjectionReadout
from .raw import PreparedRawShots
from .readout_batch import ReadoutBatch
from .request import (
    ADCSamples,
    PopulationInput,
    ReadoutPulse,
    SampleGrid,
)
from .response import ConditionalReadout


class ADC(ConditionalReadout):
    """Independent ADC tool combining conditional means with explicit sampling.

    model: shared-line/rates/receiver model, independent of an evolution instance.
    rtol/atol: positive finite internal readout solver tolerances. See response
        for deterministic first-moment semantics. The instance only reuses
        matrices; calls never inherit a previous shot's state, fields or noise.
    """

    def sample(
        self,
        populations: PopulationInput,
        pulses: tuple[ReadoutPulse, ...],
        grid: SampleGrid,
        identity: SamplingIdentity,
        *,
        shots: int,
    ) -> ADCSamples:
        """Draw initial states and readout jump paths, then independent I/Q noise.

        populations must match model.state_labels exactly. pulses/grid describe
        one readout repeated independently shots times. identity seeds separate
        local PCG64 streams for initial states, jumps and noise, without touching
        global RNG. shots is a nonnegative integer.
        Traces follow continuous-time directional transitions and
        retain cavity memory across jumps. Vacuum fields are prepared once, not
        solved per shot. All coherent carriers share the same physical path.
        Return one realization with float64 traces and exact
        discrete sample sums; raw/averaged consumers must share these arrays.
        ValueError reports invalid state order or shot count; response propagates
        solver/callback failures. No QICK normalization, rounding or cross-shot
        memory is modeled.
        """
        return self.sample_windows(populations, pulses, (grid,), identity, shots=shots)[
            0
        ]

    def sample_windows(
        self,
        populations: PopulationInput,
        pulses: tuple[ReadoutPulse, ...],
        grids: tuple[SampleGrid, ...],
        identity: SamplingIdentity,
        *,
        shots: int,
    ) -> tuple[ADCSamples, ...]:
        """Sample several grids with one joint initial-state draw per shot.

        Inputs have the same units/order as sample. Each grid may have independent
        timing/demodulation, but uses the same physical pulse/rates and origin.
        Each window has its own receiver noise stream (channel zero for this
        standalone ADC); noise is independent across samples and shots. Return a
        tuple in grids order; each owns (shot,sample,2) traces, exact sums and the
        common initial-state indices. Invalid population order/count raises.
        The jump stream is shared across shots. Carriers and grids share each path,
        including jumps during ringdown and gaps. The population origin is the
        earliest pulse start, not the first sample.
        """
        if populations.state_labels != self.model.state_labels:
            raise ValueError("population state order must match readout model")
        if type(shots) is not int or shots < 0:
            raise ValueError("shots must be a nonnegative integer")
        rng = sampling_rng(identity, SamplingPurpose.INITIAL_STATE, 0)
        states = rng.choice(len(populations.values), size=shots, p=populations.values)
        if grids and pulses and np.any(self.model.rates_per_ns):
            observer = IntegratedPaths(self.model, pulses, grids, self.rtol, self.atol)
            paths = JumpPaths.draw(
                states,
                observer.start,
                observer.end,
                self.model.rates_per_ns,
                sampling_rng(identity, SamplingPurpose.JUMP_PATH, 0),
            )
            return tuple(
                self._draw(values, states, identity, read)
                for read, values in enumerate(observer.evaluate(paths, traces=True))
            )
        return tuple(
            self._draw(
                self.response(pulses, grid).traces[states].copy(),
                states,
                identity,
                read,
            )
            for read, grid in enumerate(grids)
        )

    def _draw(
        self, traces, states, identity: SamplingIdentity, read: int
    ) -> ADCSamples:
        covariance = self.model.receiver.noise_covariance
        if np.any(covariance):
            eigenvalues, vectors = np.linalg.eigh(covariance)
            # A PSD receiver covariance can have a zero eigenvalue with a tiny
            # roundoff residual. This factorization does not alter solver states.
            root = vectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
            rng = sampling_rng(identity, SamplingPurpose.SHOT_NOISE, 0, read)
            noise = rng.standard_normal(traces.shape) @ root.T
            traces += noise
        return ADCSamples(traces, traces.sum(axis=1), states, identity)


def sample_traces(
    readout: ProjectionReadout | ProjectionChain,
    batches: Mapping[int, ReadoutBatch],
    *,
    reps: int,
    identity: SamplingIdentity,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> RoundSignals:
    """Draw complete physical per-execution traces for every declared ADC.

    readout supplies outcome-conditioned populations or Markov projection states,
    in all batch models' identical state order. batches maps nonnegative
    ADC indices in declaration order to physical pulse/grid contents. Each
    content_index is flat C-order (prod(point_dims),); all ADCs must use the
    same directional rates, including those of any ProjectionChain. Each ADC
    has equal positive sample counts across reads and contents; different ADCs
    may have different grids/read counts.
    reps is a nonnegative integer. identity is the complete validated local
    SamplingIdentity; its seed and full stream select the local PCG64 streams.
    FTF supplies stream (acquire_sequence,round_index,0). rtol/atol are positive
    finite vacuum-baseline solver tolerances.

    Return RoundSignals in mapping order with owned float64 IQ arrays shaped
    (prod(point_dims)*reps,reads,samples,2), points then shots in C order.
    ProjectionReadout shares one outcome per point/shot. ProjectionChain
    continues each shot from the preceding path's state at the end of its
    read window or first control, whichever comes first. Each event draws a path,
    shared across its carriers, ADCs and windows from the earliest pulse to the
    latest sample, including gaps and ringdown. Receivers add independent
    per-sample noise and offset once after coherent superposition. There is no
    rounding or normalization. Each event starts in vacuum; this call neither
    diagnoses residual fields between events nor adds them to the traces.
    Outcome, initial states per event, jumps per event, and noise per ADC and
    event-major read use separate streams. All shots and point groups in the
    same event share its jump stream. Continuation preserves the first event's
    IQ including noise; changing later path draws does not change any noise.
    Calls reproduce within the same numeric/RNG version without retaining
    paths/noisy results, mutating inputs or touching global RNG.

    Invalid shapes, rates, populations, sample counts, reps, identity or solver
    tolerances raise ValueError. Baseline/field failures raise RuntimeError;
    envelope errors propagate. No partial results are returned.
    """
    prepared = PreparedRawShots(readout, batches, reps=reps, rtol=rtol, atol=atol)
    values = physical_shots(prepared, identity, traces=True)
    return RoundSignals(
        tuple(
            ChannelSignals(channel, iq.reshape((-1, *iq.shape[2:])))
            for channel, iq in values.items()
        )
    )
