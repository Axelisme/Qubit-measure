"""Driven cavity photons, dispersive Stark shifts and branch dephasing."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.adc import (
    CavityAverageCache,
    CavityFieldAverage,
    ReadoutPulse,
    cavity_field_average,
    cavity_fields,
)
from zcu_tools.simulate.compilation import warmup_njit
from zcu_tools.simulators.ftf.physics.model import JointModel, readout_model
from zcu_tools.simulators.ftf.physics.parameters import Resonator

RealArray = NDArray[np.float64]

# In ns^-1: a 1000 s coherence time. Even over a 600 us wait this changes
# coherence by at most 6e-7, below shot noise. The smallest physical rate
# (1/T2 ~ 5e-6 ns^-1) is about five million times larger.
_DEPHASING_ROUNDOFF_FLOOR_PER_NS = 1e-12


@warmup_njit("(complex128[:, :, :, ::1],)", nogil=True)
def _moment_differences(products):
    """Gather diagonal blocks and subtract cross moments in the original order."""
    count = len(products)
    same = np.empty((count, 2, 2))
    differences = np.empty((count, count, 2, 2))
    for i in range(count):
        for r in range(2):
            for q in range(2):
                same[i, r, q] = products[i, r, i, q].real
    for i in range(count):
        for j in range(count):
            for r in range(2):
                for q in range(2):
                    value = same[i, r, q] + same[j, r, q]
                    value -= products[i, r, j, q].real
                    differences[i, j, r, q] = value - products[j, r, i, q].real
    return differences


@dataclass(frozen=True)
class CavityResponse:
    """Owned numeric response in DC joint energy-state order, with two cavities.

    chi_ghz: (state,2) state-conditioned cavity frequency minus bare frequency.
    photons: (...,state,2) dimensionless |alpha|², including coherent interference.
    stark_shift_ghz: (...,state) sum of chi_ghz * photons, in energy/h GHz.
    dephasing_per_ns: (...,state,state) symmetric coherence decay rates, with zero
        diagonal. The shared-line term is half the squared difference of the
        summed outgoing branch fields. Independent internal losses add half
        kappa_internal times each branch-field difference squared. Span averages
        zero negative residuals within the larger of moment-scaled roundoff and
        1e-12 ns^-1. Larger negatives remain for SegmentShift to reject.
    response() has a leading time axis; average() has no leading axis. These are
    driven contributions only, not residual thermal-photon dephasing or T1/2.
    """

    chi_ghz: RealArray
    photons: RealArray
    stark_shift_ghz: RealArray
    dephasing_per_ns: RealArray


class CavityDrive:
    """Fixed-DC cavity response for one point's incident ReadoutPulse tuple.

    joint and resonators supply the existing joint-state pulls and shared-line
    linewidths. pulses use absolute ns/GHz and pulse-local phases in the neutral
    readout model's zero-GHz reference, as in FTFTemplatePlan.cavity_drives.
    No gain conversion occurs here. Empty pulses with omitted initial inputs
    mean vacuum; explicit initial memory retains ringdown. Multiple pulses
    add fields coherently, including ringdown. Population rates never mix the
    fixed state branches. This object performs no density evolution or sampling.
    cache optionally supplies the ADC owner for average() and for both products
    of advance(), before branch selection. Without an owner, results are not
    retained between queries. Queries with a shared owner must be serialized;
    the caller clears it.
    """

    def __init__(
        self,
        joint: JointModel,
        resonators: tuple[Resonator, Resonator],
        pulses: tuple[ReadoutPulse, ...],
        *,
        cache: CavityAverageCache | None = None,
    ) -> None:
        self._model = readout_model(joint, resonators)
        self._chi = self._model.frequencies_ghz - [r.frequency_ghz for r in resonators]
        self._pulses = pulses
        self._cache = cache

    def response(self, times_ns: RealArray) -> CavityResponse:
        """Evaluate at a finite nonempty increasing emitted-ns vector.

        Returns CavityResponse arrays with a leading time axis. Invalid times
        or envelope values raise ValueError; ADC field failures raise RuntimeError.
        Receiver calibration and delay do not enter the intracavity response.
        """
        fields = cavity_fields(self._model, self._pulses, times_ns)
        photons = np.abs(fields) ** 2
        delta = fields[:, :, None, :] - fields[:, None, :, :]
        outgoing = delta @ np.sqrt(self._model.kappa_external_per_ns / 2)
        dephasing = np.abs(outgoing) ** 2 / 2
        dephasing += np.sum(
            np.abs(delta) ** 2 * (self._model.kappa_internal_per_ns / 2), axis=-1
        )
        return CavityResponse(
            self._chi.copy(),
            photons,
            np.sum(self._chi * photons, axis=-1),
            dephasing,
        )

    def advance(
        self,
        start_ns: float,
        end_ns: float,
        populations: RealArray,
        initial_field: NDArray[np.complex128],
    ) -> tuple[CavityResponse, NDArray[np.complex128]]:
        """Average one span and return its selected branch's final complex field.

        start_ns/end_ns are finite absolute emitted ns with end > start.
        populations is a finite real (state,) vector in increasing DC-energy
        order at the span start. Its maximum selects the main branch; exact ties
        select the lowest energy (first state). No normalization or clipping
        occurs. initial_field is a finite complex (2,) shared by all branches at
        start_ns, in sqrt(photons) in the zero-GHz readout reference. Pulse-local
        phases/envelopes retain their original absolute supports. Only this span
        is propagated, including ringdown after pulse switch-off.

        Returns the span-averaged CavityResponse and an owned complex (2,) final
        main-branch field for the next span. This dominant-branch construction is
        semiclassical, not a representation of quantum cavity-state entanglement.
        Invalid coordinates, shapes, populations or fields raise ValueError;
        ADC propagation/convergence failures raise RuntimeError.
        """
        values = np.asarray(populations, dtype=np.float64)
        if values.shape != (len(self._chi),) or not np.isfinite(values).all():
            raise ValueError("cavity populations must be a finite (state,) vector")
        # ADR-0078: ADC owns reuse; FTF turns moments and populations into a response.
        cache = (
            self._cache if self._cache is not None else CavityAverageCache(max_bytes=0)
        )
        span = cache.span(
            self._model,
            self._pulses,
            start_ns,
            end_ns,
            initial_field=initial_field,
            initial_time_ns=start_ns,
        )
        response = self._response_for_moments(span.average)
        return response, span.final_fields[int(np.argmax(values))].copy()

    def average(
        self,
        start_ns: float,
        end_ns: float,
        *,
        initial_field: NDArray[np.complex128] | None = None,
        initial_time_ns: float = 0.0,
    ) -> CavityResponse:
        """Average photons, Stark shifts and decay rates over a positive interval.

        Endpoints are finite absolute emitted ns, with end_ns > start_ns. ADC
        retains full pulse history, including ringdown, and integrates same-time
        quadratic fields, not squared time-averaged fields. initial_field is an
        optional finite complex (2,) shared by all branches at initial_time_ns
        in sqrt(photons), in the zero-GHz readout reference. None means zero.
        initial_time_ns is finite nonnegative absolute ns, default 0, in the
        pulse's original time reference. Only history after that time propagates;
        pulse-local phases/envelopes remain unchanged. start_ns before this time
        raises ValueError naming both times. Omitting both initial inputs retains
        vacuum history from t=0. Flat inputs use
        analytic integrals; shaped inputs retain rtol=1e-7, atol=1e-13 quadrature.
        Invalid intervals/envelopes raise ValueError; solver or convergence
        failures raise RuntimeError. Output has no time axis.
        """
        solve = self._cache.average if self._cache is not None else cavity_field_average
        average = solve(
            self._model,
            self._pulses,
            start_ns,
            end_ns,
            initial_field=initial_field,
            initial_time_ns=initial_time_ns,
        )
        return self._response_for_moments(average)

    def _response_for_moments(self, average: CavityFieldAverage) -> CavityResponse:
        products = average.field_products
        # Only the real moments enter this contraction. Keep the four terms
        # in their original order before weighting, especially for equal fields.
        differences = _moment_differences(products)
        v = np.sqrt(self._model.kappa_external_per_ns / 2)
        # Shared-line and internal-loss terms act on the same real covariance.
        weights = (np.outer(v, v) + np.diag(self._model.kappa_internal_per_ns)) / 2
        dephasing = np.einsum("ijrq,rq->ij", differences, weights)
        rows, cols = np.nonzero(dephasing < 0)
        if rows.size:
            # ADC moments are PSD up to roundoff. For nearly equal fields the
            # four-moment subtraction can leave a small negative residual.
            # Bound it using the original complex moments, not their real parts.
            magnitude = (
                np.abs(products[rows, :, rows, :])
                + np.abs(products[cols, :, cols, :])
                + np.abs(products[rows, :, cols, :])
                + np.abs(products[cols, :, rows, :])
            )
            # 8 * eps is 16 unit roundoffs for the moment sums, weighted
            # contractions, and input rounding. Use an absolute floor when
            # relative roundoff is smaller. This bounds the correction, not
            # the ADC integration error.
            relative_roundoff = (
                8
                * np.finfo(np.float64).eps
                * np.einsum("irq,rq->i", magnitude, weights)
            )
            roundoff = np.maximum(relative_roundoff, _DEPHASING_ROUNDOFF_FLOOR_PER_NS)
            small = np.isfinite(roundoff) & (dephasing[rows, cols] >= -roundoff)
            dephasing[rows[small], cols[small]] = 0.0
        return CavityResponse(
            self._chi.copy(),
            average.photons,
            np.sum(self._chi * average.photons, axis=-1),
            dephasing,
        )
