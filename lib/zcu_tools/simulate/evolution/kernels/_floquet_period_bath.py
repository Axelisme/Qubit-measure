"""Floquet-period split admission and bath playback adapters."""

from bisect import bisect_left
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..kernel import KernelContext
from ..secular import SecularModel
from ..workplan import FactKey
from ._period_channel import advance
from ._secular import (
    LabBathGenerator,
    LabBathStep,
    SecularSplitRates,
    cached_secular_bath,
    coherence_decay,
    split_lab_bath_step,
)
from ._workload_facts import quadrature_norms

# ADR-0078: keep the scalar accuracy proxy independent of the per-row
# budget. Only the extra grouped-transfer estimate spends that budget.
MAX_SPLIT_ESTIMATE = 1.0
MAX_SUBDIVISIONS = 64


class ScalarHalfStep(NamedTuple):
    """Phase-free scalar half-step maps, both (d,d) in the lab energy basis.

    Population acts on a column of occupations; coherence multiplies each
    off-diagonal entry. There is no coupled coherence transfer in this map.
    """

    population: NDArray[np.complex128]
    coherence: NDArray[np.float64]


@dataclass(frozen=True)
class PeriodSplitBound:
    """Model-only quantities shared by guard and playback, independent of row length.

    legacy_rate is the scalar split proxy per ns, so duration * legacy_rate
    is dimensionless. transfer_rates are the common bath's split estimates
    for the shifted row model. drive bounds its driven Liouvillian in ns^-1;
    carrier is the absolute nonzero frequency in GHz (cycles/ns).
    """

    legacy_rate: float
    transfer_rates: SecularSplitRates
    drive: float
    carrier: float

    def subdivisions(self, duration: float, budget: float) -> int:
        """Choose a per-period count for nonnegative ns and a positive row budget.

        The scalar proxy sets the minimum; with transfer the total leading
        split estimate must also fit the dimensionless budget. This is not a
        density error certificate. A return above MAX_SUBDIVISIONS means the
        guard cannot admit the row (65 if only the transfer budget fails).
        This method does not clamp a refused row's playback count.
        """
        if duration == 0:
            return 1
        count = legacy_subdivisions(duration * self.legacy_rate)
        rates = self.transfer_rates
        if not rates.transfer or count > MAX_SUBDIVISIONS:
            return count
        period = 1 / self.carrier
        derivative = 2 * np.pi * self.carrier * self.drive

        def negative_defect(m: int) -> float:
            step = min(duration, period / m)
            return (
                -duration
                * step**2
                * rates.transfer_defect(self.drive, derivative, step_ns=step)
            )

        # The total estimate decreases with m even when the finite-step cap
        # is active (its contribution then decreases as 1/m rather than 1/m²).
        if negative_defect(count) >= -budget:
            return count
        return (
            count
            + 1
            + bisect_left(
                range(count + 1, MAX_SUBDIVISIONS + 1), -budget, key=negative_defect
            )
        )


def legacy_subdivisions(estimate: float) -> int:
    """Convert the nonnegative scalar row proxy to an uncapped substep count."""
    return max(1, int(np.ceil(np.sqrt(estimate / MAX_SPLIT_ESTIMATE))))


def split_bound(
    model: SecularModel,
    port: int,
    frequency: float,
    gain: float,
    *,
    context: KernelContext,
) -> PeriodSplitBound:
    """Reuse split inputs for a shifted model, port, signed GHz and signed gain.

    The port is a model-local drive index, the carrier must be nonzero, and
    gain is dimensionless. context owns the source and the per-work-plan fact.
    """
    key = FactKey(
        ("period-split-bound", model.identity, model.level, port, frequency, gain),
        PeriodSplitBound,
    )

    def build() -> PeriodSplitBound:
        bath = cached_secular_bath(context.source, model.level)
        gamma = max(
            float(np.linalg.norm(bath.population_generator, 2)),
            float(np.max(coherence_decay(model))),
        )
        norms = quadrature_norms(model, port, context.work_plan)
        strength = 2 * np.pi * abs(gain) * (norms.in_phase + norms.quadrature)
        return PeriodSplitBound(
            float(gamma * (strength / frequency) ** 2),
            bath.split_rates(model),
            2 * strength,
            abs(frequency),
        )

    return context.work_plan.fact(key, build)


def scalar_half(bath: LabBathGenerator, ns: float) -> ScalarHalfStep:
    """Build the scalar playback maps for ns of bath time, omitting transfer."""
    population, coherence = bath.scalar_maps(ns)
    return ScalarHalfStep(population.astype(complex), coherence)


def half_step(bath: LabBathGenerator, ns: float) -> ScalarHalfStep | LabBathStep:
    """Build maps for ns of bath time, retaining all transfer when present.

    For Strang playback, pass half the Hilbert step duration in ns.
    """
    return bath.step(ns) if bath.has_transfer else scalar_half(bath, ns)


@njit(nogil=True, cache=True)
def advance_grouped(rho, unitaries, half, count):
    """Repeat lab-basis Hilbert substeps in time order with the same bath half-step.

    rho is (d,d), unitaries is (steps,d,d), half is a coupled LabBathStep
    for half the duration of one substep, and count is nonnegative. No input
    is mutated; count zero or an empty sequence returns the original rho.
    """
    for _ in range(count):
        for unitary in unitaries:
            rho = split_lab_bath_step(rho, unitary, half)
    return rho


def advance_step(
    rho: NDArray[np.complex128],
    unitary: NDArray[np.complex128],
    half: ScalarHalfStep | LabBathStep,
    count: int,
) -> NDArray[np.complex128]:
    """Repeat one lab-basis Strang step count times without mutating rho.

    Both matrices are (d,d); half maps half the physical duration of unitary.
    Count is nonnegative and zero returns the original rho.
    """
    if isinstance(half, ScalarHalfStep):
        return advance(rho, unitary, half.population, half.coherence, count)
    return advance_grouped(rho, unitary[None, :, :], half, count)
